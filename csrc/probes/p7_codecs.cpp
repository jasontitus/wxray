#include "probes/p7_codecs.hpp"
#include "core/thread_pool.hpp"

#include <lz4.h>
#include <lz4hc.h>
#include <zdict.h>
#include <zstd.h>

#ifdef __APPLE__
#include <compression.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

// Exact exported raw Huffman (huf0) & FSE symbols in static libzstd 1.6.x
extern "C" {
using HUF_CElt = size_t;
using HUF_DTable = uint32_t;
using FSE_CTable = uint32_t;
using FSE_DTable = uint32_t;

unsigned HUF_isError(size_t code);
size_t HUF_compressBound(size_t size);
size_t HUF_buildCTable_wksp(
    HUF_CElt* tree, const unsigned* count, uint32_t maxSymbolValue, uint32_t maxNbBits,
    void* workSpace, size_t wkspSize);
size_t HUF_writeCTable_wksp(
    void* dst, size_t maxDstSize, const HUF_CElt* CTable, unsigned maxSymbolValue, unsigned huffLog,
    void* workspace, size_t workspaceSize);
size_t HUF_compress1X_usingCTable(
    void* dst, size_t dstSize, const void* src, size_t srcSize, const HUF_CElt* CTable, int flags);
size_t HUF_compress4X_usingCTable(
    void* dst, size_t dstSize, const void* src, size_t srcSize, const HUF_CElt* CTable, int flags);
size_t HUF_readDTableX2_wksp(
    HUF_DTable* DTable, const void* src, size_t srcSize, void* workSpace, size_t wkspSize, int flags);
size_t HUF_decompress1X_usingDTable(
    void* dst, size_t dstSize, const void* cSrc, size_t cSrcSize, const HUF_DTable* DTable);
size_t HUF_decompress4X_usingDTable(
    void* dst, size_t dstSize, const void* cSrc, size_t cSrcSize, const HUF_DTable* DTable);

unsigned FSE_isError(size_t code);
size_t FSE_compressBound(size_t size);
unsigned FSE_optimalTableLog(unsigned maxTableLog, size_t srcSize, unsigned maxSymbolValue);
size_t FSE_normalizeCount(
    short* normalizedCounter, unsigned tableLog, const unsigned* count, size_t total,
    unsigned maxSymbolValue, unsigned useLowProbCount);
size_t FSE_writeNCount(void* buffer, size_t bufferSize, const short* normalizedCounter, unsigned maxSymbolValue, unsigned tableLog);
size_t FSE_buildCTable_wksp(
    FSE_CTable* ct, const short* normalizedCounter, unsigned maxSymbolValue, unsigned tableLog,
    void* workSpace, size_t wkspSize);
size_t FSE_compress_usingCTable(void* dst, size_t dstCapacity, const void* src, size_t srcSize, const FSE_CTable* ct);
size_t FSE_readNCount(short* normalizedCounter, unsigned* maxSymbolValuePtr, unsigned* tableLogPtr, const void* rBuffer, size_t rBuffSize);
size_t FSE_buildDTable_wksp(
    FSE_DTable* dt, const short* normalizedCounter, unsigned maxSymbolValue, unsigned tableLog,
    void* workSpace, size_t wkspSize);
size_t FSE_decompress_wksp_bmi2(
    void* dst, size_t dstCapacity, const void* cSrc, size_t cSrcSize, unsigned maxLog,
    void* workSpace, size_t wkspSize, int bmi2);
}

namespace wxray {

namespace {

// ---------------------------------------------------------------------------
// 1. Reversible SIMD Pre-Filters (forward + inverse)
// ---------------------------------------------------------------------------

// Branchless 8x8 bit-matrix transpose (involution: transpose(transpose(x)) == x).
inline uint64_t transpose_bits_8x8(uint64_t x) {
    uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28);
    return x;
}

void filter_bitshuffle_fwd(const uint8_t* src, uint8_t* dst, size_t len) {
    // 64-byte blocks -> 8 contiguous 64-bit bit-plane words
    size_t blk64 = len & ~size_t(63);
    for (size_t off = 0; off < blk64; off += 64) {
        uint8_t planes[8][8];
        for (int g = 0; g < 8; ++g) {
            uint64_t w;
            std::memcpy(&w, src + off + g * 8, 8);
            uint64_t tr = transpose_bits_8x8(w);
            for (int p = 0; p < 8; ++p) {
                planes[p][g] = static_cast<uint8_t>((tr >> (p * 8)) & 0xFF);
            }
        }
        std::memcpy(dst + off, planes, 64);
    }
    if (blk64 < len) {
        std::memcpy(dst + blk64, src + blk64, len - blk64);
    }
}

void filter_bitshuffle_inv(const uint8_t* src, uint8_t* dst, size_t len) {
    size_t blk64 = len & ~size_t(63);
    for (size_t off = 0; off < blk64; off += 64) {
        uint8_t planes[8][8];
        std::memcpy(planes, src + off, 64);
        for (int g = 0; g < 8; ++g) {
            uint64_t tr = 0;
            for (int p = 0; p < 8; ++p) {
                tr |= static_cast<uint64_t>(planes[p][g]) << (p * 8);
            }
            uint64_t orig = transpose_bits_8x8(tr);
            std::memcpy(dst + off + g * 8, &orig, 8);
        }
    }
    if (blk64 < len) {
        std::memcpy(dst + blk64, src + blk64, len - blk64);
    }
}

void filter_byte_shuffle_fwd(const uint8_t* src, uint8_t* dst, size_t len, size_t elem_bytes) {
    size_t E = (elem_bytes >= 2) ? elem_bytes : 4;
    size_t n_elems = len / E;
    size_t body = n_elems * E;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (E == 2) {
        size_t i = 0;
        for (; i + 16 <= n_elems; i += 16) {
            uint8x16x2_t v = vld2q_u8(src + i * 2);
            vst1q_u8(dst + i, v.val[0]);
            vst1q_u8(dst + n_elems + i, v.val[1]);
        }
        for (; i < n_elems; ++i) {
            dst[i] = src[2 * i];
            dst[n_elems + i] = src[2 * i + 1];
        }
        if (body < len) std::memcpy(dst + body, src + body, len - body);
        return;
    }
    if (E == 4) {
        size_t i = 0;
        for (; i + 16 <= n_elems; i += 16) {
            uint8x16x4_t v = vld4q_u8(src + i * 4);
            vst1q_u8(dst + 0 * n_elems + i, v.val[0]);
            vst1q_u8(dst + 1 * n_elems + i, v.val[1]);
            vst1q_u8(dst + 2 * n_elems + i, v.val[2]);
            vst1q_u8(dst + 3 * n_elems + i, v.val[3]);
        }
        for (; i < n_elems; ++i) {
            for (size_t k = 0; k < 4; ++k) dst[k * n_elems + i] = src[4 * i + k];
        }
        if (body < len) std::memcpy(dst + body, src + body, len - body);
        return;
    }
#endif

    for (size_t i = 0; i < n_elems; ++i) {
        for (size_t k = 0; k < E; ++k) {
            dst[k * n_elems + i] = src[i * E + k];
        }
    }
    if (body < len) std::memcpy(dst + body, src + body, len - body);
}

void filter_byte_shuffle_inv(const uint8_t* src, uint8_t* dst, size_t len, size_t elem_bytes) {
    size_t E = (elem_bytes >= 2) ? elem_bytes : 4;
    size_t n_elems = len / E;
    size_t body = n_elems * E;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (E == 2) {
        size_t i = 0;
        for (; i + 16 <= n_elems; i += 16) {
            uint8x16x2_t v;
            v.val[0] = vld1q_u8(src + i);
            v.val[1] = vld1q_u8(src + n_elems + i);
            vst2q_u8(dst + i * 2, v);
        }
        for (; i < n_elems; ++i) {
            dst[2 * i] = src[i];
            dst[2 * i + 1] = src[n_elems + i];
        }
        if (body < len) std::memcpy(dst + body, src + body, len - body);
        return;
    }
    if (E == 4) {
        size_t i = 0;
        for (; i + 16 <= n_elems; i += 16) {
            uint8x16x4_t v;
            v.val[0] = vld1q_u8(src + 0 * n_elems + i);
            v.val[1] = vld1q_u8(src + 1 * n_elems + i);
            v.val[2] = vld1q_u8(src + 2 * n_elems + i);
            v.val[3] = vld1q_u8(src + 3 * n_elems + i);
            vst4q_u8(dst + i * 4, v);
        }
        for (; i < n_elems; ++i) {
            for (size_t k = 0; k < 4; ++k) dst[4 * i + k] = src[k * n_elems + i];
        }
        if (body < len) std::memcpy(dst + body, src + body, len - body);
        return;
    }
#endif

    for (size_t i = 0; i < n_elems; ++i) {
        for (size_t k = 0; k < E; ++k) {
            dst[i * E + k] = src[k * n_elems + i];
        }
    }
    if (body < len) std::memcpy(dst + body, src + body, len - body);
}

// ZipNN-style bit-exact floating-point field split:
// - 16-bit (BF16: [s:1][exp:8][mant:7]): extracts exact 8-bit exponent `(u16 >> 7) & 0xFF` into plane 0
//   and packs `{sign:1, mant:7}` `((u16 >> 8) & 0x80) | (u16 & 0x7F)` into plane 1 (strips noisy sign bit from exponent!).
// - 32-bit (FP32: [s:1][exp:8][mant:23]): extracts exact 8-bit exponent `(u32 >> 23) & 0xFF` into plane 0,
//   `{sign:1, mant[22:16]}` into plane 1, `mant[15:8]` into plane 2, `mant[7:0]` into plane 3.
// - 8-bit / packed 4-bit: separates upper nibbles into first N/2 bytes and lower nibbles into second N/2.
void filter_field_split_fwd(const uint8_t* src, uint8_t* dst, size_t len, uint32_t elem_bits) {
    if (elem_bits == 16) {
        size_t n = len / 2;
        uint8_t* exp_dst = dst;
        uint8_t* sm_dst = dst + n;
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        uint16x8_t m7f = vdupq_n_u16(0x007F);
        uint16x8_t m80 = vdupq_n_u16(0x0080);
        for (; i + 8 <= n; i += 8) {
            uint16x8_t w = vreinterpretq_u16_u8(vld1q_u8(src + 2 * i));
            uint8x8_t exp8 = vmovn_u16(vshrq_n_u16(w, 7));
            uint16x8_t sm16 = vorrq_u16(vandq_u16(vshrq_n_u16(w, 8), m80), vandq_u16(w, m7f));
            uint8x8_t sm8 = vmovn_u16(sm16);
            vst1_u8(exp_dst + i, exp8);
            vst1_u8(sm_dst + i, sm8);
        }
#endif
        for (; i < n; ++i) {
            uint16_t w = static_cast<uint16_t>(src[2 * i]) | (static_cast<uint16_t>(src[2 * i + 1]) << 8);
            exp_dst[i] = static_cast<uint8_t>((w >> 7) & 0xFF);
            sm_dst[i] = static_cast<uint8_t>(((w >> 8) & 0x80) | (w & 0x7F));
        }
        if (n * 2 < len) dst[len - 1] = src[len - 1];
        return;
    }
    if (elem_bits == 32) {
        size_t n = len / 4;
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + n;
        uint8_t* p2 = dst + 2 * n;
        uint8_t* p3 = dst + 3 * n;
        for (size_t i = 0; i < n; ++i) {
            uint32_t w;
            std::memcpy(&w, src + 4 * i, 4);
            p0[i] = static_cast<uint8_t>((w >> 23) & 0xFF);
            p1[i] = static_cast<uint8_t>(((w >> 24) & 0x80) | ((w >> 16) & 0x7F));
            p2[i] = static_cast<uint8_t>((w >> 8) & 0xFF);
            p3[i] = static_cast<uint8_t>(w & 0xFF);
        }
        for (size_t rem = n * 4; rem < len; ++rem) dst[rem] = src[rem];
        return;
    }
    if (elem_bits == 64) {
        size_t n = len / 8;
        for (size_t i = 0; i < n; ++i) {
            uint64_t w;
            std::memcpy(&w, src + 8 * i, 8);
            dst[0 * n + i] = static_cast<uint8_t>((w >> 55) & 0xFF);
            dst[1 * n + i] = static_cast<uint8_t>(((w >> 56) & 0x80) | ((w >> 48) & 0x7F));
            dst[2 * n + i] = static_cast<uint8_t>((w >> 40) & 0xFF);
            dst[3 * n + i] = static_cast<uint8_t>((w >> 32) & 0xFF);
            dst[4 * n + i] = static_cast<uint8_t>((w >> 24) & 0xFF);
            dst[5 * n + i] = static_cast<uint8_t>((w >> 16) & 0xFF);
            dst[6 * n + i] = static_cast<uint8_t>((w >> 8) & 0xFF);
            dst[7 * n + i] = static_cast<uint8_t>(w & 0xFF);
        }
        for (size_t rem = n * 8; rem < len; ++rem) dst[rem] = src[rem];
        return;
    }
    size_t pairs = len / 2;
    uint8_t* hi_dst = dst;
    uint8_t* lo_dst = dst + pairs;
    for (size_t i = 0; i < pairs; ++i) {
        uint8_t b0 = src[2 * i];
        uint8_t b1 = src[2 * i + 1];
        hi_dst[i] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0));
        lo_dst[i] = static_cast<uint8_t>((b0 & 0x0F) | ((b1 & 0x0F) << 4));
    }
    if (pairs * 2 < len) dst[len - 1] = src[len - 1];
}

void filter_field_split_inv(const uint8_t* src, uint8_t* dst, size_t len, uint32_t elem_bits) {
    if (elem_bits == 16) {
        size_t n = len / 2;
        const uint8_t* exp_src = src;
        const uint8_t* sm_src = src + n;
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        uint16x8_t m7f = vdupq_n_u16(0x007F);
        uint16x8_t m80 = vdupq_n_u16(0x0080);
        for (; i + 8 <= n; i += 8) {
            uint16x8_t e16 = vmovl_u8(vld1_u8(exp_src + i));
            uint16x8_t sm16 = vmovl_u8(vld1_u8(sm_src + i));
            uint16x8_t sign_bit = vshlq_n_u16(vandq_u16(sm16, m80), 8);
            uint16x8_t exp_bits = vshlq_n_u16(e16, 7);
            uint16x8_t mant_bits = vandq_u16(sm16, m7f);
            uint16x8_t w = vorrq_u16(vorrq_u16(sign_bit, exp_bits), mant_bits);
            vst1q_u8(dst + 2 * i, vreinterpretq_u8_u16(w));
        }
#endif
        for (; i < n; ++i) {
            uint16_t e = exp_src[i];
            uint16_t sm = sm_src[i];
            uint16_t w = static_cast<uint16_t>(((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F));
            dst[2 * i] = static_cast<uint8_t>(w & 0xFF);
            dst[2 * i + 1] = static_cast<uint8_t>(w >> 8);
        }
        if (n * 2 < len) dst[len - 1] = src[len - 1];
        return;
    }
    if (elem_bits == 32) {
        size_t n = len / 4;
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + n;
        const uint8_t* p2 = src + 2 * n;
        const uint8_t* p3 = src + 3 * n;
        for (size_t i = 0; i < n; ++i) {
            uint32_t w = ((static_cast<uint32_t>(p1[i]) & 0x80U) << 24) |
                         (static_cast<uint32_t>(p0[i]) << 23) |
                         ((static_cast<uint32_t>(p1[i]) & 0x7FU) << 16) |
                         (static_cast<uint32_t>(p2[i]) << 8) |
                         static_cast<uint32_t>(p3[i]);
            std::memcpy(dst + 4 * i, &w, 4);
        }
        for (size_t rem = n * 4; rem < len; ++rem) dst[rem] = src[rem];
        return;
    }
    if (elem_bits == 64) {
        size_t n = len / 8;
        for (size_t i = 0; i < n; ++i) {
            uint64_t w = ((static_cast<uint64_t>(src[1 * n + i]) & 0x80ULL) << 56) |
                         (static_cast<uint64_t>(src[0 * n + i]) << 55) |
                         ((static_cast<uint64_t>(src[1 * n + i]) & 0x7FULL) << 48) |
                         (static_cast<uint64_t>(src[2 * n + i]) << 40) |
                         (static_cast<uint64_t>(src[3 * n + i]) << 32) |
                         (static_cast<uint64_t>(src[4 * n + i]) << 24) |
                         (static_cast<uint64_t>(src[5 * n + i]) << 16) |
                         (static_cast<uint64_t>(src[6 * n + i]) << 8) |
                         static_cast<uint64_t>(src[7 * n + i]);
            std::memcpy(dst + 8 * i, &w, 8);
        }
        for (size_t rem = n * 8; rem < len; ++rem) dst[rem] = src[rem];
        return;
    }
    size_t pairs = len / 2;
    const uint8_t* hi_src = src;
    const uint8_t* lo_src = src + pairs;
    for (size_t i = 0; i < pairs; ++i) {
        uint8_t hi = hi_src[i];
        uint8_t lo = lo_src[i];
        dst[2 * i] = static_cast<uint8_t>(((hi & 0x0F) << 4) | (lo & 0x0F));
        dst[2 * i + 1] = static_cast<uint8_t>((hi & 0xF0) | (lo >> 4));
    }
    if (pairs * 2 < len) dst[len - 1] = src[len - 1];
}

void filter_col_xor_fwd(const uint8_t* src, uint8_t* dst, size_t len, size_t stride) {
    stride = std::clamp<size_t>(stride, 1, len);
    std::memcpy(dst, src, stride);
    for (size_t off = stride; off < len; ++off) {
        dst[off] = src[off] ^ src[off - stride];
    }
}

void filter_col_xor_inv(const uint8_t* src, uint8_t* dst, size_t len, size_t stride) {
    stride = std::clamp<size_t>(stride, 1, len);
    std::memcpy(dst, src, stride);
    size_t off = stride;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (stride >= 16) {
        for (; off + 16 <= len; off += 16) {
            uint8x16_t a = vld1q_u8(src + off);
            uint8x16_t b = vld1q_u8(dst + off - stride);
            vst1q_u8(dst + off, veorq_u8(a, b));
        }
    }
#endif
    for (; off < len; ++off) {
        dst[off] = src[off] ^ dst[off - stride];
    }
}

void filter_col_delta_fwd(const uint8_t* src, uint8_t* dst, size_t len, size_t stride) {
    stride = std::clamp<size_t>(stride, 1, len);
    std::memcpy(dst, src, stride);
    for (size_t off = stride; off < len; ++off) {
        dst[off] = static_cast<uint8_t>(src[off] - src[off - stride]);
    }
}

void filter_col_delta_inv(const uint8_t* src, uint8_t* dst, size_t len, size_t stride) {
    stride = std::clamp<size_t>(stride, 1, len);
    std::memcpy(dst, src, stride);
    size_t off = stride;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (stride >= 16) {
        for (; off + 16 <= len; off += 16) {
            uint8x16_t a = vld1q_u8(src + off);
            uint8x16_t b = vld1q_u8(dst + off - stride);
            vst1q_u8(dst + off, vaddq_u8(a, b));
        }
    }
#endif
    for (; off < len; ++off) {
        dst[off] = static_cast<uint8_t>(src[off] + dst[off - stride]);
    }
}

void apply_prefilter(
    const std::string& fname,
    const uint8_t* src,
    uint8_t* dst,
    size_t len,
    size_t stride,
    uint32_t elem_bits) {
    if (fname == "raw" || len == 0) {
        if (len > 0) std::memcpy(dst, src, len);
    } else if (fname == "bitshuffle") {
        filter_bitshuffle_fwd(src, dst, len);
    } else if (fname == "byte_shuffle") {
        filter_byte_shuffle_fwd(src, dst, len, std::max<uint32_t>(1, elem_bits / 8));
    } else if (fname == "field_split") {
        filter_field_split_fwd(src, dst, len, elem_bits);
    } else if (fname == "col_xor") {
        filter_col_xor_fwd(src, dst, len, stride);
    } else if (fname == "col_delta") {
        filter_col_delta_fwd(src, dst, len, stride);
    } else {
        throw std::invalid_argument("Unknown pre-filter: " + fname);
    }
}

void invert_prefilter(
    const std::string& fname,
    const uint8_t* src,
    uint8_t* dst,
    size_t len,
    size_t stride,
    uint32_t elem_bits) {
    if (fname == "raw" || len == 0) {
        if (len > 0) std::memcpy(dst, src, len);
    } else if (fname == "bitshuffle") {
        filter_bitshuffle_inv(src, dst, len);
    } else if (fname == "byte_shuffle") {
        filter_byte_shuffle_inv(src, dst, len, std::max<uint32_t>(1, elem_bits / 8));
    } else if (fname == "field_split") {
        filter_field_split_inv(src, dst, len, elem_bits);
    } else if (fname == "col_xor") {
        filter_col_xor_inv(src, dst, len, stride);
    } else if (fname == "col_delta") {
        filter_col_delta_inv(src, dst, len, stride);
    } else {
        throw std::invalid_argument("Unknown pre-filter: " + fname);
    }
}

// ---------------------------------------------------------------------------
// 2. Clean-Room BSD/MIT ARM64 NEON Patched Frame-of-Reference (p4_neon)
// ---------------------------------------------------------------------------
// Encodes 128-byte sub-blocks:
// Header: [uint8 base_min] [uint8 meta: bits(0..8) in low 4b | num_exc(0..7) in high 4b]
// Body:   [128 * bits / 8 packed bytes] + [num_exc * (uint8 lane_idx, uint8 raw_val)]
// Trailing < 128 bytes stored raw with tag 0xFF.

void p4_neon_pack_128(const uint8_t* vals, uint8_t base, uint32_t bits, uint8_t* out) {
    if (bits == 0) return;
    if (bits == 8) {
        for (size_t i = 0; i < 128; ++i) out[i] = static_cast<uint8_t>(vals[i] - base);
        return;
    }
    uint32_t mask = (1U << bits) - 1U;
    std::memset(out, 0, 16 * bits);
    size_t bit_pos = 0;
    for (size_t i = 0; i < 128; ++i) {
        uint32_t v = static_cast<uint32_t>(static_cast<uint8_t>(vals[i] - base)) & mask;
        size_t byte_idx = bit_pos >> 3;
        uint32_t shift = static_cast<uint32_t>(bit_pos & 7);
        uint16_t cur = static_cast<uint16_t>(out[byte_idx]) | (static_cast<uint16_t>(v) << shift);
        out[byte_idx] = static_cast<uint8_t>(cur & 0xFF);
        if (shift + bits > 8) {
            out[byte_idx + 1] |= static_cast<uint8_t>(cur >> 8);
        }
        bit_pos += bits;
    }
}

void p4_neon_unpack_128(const uint8_t* in, uint8_t base, uint32_t bits, uint8_t* dst) {
    if (bits == 0) {
        std::memset(dst, base, 128);
        return;
    }
    if (bits == 8) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        uint8x16_t vb = vdupq_n_u8(base);
        for (size_t off = 0; off < 128; off += 16) {
            vst1q_u8(dst + off, vaddq_u8(vld1q_u8(in + off), vb));
        }
#else
        for (size_t i = 0; i < 128; ++i) dst[i] = static_cast<uint8_t>(in[i] + base);
#endif
        return;
    }

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (bits == 1) {
        uint8x16_t vb = vdupq_n_u8(base);
        for (size_t blk = 0; blk < 16; ++blk) {
            uint8_t byte_v = in[blk];
            for (int bit = 0; bit < 8; ++bit) {
                dst[blk * 8 + bit] = static_cast<uint8_t>(base + ((byte_v >> bit) & 1U));
            }
        }
        (void)vb;
        return;
    }
    if (bits == 2) {
        uint8x16_t vb = vdupq_n_u8(base);
        uint8x16_t m2 = vdupq_n_u8(0x03);
        for (size_t g = 0; g < 2; ++g) {
            uint8x16_t p = vld1q_u8(in + g * 16);
            uint8x16_t c0 = vaddq_u8(vandq_u8(p, m2), vb);
            uint8x16_t c1 = vaddq_u8(vandq_u8(vshrq_n_u8(p, 2), m2), vb);
            uint8x16_t c2 = vaddq_u8(vandq_u8(vshrq_n_u8(p, 4), m2), vb);
            uint8x16_t c3 = vaddq_u8(vshrq_n_u8(p, 6), vb);
            uint8x16x4_t ilv = {{c0, c1, c2, c3}};
            vst4q_u8(dst + g * 64, ilv);
        }
        return;
    }
    if (bits == 4) {
        uint8x16_t vb = vdupq_n_u8(base);
        uint8x16_t m4 = vdupq_n_u8(0x0F);
        for (size_t g = 0; g < 4; ++g) {
            uint8x16_t p = vld1q_u8(in + g * 16);
            uint8x16x2_t ilv;
            ilv.val[0] = vaddq_u8(vandq_u8(p, m4), vb);
            ilv.val[1] = vaddq_u8(vshrq_n_u8(p, 4), vb);
            vst2q_u8(dst + g * 32, ilv);
        }
        return;
    }
#endif

    uint32_t mask = (1U << bits) - 1U;
    size_t bit_pos = 0;
    for (size_t i = 0; i < 128; ++i) {
        size_t byte_idx = bit_pos >> 3;
        uint32_t shift = static_cast<uint32_t>(bit_pos & 7);
        uint16_t word = static_cast<uint16_t>(in[byte_idx]);
        if (shift + bits > 8) {
            word |= static_cast<uint16_t>(in[byte_idx + 1]) << 8;
        }
        dst[i] = static_cast<uint8_t>(base + ((word >> shift) & mask));
        bit_pos += bits;
    }
}

std::vector<uint8_t> p4_neon_compress(const uint8_t* src, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(len + 32);
    size_t off = 0;
    while (off + 128 <= len) {
        const uint8_t* blk = src + off;
        uint8_t sorted[128];
        std::memcpy(sorted, blk, 128);
        std::sort(sorted, sorted + 128);

        // Evaluate 0..6 outlier exceptions (testing low/high split) to minimize encoded bytes
        size_t best_bytes = 2 + 128;
        uint8_t best_base = sorted[0];
        uint32_t best_bits = 8;
        for (size_t m = 0; m <= 6; ++m) {
            for (size_t lo = 0; lo <= m; ++lo) {
                size_t hi = m - lo;
                uint8_t bmin = sorted[lo];
                uint8_t bmax = sorted[127 - hi];
                uint32_t span = static_cast<uint32_t>(bmax - bmin);
                uint32_t bits = (span == 0) ? 0 : (32U - static_cast<uint32_t>(std::countl_zero(span)));
                // Count exact elements outside [bmin, bmin + ((1<<bits)-1)]
                uint32_t cap = (bits == 8) ? 255U : ((1U << bits) - 1U);
                size_t exc = 0;
                for (size_t i = 0; i < 128; ++i) {
                    if (blk[i] < bmin || static_cast<uint32_t>(blk[i] - bmin) > cap) exc++;
                }
                if (exc > 15) continue;
                size_t cost = 2 + 16 * bits + 2 * exc;
                if (cost < best_bytes) {
                    best_bytes = cost;
                    best_base = bmin;
                    best_bits = bits;
                }
            }
        }

        uint32_t cap = (best_bits == 8) ? 255U : ((1U << best_bits) - 1U);
        uint8_t clamped[128];
        uint8_t exc_idx[16];
        uint8_t exc_val[16];
        size_t n_exc = 0;
        for (size_t i = 0; i < 128; ++i) {
            if (blk[i] < best_base || static_cast<uint32_t>(blk[i] - best_base) > cap) {
                clamped[i] = best_base;
                exc_idx[n_exc] = static_cast<uint8_t>(i);
                exc_val[n_exc] = blk[i];
                n_exc++;
            } else {
                clamped[i] = blk[i];
            }
        }

        size_t pos = out.size();
        out.resize(pos + 2 + 16 * best_bits + 2 * n_exc);
        out[pos] = best_base;
        out[pos + 1] = static_cast<uint8_t>((best_bits & 0x0F) | ((n_exc & 0x0F) << 4));
        p4_neon_pack_128(clamped, best_base, best_bits, out.data() + pos + 2);
        uint8_t* ep = out.data() + pos + 2 + 16 * best_bits;
        for (size_t e = 0; e < n_exc; ++e) {
            ep[2 * e] = exc_idx[e];
            ep[2 * e + 1] = exc_val[e];
        }
        off += 128;
    }
    if (off < len) {
        size_t rem = len - off;
        size_t pos = out.size();
        out.resize(pos + 2 + rem);
        out[pos] = 0xFF;
        out[pos + 1] = static_cast<uint8_t>(rem);
        std::memcpy(out.data() + pos + 2, src + off, rem);
    }
    return out;
}

void p4_neon_decompress(const uint8_t* csrc, size_t clen, uint8_t* dst, size_t dlen) {
    size_t in_pos = 0;
    size_t out_pos = 0;
    while (out_pos + 128 <= dlen && in_pos + 2 <= clen) {
        uint8_t base = csrc[in_pos];
        uint8_t meta = csrc[in_pos + 1];
        uint32_t bits = meta & 0x0F;
        if (bits > 8) return;
        size_t n_exc = (meta >> 4) & 0x0F;
        size_t body_bytes = 16 * bits + 2 * n_exc;
        if (in_pos + 2 + body_bytes > clen) return;
        in_pos += 2;
        p4_neon_unpack_128(csrc + in_pos, base, bits, dst + out_pos);
        in_pos += 16 * bits;
        for (size_t e = 0; e < n_exc; ++e) {
            uint8_t lane = csrc[in_pos + 2 * e];
            uint8_t val = csrc[in_pos + 2 * e + 1];
            if (lane < 128) dst[out_pos + lane] = val;
        }
        in_pos += 2 * n_exc;
        out_pos += 128;
    }
    if (out_pos < dlen && in_pos + 2 <= clen) {
        size_t rem = std::min<size_t>({static_cast<size_t>(csrc[in_pos + 1]), dlen - out_pos, clen - (in_pos + 2)});
        std::memcpy(dst + out_pos, csrc + in_pos + 2, rem);
    }
}

// ---------------------------------------------------------------------------
// 3. Raw 4-Stream Huffman (huf0) & FSE Codec Wrappers
// ---------------------------------------------------------------------------

struct SharedHufTable {
    std::vector<HUF_CElt> ctable;
    std::vector<HUF_DTable> dtable;
    std::vector<uint8_t> serialized_header;
    bool valid = false;

    void build(unsigned* counts, size_t total) {
        if (total == 0) return;
        // Add 1 pseudocount to every symbol so unseen outlier bytes in held-out chunks remain encodable!
        for (size_t s = 0; s < 256; ++s) counts[s] += 1;

        ctable.assign(512, 0);
        std::vector<uint8_t> wksp(16384, 0);
        size_t hlog = HUF_buildCTable_wksp(ctable.data(), counts, 255, 11, wksp.data(), wksp.size());
        if (HUF_isError(hlog) || hlog == 0) return;

        serialized_header.assign(512, 0);
        size_t hbytes = HUF_writeCTable_wksp(
            serialized_header.data(), serialized_header.size(), ctable.data(), 255,
            static_cast<unsigned>(hlog), wksp.data(), wksp.size());
        if (HUF_isError(hbytes) || hbytes == 0) return;
        serialized_header.resize(hbytes);

        // Initialize X2 DTable with maxTableLog = 12, tableType = 1 (byte 0 = 12, byte 1 = 1)
        dtable.assign(65537, 0);
        dtable[0] = 12U | (1U << 8);
        size_t rres = HUF_readDTableX2_wksp(
            dtable.data(), serialized_header.data(), serialized_header.size(), wksp.data(), wksp.size(), 0);
        if (HUF_isError(rres)) return;
        valid = true;
    }
};

std::vector<uint8_t> huf0_encode_raw_plane(const uint8_t* src, size_t len, const SharedHufTable* shared_tbl) {
    if (len == 0) return {};
    // Packet framing:
    // [uint8 mode]: 0 = raw passthrough, 1 = shared-1X, 2 = shared-4X, 3 = local-1X, 4 = local-4X, 5 = RLE-1
    if (shared_tbl && shared_tbl->valid) {
        if (std::all_of(src, src + len, [&](uint8_t b) { return b == src[0]; })) return {5, src[0]};
        size_t bound = HUF_compressBound(len) + 16;
        std::vector<uint8_t> dst(1 + bound);
        bool use_4x = (len >= 256);
        size_t csz = use_4x
                         ? HUF_compress4X_usingCTable(dst.data() + 1, bound, src, len, shared_tbl->ctable.data(), 0)
                         : HUF_compress1X_usingCTable(dst.data() + 1, bound, src, len, shared_tbl->ctable.data(), 0);
        if (!HUF_isError(csz) && csz > 1 && (1 + csz < len)) {
            dst[0] = use_4x ? 2 : 1;
            dst.resize(1 + csz);
            return dst;
        }
    } else {
        unsigned counts[256] = {0};
        unsigned max_sym = 0;
        unsigned distinct = 0;
        for (size_t i = 0; i < len; ++i) {
            if (counts[src[i]] == 0) distinct++;
            counts[src[i]]++;
            if (src[i] > max_sym) max_sym = src[i];
        }
        if (distinct >= 2 && distinct < 4) {
            // Zstd HUF X2 decoder requires tableLog >= 2 (>= 3..4 active symbols); pad unused bins with 1 pseudocount
            for (unsigned s = 0; s < 256 && distinct < 4; ++s) {
                if (counts[s] == 0) {
                    counts[s] = 1;
                    distinct++;
                    if (s > max_sym) max_sym = s;
                }
            }
        }
        if (distinct >= 4) {
            std::vector<HUF_CElt> ct(512, 0);
            std::vector<uint8_t> wksp(16384, 0);
            size_t hlog = HUF_buildCTable_wksp(ct.data(), counts, max_sym, 11, wksp.data(), wksp.size());
            if (!HUF_isError(hlog) && hlog >= 2) {
                uint8_t hdr[256];
                size_t hsz = HUF_writeCTable_wksp(hdr, sizeof(hdr), ct.data(), max_sym, static_cast<unsigned>(hlog),
                                                  wksp.data(), wksp.size());
                if (!HUF_isError(hsz) && hsz > 0 && hsz < 255) {
                    size_t bound = HUF_compressBound(len) + 16;
                    std::vector<uint8_t> dst(2 + hsz + bound);
                    bool use_4x = (len >= 256);
                    size_t csz = use_4x
                                     ? HUF_compress4X_usingCTable(dst.data() + 2 + hsz, bound, src, len, ct.data(), 0)
                                     : HUF_compress1X_usingCTable(dst.data() + 2 + hsz, bound, src, len, ct.data(), 0);
                    if (!HUF_isError(csz) && csz > 1 && (2 + hsz + csz < len)) {
                        dst[0] = use_4x ? 4 : 3;
                        dst[1] = static_cast<uint8_t>(hsz);
                        std::memcpy(dst.data() + 2, hdr, hsz);
                        dst.resize(2 + hsz + csz);
                        return dst;
                    }
                }
            }
        }
    }

    bool all_same = true;
    for (size_t i = 1; i < len; ++i) {
        if (src[i] != src[0]) {
            all_same = false;
            break;
        }
    }
    if (all_same) {
        return {5, src[0]};
    }
    std::vector<uint8_t> raw_pkt(1 + len);
    raw_pkt[0] = 0;
    std::memcpy(raw_pkt.data() + 1, src, len);
    return raw_pkt;
}

void huf0_decode_chunk(
    const uint8_t* csrc,
    size_t clen,
    uint8_t* dst,
    size_t dlen,
    const SharedHufTable* shared_tbl,
    uint8_t* wksp_4k,
    HUF_DTable* local_dtable) {
    if (dlen == 0 || clen == 0) return;
    uint8_t mode = csrc[0];
    if (mode == 0) {
        if (clen < 1 + dlen) throw std::runtime_error("Truncated HUF0 raw packet");
        std::memcpy(dst, csrc + 1, dlen);
        return;
    }
    if (mode == 5) {
        if (clen < 2) throw std::runtime_error("Truncated HUF0 RLE packet");
        std::memset(dst, csrc[1], dlen);
        return;
    }
    if (mode == 1 || mode == 2) {
        if (!shared_tbl || !shared_tbl->valid) throw std::runtime_error("Missing shared HUF0 table");
        size_t res = (mode == 2)
                         ? HUF_decompress4X_usingDTable(dst, dlen, csrc + 1, clen - 1, shared_tbl->dtable.data())
                         : HUF_decompress1X_usingDTable(dst, dlen, csrc + 1, clen - 1, shared_tbl->dtable.data());
        if (HUF_isError(res) || res != dlen) throw std::runtime_error("Invalid shared HUF0 packet");
        return;
    }
    if (clen < 2) throw std::runtime_error("Truncated HUF0 local header");
    uint8_t hsz = csrc[1];
    if (clen <= 2 + static_cast<size_t>(hsz)) throw std::runtime_error("Truncated HUF0 local table");
    local_dtable[0] = 12U | (1U << 8);
    if (HUF_isError(HUF_readDTableX2_wksp(local_dtable, csrc + 2, hsz, wksp_4k, 4096, 0))) {
        throw std::runtime_error("Corrupt HUF0 local DTable");
    }
    const uint8_t* payload = csrc + 2 + hsz;
    size_t plen = clen - 2 - hsz;
    size_t res = (mode == 4)
                     ? HUF_decompress4X_usingDTable(dst, dlen, payload, plen, local_dtable)
                     : HUF_decompress1X_usingDTable(dst, dlen, payload, plen, local_dtable);
    if (HUF_isError(res) || res != dlen) throw std::runtime_error("Invalid local HUF0 packet");
}

struct FseTable {
    std::vector<FSE_CTable> ctable;
    std::vector<uint8_t> header;

    void build(const unsigned* in_counts, size_t total, bool add_pseudocounts = false) {
        if (total == 0) return;
        unsigned adj_counts[256] = {};
        const unsigned* counts = in_counts;
        if (add_pseudocounts) {
            // Add 1 pseudocount per symbol for shared layer tables so unseen bytes in held-out chunks never OOB!
            for (size_t s = 0; s < 256; ++s) adj_counts[s] = in_counts[s] + 1U;
            counts = adj_counts;
            total += 256;
        }
        unsigned max_sym = 255;
        while (max_sym && !counts[max_sym]) --max_sym;
        if (total < 3 || counts[max_sym] == total) return;
        unsigned log = FSE_optimalTableLog(11, total, max_sym);
        short norm[256] = {};
        if (FSE_isError(FSE_normalizeCount(norm, log, counts, total, max_sym, 1))) return;
        uint8_t buf[512];
        size_t n = FSE_writeNCount(buf, sizeof(buf), norm, max_sym, log);
        if (FSE_isError(n)) return;
        ctable.resize(4096);
        std::vector<uint8_t> workspace(16384);
        if (FSE_isError(FSE_buildCTable_wksp(ctable.data(), norm, max_sym, log,
                                              workspace.data(), workspace.size()))) return;
        header.assign(buf, buf + n);
    }
};

std::vector<uint8_t> fse_encode_chunk(const uint8_t* src, size_t len, const FseTable* shared = nullptr) {
    if (!len) return {};
    if (std::all_of(src, src + len, [&](uint8_t b) { return b == src[0]; })) return {2, src[0]};
    FseTable local;
    if (!shared) {
        unsigned counts[256] = {};
        for (size_t i = 0; i < len; ++i) ++counts[src[i]];
        local.build(counts, len, false);
    }
    const auto& table = shared ? *shared : local;
    if (!table.header.empty() && len >= 3) {
        size_t offset = 1 + local.header.size();
        size_t bound = FSE_compressBound(len) + 16;
        std::vector<uint8_t> dst(offset + bound);
        size_t n = FSE_compress_usingCTable(dst.data() + offset, bound, src, len, table.ctable.data());
        if (!FSE_isError(n) && n > 1 && offset + n < len) {
            dst[0] = shared ? 3 : 1;
            std::copy(local.header.begin(), local.header.end(), dst.begin() + 1);
            dst.resize(offset + n);
            return dst;
        }
    }
    std::vector<uint8_t> raw(1 + len);
    raw[0] = 0;
    std::memcpy(raw.data() + 1, src, len);
    return raw;
}

void fse_decode_chunk(const uint8_t* src, size_t len, uint8_t* dst, size_t dlen,
                      const FseTable* shared, uint8_t* workspace, std::vector<uint8_t>& scratch) {
    if (!dlen || !len) return;
    if (src[0] == 0) {
        if (len < 1 + dlen) throw std::runtime_error("Truncated FSE raw packet");
        std::memcpy(dst, src + 1, dlen);
        return;
    }
    if (src[0] == 2) {
        if (len < 2) throw std::runtime_error("Truncated FSE RLE packet");
        std::memset(dst, src[1], dlen);
        return;
    }
    const uint8_t* payload = src + 1;
    size_t size = len - 1;
    if (src[0] == 3) {
        if (!shared || shared->header.empty()) throw std::runtime_error("Missing shared FSE table");
        // libzstd exposes the framed FSE decoder. Reattach the shared header in
        // thread-local scratch, so reconstruction time is included in throughput.
        scratch.resize(shared->header.size() + size);
        std::copy(shared->header.begin(), shared->header.end(), scratch.begin());
        std::memcpy(scratch.data() + shared->header.size(), payload, size);
        payload = scratch.data();
        size = scratch.size();
    }
    if (FSE_decompress_wksp_bmi2(dst, dlen, payload, size, 12, workspace, 16384, 0) != dlen)
        throw std::runtime_error("Invalid FSE packet");
}

// ---------------------------------------------------------------------------
// 3b. Lossless 5-Trit-Per-Byte Base-3 Packing (trit_pack5 & trit_huf0)
// ---------------------------------------------------------------------------
// Packs 20 ternary 2-bit symbols (5 raw bytes = 40 bits) into 4 base-243 bytes (32 bits -> 1.60 bpw, -20% RAM).
// Automatically discovers the <= 3 active 2-bit codepoints per chunk; falls back to mode=0 raw if all 4 appear.

const uint16_t* get_trit5_unpack_lut10(uint8_t s0, uint8_t s1, uint8_t s2) {
    thread_local uint32_t cached_key = 0xFFFFFFFFU;
    thread_local uint16_t lut10[256] = {0};
    uint32_t key = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8) | (static_cast<uint32_t>(s2) << 16);
    if (key != cached_key) {
        uint16_t syms[3] = {static_cast<uint16_t>(s0 & 3U), static_cast<uint16_t>(s1 & 3U), static_cast<uint16_t>(s2 & 3U)};
        for (uint32_t c = 0; c < 243; ++c) {
            uint32_t t0 = c % 3U;
            uint32_t t1 = (c / 3U) % 3U;
            uint32_t t2 = (c / 9U) % 3U;
            uint32_t t3 = (c / 27U) % 3U;
            uint32_t t4 = (c / 81U) % 3U;
            lut10[c] = static_cast<uint16_t>(
                syms[t0] | (syms[t1] << 2) | (syms[t2] << 4) | (syms[t3] << 6) | (syms[t4] << 8));
        }
        for (uint32_t c = 243; c < 256; ++c) lut10[c] = 0;
        cached_key = key;
    }
    return lut10;
}

std::vector<uint8_t> trit_pack5_encode(const uint8_t* src, size_t len, bool with_huf0) {
    if (len == 0) return {};
    if (len < 20) {
        std::vector<uint8_t> raw(1 + len);
        raw[0] = 0;
        std::memcpy(raw.data() + 1, src, len);
        return raw;
    }

    uint32_t mask4 = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = src[i];
        mask4 |= (1U << (b & 3U)) | (1U << ((b >> 2) & 3U)) | (1U << ((b >> 4) & 3U)) | (1U << ((b >> 6) & 3U));
        if (mask4 == 0x0FU) break;
    }
    if (std::popcount(mask4) > 3) {
        std::vector<uint8_t> raw(1 + len);
        raw[0] = 0;
        std::memcpy(raw.data() + 1, src, len);
        return raw;
    }

    uint8_t sym_lut[3] = {0, 0, 0};
    uint8_t code_to_trit[4] = {0, 0, 0, 0};
    uint8_t n_act = 0;
    for (uint8_t c = 0; c < 4; ++c) {
        if ((mask4 >> c) & 1U) {
            sym_lut[n_act] = c;
            code_to_trit[c] = n_act;
            n_act++;
        }
    }

    size_t n_grp5 = len / 5;
    size_t rem = len - n_grp5 * 5;
    size_t packed_len = n_grp5 * 4;
    std::vector<uint8_t> trits_packed(packed_len);

    for (size_t g = 0; g < n_grp5; ++g) {
        const uint8_t* sp = src + g * 5;
        uint64_t raw40 = static_cast<uint64_t>(sp[0]) |
                         (static_cast<uint64_t>(sp[1]) << 8) |
                         (static_cast<uint64_t>(sp[2]) << 16) |
                         (static_cast<uint64_t>(sp[3]) << 24) |
                         (static_cast<uint64_t>(sp[4]) << 32);
        uint8_t* dp = trits_packed.data() + g * 4;
        for (size_t k = 0; k < 4; ++k) {
            uint64_t sub10 = (raw40 >> (10 * k)) & 0x3FFULL;
            uint8_t t0 = code_to_trit[sub10 & 3U];
            uint8_t t1 = code_to_trit[(sub10 >> 2) & 3U];
            uint8_t t2 = code_to_trit[(sub10 >> 4) & 3U];
            uint8_t t3 = code_to_trit[(sub10 >> 6) & 3U];
            uint8_t t4 = code_to_trit[(sub10 >> 8) & 3U];
            dp[k] = static_cast<uint8_t>(t0 + 3U * t1 + 9U * t2 + 27U * t3 + 81U * t4);
        }
    }

    if (with_huf0 && packed_len >= 64) {
        std::vector<uint8_t> huf_pay = huf0_encode_raw_plane(trits_packed.data(), packed_len, nullptr);
        if (4 + rem + huf_pay.size() < 4 + packed_len + rem) {
            std::vector<uint8_t> out(4 + rem + huf_pay.size());
            out[0] = 2;  // mode 2 = trit_pack5 + huf0
            out[1] = sym_lut[0];
            out[2] = sym_lut[1];
            out[3] = sym_lut[2];
            if (rem > 0) std::memcpy(out.data() + 4, src + n_grp5 * 5, rem);
            std::memcpy(out.data() + 4 + rem, huf_pay.data(), huf_pay.size());
            return out;
        }
    }

    if (4 + packed_len + rem >= len) {
        std::vector<uint8_t> raw(1 + len);
        raw[0] = 0;
        std::memcpy(raw.data() + 1, src, len);
        return raw;
    }

    std::vector<uint8_t> out(4 + packed_len + rem);
    out[0] = 1;  // mode 1 = pure branchless trit_pack5
    out[1] = sym_lut[0];
    out[2] = sym_lut[1];
    out[3] = sym_lut[2];
    std::memcpy(out.data() + 4, trits_packed.data(), packed_len);
    if (rem > 0) std::memcpy(out.data() + 4 + packed_len, src + n_grp5 * 5, rem);
    return out;
}

void trit_pack5_decode(
    const uint8_t* csrc,
    size_t clen,
    uint8_t* dst,
    size_t raw_len,
    uint8_t* wksp_4k,
    HUF_DTable* local_dtable,
    std::vector<uint8_t>& scratch_buf) {
    if (raw_len == 0 || clen == 0) return;
    uint8_t mode = csrc[0];
    if (mode == 0) {
        if (clen < 1 + raw_len) return;
        std::memcpy(dst, csrc + 1, raw_len);
        return;
    }

    if (clen < 4) return;
    const uint16_t* lut10 = get_trit5_unpack_lut10(csrc[1], csrc[2], csrc[3]);
    size_t n_grp5 = raw_len / 5;
    size_t rem = raw_len - n_grp5 * 5;
    size_t packed_len = n_grp5 * 4;
    const uint8_t* p_stream = nullptr;

    if (mode == 2) {
        if (clen <= 4 + rem) return;
        if (rem > 0) std::memcpy(dst + n_grp5 * 5, csrc + 4, rem);
        if (scratch_buf.size() < packed_len) scratch_buf.resize(packed_len);
        huf0_decode_chunk(csrc + 4 + rem, clen - 4 - rem, scratch_buf.data(), packed_len, nullptr, wksp_4k, local_dtable);
        p_stream = scratch_buf.data();
    } else {
        if (clen < 4 + packed_len + rem) return;
        p_stream = csrc + 4;
        if (rem > 0) std::memcpy(dst + n_grp5 * 5, csrc + 4 + packed_len, rem);
    }

    size_t g = 0;
    // Unrolled loop writing 5 bytes per 4-byte packed group
    for (; g + 1 < n_grp5; ++g) {
        const uint8_t* sp = p_stream + g * 4;
        uint64_t out40 = static_cast<uint64_t>(lut10[sp[0]]) |
                         (static_cast<uint64_t>(lut10[sp[1]]) << 10) |
                         (static_cast<uint64_t>(lut10[sp[2]]) << 20) |
                         (static_cast<uint64_t>(lut10[sp[3]]) << 30);
        std::memcpy(dst + g * 5, &out40, 5);
    }
    for (; g < n_grp5; ++g) {
        const uint8_t* sp = p_stream + g * 4;
        uint64_t out40 = static_cast<uint64_t>(lut10[sp[0]]) |
                         (static_cast<uint64_t>(lut10[sp[1]]) << 10) |
                         (static_cast<uint64_t>(lut10[sp[2]]) << 20) |
                         (static_cast<uint64_t>(lut10[sp[3]]) << 30);
        uint32_t lo32 = static_cast<uint32_t>(out40 & 0xFFFFFFFFULL);
        std::memcpy(dst + g * 5, &lo32, 4);
        dst[g * 5 + 4] = static_cast<uint8_t>(out40 >> 32);
    }
}

bool parse_zstd_codec(const std::string& name, int& level, bool& long27) {
    long27 = false;
    if (name == "zstd1") { level = 1; return true; }
    if (name == "zstd3" || name == "zstd") { level = 3; return true; }
    if (name == "zstd12") { level = 12; return true; }
    if (name == "zstd19") { level = 19; return true; }
    if (name == "zstd_long27" || name == "zstd19_long") { level = 19; long27 = true; return true; }
    return false;
}

bool is_known_codec(const std::string& name, bool& apple_only) {
    apple_only = (name == "lzbitmap" || name == "lzfse");
    if (apple_only) return true;
    if (name == "lz4" || name == "lz4_hc" || name == "huf0" || name == "fse" ||
        name == "turbopfor" || name == "p4_neon" || name == "trit_pack5" || name == "trit_huf0") {
        return true;
    }
    int zl = 3;
    bool zlong = false;
    return parse_zstd_codec(name, zl, zlong);
}

bool is_known_dict_mode(const std::string& dmode) {
    return dmode == "none" || dmode == "layer_zdict" || dmode == "consensus_prefix" || dmode == "layer_shared_table";
}

// ---------------------------------------------------------------------------
// 4. Unified Codec Context (handles ZDICT, prefix buffers, and shared HUF)
// ---------------------------------------------------------------------------

struct PreparedCodecContext {
    std::string codec;
    std::string dict_mode;
    int zstd_level = 3;
    bool zstd_long27 = false;

    std::vector<uint8_t> raw_dict_buf;  // trained ZDICT or consensus prefix buffer
    ZSTD_CDict* cdict = nullptr;
    ZSTD_DDict* ddict = nullptr;
    size_t planes = 1;
    std::vector<SharedHufTable> huf;
    std::vector<FseTable> fse;

    void configure_planes(const std::string& filter, uint32_t bits) {
        if (filter == "field_split") planes = (bits == 64) ? 8 : ((bits == 32) ? 4 : 2);
        if (filter == "byte_shuffle") planes = (bits >= 16) ? (bits / 8) : 4;
    }

    void train_zdict(const std::vector<std::vector<uint8_t>>& chunks,
                     const std::vector<size_t>& indices) {
        if (indices.empty()) return;
        std::vector<uint8_t> samples;
        std::vector<size_t> sizes;
        if (indices.size() >= 4) {
            size_t count = std::min<size_t>(indices.size(), 32);
            for (size_t k = 0; k < count; ++k) {
                const auto& chunk = chunks[indices[stratified_index(k, count, indices.size())]];
                if (chunk.size() < 64) continue;
                samples.insert(samples.end(), chunk.begin(), chunk.end());
                sizes.push_back(chunk.size());
            }
        } else {
            // Slice large expert/tensor chunks into >=8 virtual sub-blocks so single-sampled-chunk layers can train
            size_t total_b = 0;
            for (size_t idx : indices) total_b += chunks[idx].size();
            if (total_b < 4096) return;
            for (size_t idx : indices) {
                const auto& chunk = chunks[idx];
                size_t sub_cnt = std::max<size_t>(1, std::min<size_t>(8, chunk.size() / 512));
                size_t sub_sz = chunk.size() / sub_cnt;
                if (sub_sz < 64) continue;
                for (size_t s = 0; s < sub_cnt; ++s) {
                    size_t off = s * sub_sz;
                    samples.insert(samples.end(), chunk.begin() + off, chunk.begin() + off + sub_sz);
                    sizes.push_back(sub_sz);
                }
            }
        }
        if (sizes.size() < 4 || samples.size() < 4096) return;
        raw_dict_buf.resize(std::min<size_t>(32768, samples.size() / 2));
        size_t dsz = ZDICT_trainFromBuffer(raw_dict_buf.data(), raw_dict_buf.size(),
                                           samples.data(), sizes.data(), static_cast<unsigned>(sizes.size()));
        if (ZDICT_isError(dsz) || !dsz) {
            raw_dict_buf.clear();
            return;
        }
        raw_dict_buf.resize(dsz);
        cdict = ZSTD_createCDict(raw_dict_buf.data(), dsz, zstd_level);
        ddict = ZSTD_createDDict(raw_dict_buf.data(), dsz);
        if (!cdict || !ddict) throw std::runtime_error("Failed to prepare Zstd dictionary");
    }

    void train_tables(const std::vector<std::vector<uint8_t>>& chunks,
                      const std::vector<size_t>& indices) {
        if (indices.empty()) return;
        size_t total_b = 0;
        for (size_t i : indices) total_b += chunks[i].size();
        if (indices.size() < 2 && total_b < 512) return;
        if (codec == "huf0") huf.resize(planes);
        else fse.resize(planes);
        for (size_t p = 0; p < planes; ++p) {
            unsigned counts[256] = {};
            size_t total = 0;
            for (size_t i : indices) {
                const auto& chunk = chunks[i];
                size_t n = chunk.size() / planes;
                for (size_t j = p * n; j < (p + 1) * n; ++j) counts[chunk[j]]++;
                total += n;
            }
            if (codec == "huf0") huf[p].build(counts, total);
            else fse[p].build(counts, total, true);
        }
    }

    ~PreparedCodecContext() {
        if (cdict) ZSTD_freeCDict(cdict);
        if (ddict) ZSTD_freeDDict(ddict);
    }

    size_t shared_bytes_overhead() const {
        if (dict_mode == "layer_zdict") return raw_dict_buf.size();
        if (dict_mode == "consensus_prefix") return raw_dict_buf.size();
        if (dict_mode == "layer_shared_table") {
            size_t total = 0;
            for (const auto& table : huf) total += table.serialized_header.size();
            for (const auto& table : fse) total += table.header.size();
            return total;
        }
        return 0;
    }
};

std::vector<uint8_t> compress_one_chunk(
    const uint8_t* src,
    size_t len,
    const PreparedCodecContext& ctx) {
    const std::string& c = ctx.codec;
    if (c == "lz4" || c == "lz4_hc") {
        if (len > static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
            std::vector<uint8_t> raw(1 + len);
            raw[0] = 0;
            std::memcpy(raw.data() + 1, src, len);
            return raw;
        }
        int bound = LZ4_compressBound(static_cast<int>(len));
        if (bound <= 0) {
            std::vector<uint8_t> raw(1 + len);
            raw[0] = 0;
            std::memcpy(raw.data() + 1, src, len);
            return raw;
        }
        std::vector<uint8_t> out(1 + static_cast<size_t>(bound));
        int csz = 0;
        if (ctx.dict_mode == "consensus_prefix" && !ctx.raw_dict_buf.empty()) {
            size_t dict_len = std::min<size_t>(ctx.raw_dict_buf.size(), 65536);
            const char* dict_ptr =
                reinterpret_cast<const char*>(ctx.raw_dict_buf.data() + ctx.raw_dict_buf.size() - dict_len);
            if (c == "lz4_hc") {
                LZ4_streamHC_t* st = LZ4_createStreamHC();
                LZ4_resetStreamHC_fast(st, 9);
                LZ4_loadDictHC(st, dict_ptr, static_cast<int>(dict_len));
                csz = LZ4_compress_HC_continue(st, reinterpret_cast<const char*>(src),
                                               reinterpret_cast<char*>(out.data() + 1),
                                               static_cast<int>(len), bound);
                LZ4_freeStreamHC(st);
            } else {
                LZ4_stream_t* st = LZ4_createStream();
                LZ4_loadDict(st, dict_ptr, static_cast<int>(dict_len));
                csz = LZ4_compress_fast_continue(st, reinterpret_cast<const char*>(src),
                                                 reinterpret_cast<char*>(out.data() + 1),
                                                 static_cast<int>(len), bound, 1);
                LZ4_freeStream(st);
            }
        } else {
            if (c == "lz4_hc") {
                csz = LZ4_compress_HC(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(out.data() + 1),
                                      static_cast<int>(len), bound, 9);
            } else {
                csz = LZ4_compress_default(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(out.data() + 1),
                                           static_cast<int>(len), bound);
            }
        }
        if (csz <= 0 || static_cast<size_t>(1 + csz) >= len) {
            std::vector<uint8_t> raw(1 + len);
            raw[0] = 0;
            std::memcpy(raw.data() + 1, src, len);
            return raw;
        }
        out[0] = 1;
        out.resize(1 + static_cast<size_t>(csz));
        return out;
    }

    if (c == "lzbitmap" || c == "lzfse") {
#ifdef __APPLE__
        compression_algorithm algo = (c == "lzbitmap") ? COMPRESSION_LZBITMAP : COMPRESSION_LZFSE;
        std::vector<uint8_t> out(1 + len + 4096);
        size_t csz = compression_encode_buffer(out.data() + 1, out.size() - 1, src, len, nullptr, algo);
        if (csz == 0 || (1 + csz) >= len) {
            std::vector<uint8_t> raw(1 + len);
            raw[0] = 0;
            std::memcpy(raw.data() + 1, src, len);
            return raw;
        }
        out[0] = 1;
        out.resize(1 + csz);
        return out;
#else
        throw std::invalid_argument("Codec '" + c + "' requires Apple libcompression (macOS/iOS)");
#endif
    }

    if (c == "huf0" || c == "fse") {
        const auto encode = [&](const uint8_t* data, size_t n, size_t plane, bool shared) {
            if (c == "huf0")
                return huf0_encode_raw_plane(data, n, shared && !ctx.huf.empty() ? &ctx.huf[plane] : nullptr);
            return fse_encode_chunk(data, n, shared && !ctx.fse.empty() ? &ctx.fse[plane] : nullptr);
        };
        if (ctx.planes == 1 || len % ctx.planes) return encode(src, len, 0, ctx.planes == 1);
        // Mode 6: per-plane payload lengths except the last, then independent packets.
        size_t n = len / ctx.planes;
        std::vector<uint8_t> packet(1 + 4 * (ctx.planes - 1));
        packet[0] = 6;
        for (size_t p = 0; p < ctx.planes; ++p) {
            auto part = encode(src + p * n, n, p, true);
            uint32_t size = static_cast<uint32_t>(part.size());
            if (p + 1 < ctx.planes) std::memcpy(packet.data() + 1 + p * 4, &size, 4);
            packet.insert(packet.end(), part.begin(), part.end());
        }
        auto whole = encode(src, len, 0, false);
        return packet.size() < whole.size() ? std::move(packet) : std::move(whole);
    }

    if (c == "turbopfor" || c == "p4_neon") {
        return p4_neon_compress(src, len);
    }

    if (c == "trit_pack5") {
        return trit_pack5_encode(src, len, false);
    }

    if (c == "trit_huf0") {
        return trit_pack5_encode(src, len, true);
    }

    int zlvl = 3;
    bool zlong = false;
    if (!parse_zstd_codec(c, zlvl, zlong)) {
        throw std::invalid_argument("Unknown codec: " + c);
    }

    // Zstandard variants (zstd1, zstd3, zstd12, zstd19, zstd_long27)
    size_t bound = ZSTD_compressBound(len);
    std::vector<uint8_t> out(bound);
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, ctx.zstd_level);
    if (ctx.zstd_long27) {
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_enableLongDistanceMatching, 1);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, 27);
    }
    size_t csz = 0;
    if (ctx.cdict) {
        csz = ZSTD_compress_usingCDict(cctx, out.data(), out.size(), src, len, ctx.cdict);
    } else if (ctx.dict_mode == "consensus_prefix" && !ctx.raw_dict_buf.empty()) {
        ZSTD_CCtx_refPrefix(cctx, ctx.raw_dict_buf.data(), ctx.raw_dict_buf.size());
        csz = ZSTD_compress2(cctx, out.data(), out.size(), src, len);
    } else {
        csz = ZSTD_compress2(cctx, out.data(), out.size(), src, len);
    }
    ZSTD_freeCCtx(cctx);
    if (ZSTD_isError(csz)) {
        throw std::runtime_error(std::string("ZSTD compress error: ") + ZSTD_getErrorName(csz));
    }
    out.resize(csz);
    return out;
}

struct ThreadDecodeScratch {
    ZSTD_DCtx* zstd_dctx = nullptr;
    std::vector<uint8_t> filter_buf;
    std::vector<uint8_t> trit_buf;
    std::vector<uint8_t> fse_buf;
    std::vector<uint8_t> wksp_16k;
    std::vector<HUF_DTable> local_huf_dtable;

    ThreadDecodeScratch() : wksp_16k(16384, 0), local_huf_dtable(65537, 0) {
        zstd_dctx = ZSTD_createDCtx();
    }
    ~ThreadDecodeScratch() {
        if (zstd_dctx) ZSTD_freeDCtx(zstd_dctx);
    }
    ThreadDecodeScratch(const ThreadDecodeScratch&) = delete;
    ThreadDecodeScratch& operator=(const ThreadDecodeScratch&) = delete;
    ThreadDecodeScratch(ThreadDecodeScratch&& o) noexcept
        : zstd_dctx(o.zstd_dctx),
          filter_buf(std::move(o.filter_buf)),
          trit_buf(std::move(o.trit_buf)),
          fse_buf(std::move(o.fse_buf)),
          wksp_16k(std::move(o.wksp_16k)),
          local_huf_dtable(std::move(o.local_huf_dtable)) {
        o.zstd_dctx = nullptr;
    }
};

void decompress_and_unfilter_one(
    const uint8_t* csrc,
    size_t clen,
    uint8_t* final_dst,
    size_t raw_len,
    size_t stride,
    uint32_t elem_bits,
    const std::string& filter_name,
    const PreparedCodecContext& ctx,
    ThreadDecodeScratch& scratch) {
    if (raw_len == 0) return;
    bool needs_unfilter = (filter_name != "raw");
    if (needs_unfilter && scratch.filter_buf.size() < raw_len) {
        scratch.filter_buf.resize(raw_len);
    }
    uint8_t* codec_dst = needs_unfilter ? scratch.filter_buf.data() : final_dst;

    const std::string& c = ctx.codec;
    if (c == "lz4" || c == "lz4_hc") {
        if (clen == 0) throw std::runtime_error("Empty LZ4 packet");
        if (csrc[0] == 0) {
            if (clen < 1 + raw_len) throw std::runtime_error("Truncated LZ4 raw packet");
            std::memcpy(codec_dst, csrc + 1, raw_len);
        } else if (ctx.dict_mode == "consensus_prefix" && !ctx.raw_dict_buf.empty()) {
            size_t dict_len = std::min<size_t>(ctx.raw_dict_buf.size(), 65536);
            const char* dict_ptr =
                reinterpret_cast<const char*>(ctx.raw_dict_buf.data() + ctx.raw_dict_buf.size() - dict_len);
            int dsz = LZ4_decompress_safe_usingDict(
                reinterpret_cast<const char*>(csrc + 1), reinterpret_cast<char*>(codec_dst),
                static_cast<int>(clen - 1), static_cast<int>(raw_len), dict_ptr, static_cast<int>(dict_len));
            if (dsz < 0 || static_cast<size_t>(dsz) != raw_len) {
                throw std::runtime_error("Invalid LZ4 dict packet");
            }
        } else {
            int dsz = LZ4_decompress_safe(
                reinterpret_cast<const char*>(csrc + 1), reinterpret_cast<char*>(codec_dst),
                static_cast<int>(clen - 1), static_cast<int>(raw_len));
            if (dsz < 0 || static_cast<size_t>(dsz) != raw_len) {
                throw std::runtime_error("Invalid LZ4 packet");
            }
        }
    } else if (c == "lzbitmap" || c == "lzfse") {
#ifdef __APPLE__
        if (clen == 0) throw std::runtime_error("Empty Apple compression packet");
        if (csrc[0] == 0) {
            if (clen < 1 + raw_len) throw std::runtime_error("Truncated Apple compression raw packet");
            std::memcpy(codec_dst, csrc + 1, raw_len);
        } else {
            compression_algorithm algo = (c == "lzbitmap") ? COMPRESSION_LZBITMAP : COMPRESSION_LZFSE;
            compression_decode_buffer(codec_dst, raw_len, csrc + 1, clen - 1, nullptr, algo);
        }
#else
        throw std::invalid_argument("Codec '" + c + "' requires Apple libcompression (macOS/iOS)");
#endif
    } else if (c == "huf0" || c == "fse") {
        size_t planes = (clen && csrc[0] == 6) ? ctx.planes : 1;
        size_t offset = planes > 1 ? 1 + (planes - 1) * 4 : 0;
        if (offset > clen) throw std::runtime_error("Truncated multi-plane packet header");
        size_t n = raw_len / planes;
        for (size_t p = 0; p < planes; ++p) {
            uint32_t size = static_cast<uint32_t>(clen - offset);
            if (p + 1 < planes) std::memcpy(&size, csrc + 1 + p * 4, 4);
            if (offset + size > clen) throw std::runtime_error("Truncated multi-plane packet payload");
            if (c == "huf0") {
                huf0_decode_chunk(csrc + offset, size, codec_dst + p * n, n,
                                  ctx.huf.empty() ? nullptr : &ctx.huf[p],
                                  scratch.wksp_16k.data(), scratch.local_huf_dtable.data());
            } else {
                fse_decode_chunk(csrc + offset, size, codec_dst + p * n, n,
                                 ctx.fse.empty() ? nullptr : &ctx.fse[p],
                                 scratch.wksp_16k.data(), scratch.fse_buf);
            }
            offset += size;
        }
    } else if (c == "turbopfor" || c == "p4_neon") {
        p4_neon_decompress(csrc, clen, codec_dst, raw_len);
    } else if (c == "trit_pack5" || c == "trit_huf0") {
        trit_pack5_decode(csrc, clen, codec_dst, raw_len, scratch.wksp_16k.data(), scratch.local_huf_dtable.data(),
                          scratch.trit_buf);
    } else {
        int zlvl = 3;
        bool zlong = false;
        if (!parse_zstd_codec(c, zlvl, zlong)) {
            throw std::invalid_argument("Unknown codec: " + c);
        }
        size_t dsz = 0;
        if (ctx.ddict) {
            dsz = ZSTD_decompress_usingDDict(scratch.zstd_dctx, codec_dst, raw_len, csrc, clen, ctx.ddict);
        } else if (ctx.dict_mode == "consensus_prefix" && !ctx.raw_dict_buf.empty()) {
            ZSTD_DCtx_refPrefix(scratch.zstd_dctx, ctx.raw_dict_buf.data(), ctx.raw_dict_buf.size());
            dsz = ZSTD_decompressDCtx(scratch.zstd_dctx, codec_dst, raw_len, csrc, clen);
        } else {
            dsz = ZSTD_decompressDCtx(scratch.zstd_dctx, codec_dst, raw_len, csrc, clen);
        }
        if (ZSTD_isError(dsz) || dsz != raw_len) {
            throw std::runtime_error("ZSTD decompress failed");
        }
    }

    if (needs_unfilter) {
        invert_prefilter(filter_name, codec_dst, final_dst, raw_len, stride, elem_bits);
    }
}

bool is_compatible_dict_codec(const std::string& dict_mode, const std::string& codec_name, const std::string& chunk_lbl) {
    if (dict_mode == "none") return true;
    int zl = 3;
    bool zlong = false;
    bool is_zstd = parse_zstd_codec(codec_name, zl, zlong);
    if (chunk_lbl == "layer" || chunk_lbl == "layer_slab") return false;  // Layer slab has nothing left to amortize across
    if (dict_mode == "layer_zdict") return is_zstd && !zlong;
    if (dict_mode == "consensus_prefix") return (codec_name == "lz4" || codec_name == "lz4_hc" || (is_zstd && !zlong));
    if (dict_mode == "layer_shared_table") return (codec_name == "huf0" || codec_name == "fse");
    return false;
}

size_t parse_fixed_chunk_bytes(const std::string& s) {
    if (s.empty()) return 0;
    size_t pos = 0;
    uint64_t val = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        uint64_t digit = static_cast<uint64_t>(s[pos] - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) return 0;
        val = val * 10ULL + digit;
        pos++;
    }
    if (pos == 0 || val == 0) return 0;
    std::string suf;
    suf.reserve(s.size() - pos);
    for (size_t i = pos; i < s.size(); ++i) {
        char ch = s[i];
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        suf.push_back(ch);
    }
    uint64_t mult = 0;
    if (suf.empty() || suf == "b") mult = 1ULL;
    else if (suf == "k" || suf == "kb" || suf == "kib") mult = 1024ULL;
    else if (suf == "m" || suf == "mb" || suf == "mib") mult = 1024ULL * 1024ULL;
    else return 0;
    if (val > (1ULL << 30) / mult) return 0;  // cap fixed chunks at 1 GiB
    return static_cast<size_t>(val * mult);
}

struct ChunkCorpus {
    std::vector<std::vector<uint8_t>> chunks;
    std::vector<size_t> strides;
    std::vector<int32_t> layers;
    std::vector<uint8_t> consensus_prefix;
    uint64_t total_raw_bytes = 0;
};

ChunkCorpus build_chunk_corpus(
    const std::vector<TensorDescriptor>& tensors,
    const std::string& chunk_label,
    size_t max_bytes) {
    size_t fixed_sz = parse_fixed_chunk_bytes(chunk_label);
    const bool is_tensor = chunk_label == "tensor";
    const bool expert = chunk_label == "expert" || chunk_label == "expert_bundle";
    const bool layer = chunk_label == "layer" || chunk_label == "layer_slab";
    if (fixed_sz == 0 && !is_tensor && !expert && !layer) {
        throw std::invalid_argument("Unknown chunk label: " + chunk_label);
    }

    ChunkCorpus corp{};
    if (tensors.empty()) return corp;

    uint32_t elem_bits = logical_bit_width(tensors[0].dtype);

    auto stride_bytes_for = [&](const TensorDescriptor& td) -> size_t {
        if (elem_bits == 2) return std::max<size_t>(1, static_cast<size_t>(td.cols / 4));
        if (elem_bits == 4) return std::max<size_t>(1, static_cast<size_t>(td.cols / 2));
        return std::max<size_t>(1, static_cast<size_t>((td.cols * elem_bits) / 8));
    };

    std::map<std::pair<int32_t, int32_t>, size_t> bundles;
    uint64_t total = 0;
    for (const auto& td : tensors) total += td.byte_length;
    const size_t elem_bytes = std::max<size_t>(1, elem_bits / 8);
    max_bytes -= max_bytes % elem_bytes;
    if (!total || !max_bytes) return corp;

    // Assign chunk slots to stratified positions in the virtual byte stream.
    // This also varies the layers selected when there are more tensors than slots.
    const size_t unit = std::min(max_bytes, fixed_sz ? fixed_sz : size_t(256));
    const size_t slots = max_bytes / unit;
    uint64_t seen = 0;
    size_t assigned = 0;
    for (const auto& td : tensors) {
        seen += td.byte_length;
        size_t budget = td.byte_length;
        if (total > max_bytes) {
            const size_t begin = assigned;
            while (assigned < slots && stratified_index(assigned, slots, total) < seen) ++assigned;
            budget = (assigned - begin) * unit;
        }
        if (!budget || !td.byte_length) continue;
        size_t stride = stride_bytes_for(td);
        auto add_chunk = [&]() {
            corp.strides.push_back(stride);
            corp.layers.push_back(td.layer_idx);
            corp.chunks.emplace_back();
            return corp.chunks.size() - 1;
        };
        if (fixed_sz) {
            auto v = MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length, false);
            size_t count = (v.size() + fixed_sz - 1) / fixed_sz;
            size_t keep = std::min(count, (budget + fixed_sz - 1) / fixed_sz);
            for (size_t i = 0; i < keep; ++i) {
                size_t off = stratified_index(i, keep, count) * fixed_sz;
                size_t take = std::min({fixed_sz, v.size() - off, budget});
                auto idx = add_chunk();
                corp.chunks[idx].assign(v.data() + off, v.data() + off + take);
                corp.total_raw_bytes += take;
                budget -= take;
            }
            v.evict_pages();
        } else {
            TensorSample sample(td, budget);
            size_t idx;
            if (expert || layer) {
                auto [it, inserted] = bundles.emplace(std::make_pair(td.layer_idx, layer ? -1 : td.expert_idx),
                                                      corp.chunks.size());
                if (inserted) add_chunk();
                idx = it->second;
            } else {
                idx = add_chunk();
            }
            auto& chunk = corp.chunks[idx];
            chunk.insert(chunk.end(), sample.data(), sample.data() + sample.size());
            corp.total_raw_bytes += sample.size();
            sample.evict_pages();
        }
    }
    for (size_t i = 0; i < corp.chunks.size(); ++i)
        corp.strides[i] = std::min(corp.strides[i], corp.chunks[i].size());

    // Build the prefix from up to 16 chunks distributed across the corpus.
    if (corp.chunks.size() >= 2) {
        size_t p_len = 65536;
        size_t n_use = std::min<size_t>(corp.chunks.size(), 16);
        size_t selected[16];
        for (size_t i = 0; i < n_use; ++i) {
            selected[i] = stratified_index(i, n_use, corp.chunks.size());
            p_len = std::min(p_len, corp.chunks[selected[i]].size());
        }
        corp.consensus_prefix.resize(p_len, 0);
        uint16_t cnts[256];
        for (size_t pos = 0; pos < p_len; ++pos) {
            std::memset(cnts, 0, sizeof(cnts));
            for (size_t c = 0; c < n_use; ++c) cnts[corp.chunks[selected[c]][pos]]++;
            uint16_t best_c = cnts[0];
            uint8_t best_v = 0;
            for (uint32_t v = 1; v < 256; ++v) {
                if (cnts[v] > best_c) {
                    best_c = cnts[v];
                    best_v = static_cast<uint8_t>(v);
                }
            }
            corp.consensus_prefix[pos] = best_v;
        }
    }
    return corp;
}

}  // namespace

size_t measured_fse_bytes(const std::vector<uint8_t>& indices) {
    constexpr size_t chunk = 16384;
    std::vector<uint8_t> decoded(chunk), workspace(16384), scratch;
    size_t total = 0;
    for (size_t off = 0; off < indices.size(); off += chunk) {
        size_t n = std::min(chunk, indices.size() - off);
        auto packet = fse_encode_chunk(indices.data() + off, n);
        fse_decode_chunk(packet.data(), packet.size(), decoded.data(), n, nullptr, workspace.data(), scratch);
        if (std::memcmp(decoded.data(), indices.data() + off, n)) throw std::runtime_error("P8 index roundtrip failed");
        total += sizeof(uint32_t) + packet.size();  // chunk length plus packet (including table)
    }
    return total;
}

std::vector<uint8_t> test_filter_codec_roundtrip(
    const uint8_t* data,
    size_t len,
    size_t stride_cols,
    uint32_t elem_bits,
    const std::string& filter_name,
    const std::string& codec_name) {
    std::vector<uint8_t> filtered(len);
    apply_prefilter(filter_name, data, filtered.data(), len, stride_cols, elem_bits);

    PreparedCodecContext ctx;
    ctx.codec = codec_name;
    ctx.configure_planes(filter_name, elem_bits);
    ctx.dict_mode = "none";
    parse_zstd_codec(codec_name, ctx.zstd_level, ctx.zstd_long27);

    std::vector<uint8_t> comp = compress_one_chunk(filtered.data(), len, ctx);
    std::vector<uint8_t> out(len);
    ThreadDecodeScratch scratch;
    decompress_and_unfilter_one(
        comp.data(), comp.size(), out.data(), len, stride_cols, elem_bits, filter_name, ctx, scratch);
    return out;
}

std::vector<CodecBenchmarkPoint> run_probe_p7(
    const std::vector<TensorDescriptor>& tensors,
    const P7SweepConfig& cfg) {
    for (const auto& dmode : cfg.dict_modes) {
        if (!is_known_dict_mode(dmode)) {
            throw std::invalid_argument("Unknown dict_mode: " + dmode);
        }
    }
    for (const auto& codec : cfg.codecs) {
        bool apple_only = false;
        if (!is_known_codec(codec, apple_only)) {
            throw std::invalid_argument("Unknown codec: " + codec);
        }
    }
    for (const auto& chunk_lbl : cfg.chunks) {
        size_t fixed_sz = parse_fixed_chunk_bytes(chunk_lbl);
        if (fixed_sz == 0 && chunk_lbl != "tensor" && chunk_lbl != "expert" &&
            chunk_lbl != "expert_bundle" && chunk_lbl != "layer" && chunk_lbl != "layer_slab") {
            throw std::invalid_argument("Unknown chunk label: " + chunk_lbl);
        }
    }

    std::vector<CodecBenchmarkPoint> results;
    if (tensors.empty()) return results;

    uint32_t elem_bits = logical_bit_width(tensors[0].dtype);
    uint64_t full_group_bytes = 0;
    std::map<int32_t, uint64_t> full_layer_bytes;
    for (const auto& td : tensors) {
        full_group_bytes += td.byte_length;
        full_layer_bytes[td.layer_idx] += td.byte_length;
    }

    for (const auto& chunk_lbl : cfg.chunks) {
        ChunkCorpus corp = build_chunk_corpus(tensors, chunk_lbl, cfg.max_eval_bytes);
        if (corp.chunks.empty() || corp.total_raw_bytes == 0) continue;

        for (const auto& filt : cfg.filters) {
            // Pre-filter all chunks once
            std::vector<std::vector<uint8_t>> filtered_chunks(corp.chunks.size());
            for (size_t i = 0; i < corp.chunks.size(); ++i) {
                filtered_chunks[i].resize(corp.chunks[i].size());
                apply_prefilter(filt, corp.chunks[i].data(), filtered_chunks[i].data(),
                                corp.chunks[i].size(), corp.strides[i], elem_bits);
            }

            // Build filtered consensus prefix if needed
            std::vector<uint8_t> filtered_consensus;
            if (!corp.consensus_prefix.empty()) {
                filtered_consensus.resize(corp.consensus_prefix.size());
                apply_prefilter(filt, corp.consensus_prefix.data(), filtered_consensus.data(),
                                corp.consensus_prefix.size(),
                                std::min(corp.strides[0], corp.consensus_prefix.size()), elem_bits);
            }

            for (const auto& codec : cfg.codecs) {
#ifndef __APPLE__
                if (codec == "lzbitmap" || codec == "lzfse") continue;
#endif
                for (const auto& dmode : cfg.dict_modes) {
                    if (!is_compatible_dict_codec(dmode, codec, chunk_lbl)) continue;

                    PreparedCodecContext ctx;
                    ctx.codec = codec;
                    ctx.configure_planes(filt, elem_bits);
                    ctx.dict_mode = dmode;
                    parse_zstd_codec(codec, ctx.zstd_level, ctx.zstd_long27);

                    if (dmode == "consensus_prefix") {
                        if (filtered_consensus.empty()) continue;
                        ctx.raw_dict_buf = filtered_consensus;
                    }

                    // Target 2 MiB for slow Zstd levels, rounding up to whole chunks.
                    size_t eval_chunk_count = filtered_chunks.size();
                    constexpr size_t slow_cap = 2ULL * 1024 * 1024;
                    if (ctx.zstd_level >= 12 && corp.total_raw_bytes > slow_cap) {
                        eval_chunk_count = (eval_chunk_count * slow_cap + corp.total_raw_bytes - 1) / corp.total_raw_bytes;
                    }
                    std::vector<size_t> selected(eval_chunk_count);
                    std::set<int32_t> layers;
                    uint64_t active_raw_bytes = 0;
                    for (size_t i = 0; i < eval_chunk_count; ++i) {
                        size_t j = stratified_index(i, eval_chunk_count, filtered_chunks.size());
                        selected[i] = j;
                        active_raw_bytes += filtered_chunks[j].size();
                        if (corp.layers[j] >= 0) layers.insert(corp.layers[j]);
                    }

                    // Layer-local dictionaries are trained per layer and amortized proportionally
                    // to the fraction of that layer evaluated in `selected` (1.0x when unsampled!).
                    uint64_t shared_bytes = 0;
                    if (ctx.shared_bytes_overhead() > 0 && active_raw_bytes > 0) {
                        double g_frac = static_cast<double>(active_raw_bytes) /
                                        static_cast<double>(std::max<uint64_t>(active_raw_bytes, full_group_bytes));
                        shared_bytes = std::max<uint64_t>(
                            1, static_cast<uint64_t>(std::llround(static_cast<double>(ctx.shared_bytes_overhead()) * g_frac)));
                    }
                    std::map<int32_t, PreparedCodecContext> contexts;
                    std::vector<const PreparedCodecContext*> chunk_ctx(eval_chunk_count, &ctx);
                    if (dmode == "layer_shared_table" || dmode == "layer_zdict") {
                        std::map<int32_t, std::vector<size_t>> by_layer;
                        for (size_t i : selected) by_layer[corp.layers[i]].push_back(i);
                        for (const auto& [layer, indices] : by_layer) {
                            auto& local = contexts[layer];
                            local.codec = codec;
                            local.dict_mode = dmode;
                            local.planes = ctx.planes;
                            local.zstd_level = ctx.zstd_level;
                            if (dmode == "layer_shared_table") local.train_tables(filtered_chunks, indices);
                            else local.train_zdict(filtered_chunks, indices);
                            size_t raw_ovh = local.shared_bytes_overhead();
                            if (raw_ovh > 0) {
                                uint64_t layer_sampled = 0;
                                for (size_t ci : indices) layer_sampled += filtered_chunks[ci].size();
                                uint64_t layer_full = std::max<uint64_t>(layer_sampled, full_layer_bytes[layer]);
                                double frac = static_cast<double>(layer_sampled) / static_cast<double>(std::max<uint64_t>(1, layer_full));
                                shared_bytes += std::max<uint64_t>(
                                    1, static_cast<uint64_t>(std::llround(static_cast<double>(raw_ovh) * frac)));
                            }
                        }
                        if (!shared_bytes) continue;
                        for (size_t i = 0; i < eval_chunk_count; ++i)
                            chunk_ctx[i] = &contexts.at(corp.layers[selected[i]]);
                    }

                    // Compress evaluated chunks
                    std::vector<std::vector<uint8_t>> comp_chunks(eval_chunk_count);
                    uint64_t comp_payload_bytes = 0;
                    for (size_t i = 0; i < eval_chunk_count; ++i) {
                        comp_chunks[i] = compress_one_chunk(filtered_chunks[selected[i]].data(), filtered_chunks[selected[i]].size(), *chunk_ctx[i]);
                        comp_payload_bytes += comp_chunks[i].size();
                    }

                    uint64_t total_comp_bytes = comp_payload_bytes + shared_bytes;

                    // Verify 100% bit-exact roundtrip before timing
                    std::vector<std::vector<uint8_t>> out_bufs(eval_chunk_count);
                    bool verified = true;
                    {
                        ThreadDecodeScratch verify_scratch;
                        for (size_t i = 0; i < eval_chunk_count; ++i) {
                            out_bufs[i].assign(corp.chunks[selected[i]].size(), 0);
                            decompress_and_unfilter_one(
                                comp_chunks[i].data(), comp_chunks[i].size(),
                                out_bufs[i].data(), corp.chunks[selected[i]].size(),
                                corp.strides[selected[i]], elem_bits, filt, *chunk_ctx[i], verify_scratch);
                            if (out_bufs[i] != corp.chunks[selected[i]]) {
                                verified = false;
                                break;
                            }
                        }
                    }

                    if (!verified) throw std::runtime_error("P7 roundtrip failed for " + filt + "/" + codec + "/" + dmode);

                    // Live hardware-calibrated 1T and NT decompression benchmark (under benchmark mutex)
                    double gbps_1t = 0.0;
                    double gbps_nt = 0.0;
                    uint32_t nt = std::max<uint32_t>(1, cfg.multi_threads);
                    {
                        std::lock_guard<std::mutex> b_lock(hardware_benchmark_mutex());
                        pin_current_thread_pcore_qos();

                        // Target >= 32 MB decoded or at least 2 passes
                        size_t passes_1t = std::max<size_t>(
                            2, static_cast<size_t>((32ULL * 1024 * 1024) / std::max<uint64_t>(1, active_raw_bytes)));
                        passes_1t = std::min<size_t>(passes_1t, 64);

                        ThreadDecodeScratch s1;
                        auto t0 = std::chrono::steady_clock::now();
                        for (size_t p = 0; p < passes_1t; ++p) {
                            for (size_t i = 0; i < eval_chunk_count; ++i) {
                                decompress_and_unfilter_one(
                                    comp_chunks[i].data(), comp_chunks[i].size(),
                                    out_bufs[i].data(), corp.chunks[selected[i]].size(),
                                    corp.strides[selected[i]], elem_bits, filt, *chunk_ctx[i], s1);
                            }
                        }
                        auto t1 = std::chrono::steady_clock::now();
                        double sec_1t = std::chrono::duration<double>(t1 - t0).count();
                        double bytes_1t = static_cast<double>(active_raw_bytes) * static_cast<double>(passes_1t);
                        gbps_1t = (sec_1t > 0.0) ? (bytes_1t / (sec_1t * 1e9)) : 0.0;

                        if (nt > 1 && eval_chunk_count >= 2) {
                            size_t total_jobs = eval_chunk_count * passes_1t;
                            std::vector<ThreadDecodeScratch> worker_scratch(nt);
                            // Replicate output buffers per thread to prevent false sharing / write races
                            std::vector<std::vector<uint8_t>> thread_out(nt);
                            size_t max_chunk_sz = 0;
                            for (size_t i = 0; i < eval_chunk_count; ++i) {
                                max_chunk_sz = std::max(max_chunk_sz, corp.chunks[selected[i]].size());
                            }
                            for (uint32_t w = 0; w < nt; ++w) thread_out[w].resize(max_chunk_sz);

                            auto mt0 = std::chrono::steady_clock::now();
                            parallel_for(total_jobs, nt, [&](size_t job_idx, size_t wid) {
                                size_t ci = job_idx % eval_chunk_count;
                                decompress_and_unfilter_one(
                                    comp_chunks[ci].data(), comp_chunks[ci].size(),
                                    thread_out[wid].data(), corp.chunks[selected[ci]].size(),
                                    corp.strides[selected[ci]], elem_bits, filt, *chunk_ctx[ci], worker_scratch[wid]);
                            });
                            auto mt1 = std::chrono::steady_clock::now();
                            double sec_nt = std::chrono::duration<double>(mt1 - mt0).count();
                            gbps_nt = (sec_nt > 0.0) ? (bytes_1t / (sec_nt * 1e9)) : gbps_1t;
                        } else {
                            gbps_nt = gbps_1t;
                        }
                    }

                    uint64_t logical_elems = logical_element_count(active_raw_bytes, tensors[0].dtype);
                    double ratio = total_comp_bytes ? static_cast<double>(active_raw_bytes) / total_comp_bytes : 1.0;
                    double base_bpw = (tensors[0].physical_bpw > 0.0)
                                          ? tensors[0].physical_bpw
                                          : static_cast<double>(elem_bits);
                    double eff_bpw = (tensors[0].physical_bpw > 0.0 && active_raw_bytes > 0)
                                         ? ((static_cast<double>(total_comp_bytes) / static_cast<double>(active_raw_bytes)) * base_bpw)
                                         : (logical_elems ? (static_cast<double>(total_comp_bytes) * 8.0) / logical_elems : base_bpw);

                    auto calc_net_io = [&](double decomp_gbps) -> double {
                        if (decomp_gbps <= 0.0 || cfg.disk_bw_gbps <= 0.0) return 0.0;
                        double raw_gb = static_cast<double>(active_raw_bytes) / 1e9;
                        double comp_gb = static_cast<double>(total_comp_bytes) / 1e9;
                        double t_io = comp_gb / cfg.disk_bw_gbps;
                        double t_cpu = raw_gb / decomp_gbps;
                        return raw_gb / (t_io + t_cpu);
                    };

                    CodecBenchmarkPoint pt{};
                    pt.chunk_label = chunk_lbl;
                    pt.chunk_bytes_avg = active_raw_bytes / eval_chunk_count;
                    pt.filter_name = filt;
                    pt.codec_name = codec;
                    pt.dict_mode = dmode;
                    pt.raw_bytes = active_raw_bytes;
                    pt.sampled_layers.assign(layers.begin(), layers.end());
                    pt.compressed_bytes = total_comp_bytes;
                    pt.shared_dict_bytes = shared_bytes;
                    pt.ratio = ratio;
                    pt.effective_bpw = eff_bpw;
                    pt.decomp_1t_gbps = gbps_1t;
                    pt.decomp_nt_gbps = gbps_nt;
                    pt.multi_threads = nt;
                    pt.net_io_1t_gbps = calc_net_io(gbps_1t);
                    pt.net_io_nt_gbps = calc_net_io(gbps_nt);
                    pt.io_accelerating = (pt.net_io_1t_gbps > cfg.disk_bw_gbps);
                    pt.io_accelerating_nt = (pt.net_io_nt_gbps > cfg.disk_bw_gbps);
                    pt.bit_exact_verified = verified;
                    results.push_back(std::move(pt));
                }
            }
        }
    }

    // Mark 2D Pareto frontier (maximizing ratio AND maximizing decomp_1t_gbps)
    for (size_t i = 0; i < results.size(); ++i) {
        bool dominated = false;
        for (size_t j = 0; j < results.size(); ++j) {
            if (i == j) continue;
            bool ge_both = (results[j].ratio >= results[i].ratio) &&
                           (results[j].decomp_1t_gbps >= results[i].decomp_1t_gbps);
            bool gt_one = (results[j].ratio > results[i].ratio + 1e-4) ||
                          (results[j].decomp_1t_gbps > results[i].decomp_1t_gbps + 1e-3);
            if (ge_both && gt_one) {
                dominated = true;
                break;
            }
        }
        results[i].is_pareto = !dominated;
    }

    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
        if (a.net_io_1t_gbps != b.net_io_1t_gbps) return a.net_io_1t_gbps > b.net_io_1t_gbps;
        return a.ratio > b.ratio;
    });
    return results;
}

}  // namespace wxray
