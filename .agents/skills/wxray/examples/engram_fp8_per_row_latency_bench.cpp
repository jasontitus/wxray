// Reproducible Cold-DRAM Random-Access Unpack Latency Benchmark for Sparse FP8 + E8M0 N-Gram Lookup Tables
// (e.g., DeepSeek-V4.1 Engram: 2 layers x 24 hash heads = 48 scattered 256B FP8 + 8B E8M0 row gathers per token).
//
// Build & run on macOS (Homebrew zstd):
//   clang++ -std=c++20 -O3 -mcpu=native -I/opt/homebrew/include -L/opt/homebrew/lib -lzstd \
//     .agents/skills/wxray/examples/engram_fp8_per_row_latency_bench.cpp -o /tmp/engram_bench && /tmp/engram_bench
//
// Build & run on Linux:
//   clang++ -std=c++20 -O3 -march=native .agents/skills/wxray/examples/engram_fp8_per_row_latency_bench.cpp \
//     -lzstd -o /tmp/engram_bench && /tmp/engram_bench

#include <zstd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 12-bit table-driven 4-way interleaved rANS single-row (256-byte) codec (16 KB L1-resident global shared table)
struct Rans12Table {
    uint16_t freq[256];
    uint16_t cum[257];
    uint8_t slot_to_sym[4096];
};

static Rans12Table build_engram_rans_table(const uint64_t hist[256], uint64_t total) {
    Rans12Table t{};
    uint32_t sum = 0;
    int max_s = 0;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] == 0) {
            t.freq[s] = 0;
        } else {
            uint32_t f = std::max<uint32_t>(1, static_cast<uint32_t>((hist[s] * 4096ULL) / total));
            t.freq[s] = static_cast<uint16_t>(f);
            sum += f;
            if (hist[s] > hist[max_s]) max_s = s;
        }
    }
    while (sum > 4096) {
        for (int s = 0; s < 256 && sum > 4096; ++s) {
            if (t.freq[s] > 2) {
                t.freq[s]--;
                sum--;
            }
        }
    }
    if (sum < 4096) {
        t.freq[max_s] += static_cast<uint16_t>(4096 - sum);
    }
    t.cum[0] = 0;
    for (int s = 0; s < 256; ++s) {
        t.cum[s + 1] = t.cum[s] + t.freq[s];
        for (uint16_t k = t.cum[s]; k < t.cum[s + 1]; ++k) {
            t.slot_to_sym[k] = static_cast<uint8_t>(s);
        }
    }
    return t;
}

static std::vector<uint8_t> rans4_encode_row256(const uint8_t* row256, const Rans12Table& t) {
    constexpr uint32_t RANS_L = 1U << 16;
    uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    std::vector<uint8_t> rev_bytes;
    rev_bytes.reserve(240);
    for (int i = 252; i >= 0; i -= 4) {
        for (int lane = 3; lane >= 0; --lane) {
            uint8_t sym = row256[i + lane];
            uint32_t f = t.freq[sym];
            uint32_t c = t.cum[sym];
            uint32_t x = st[lane];
            uint32_t x_max = ((RANS_L >> 12) << 16) * f;
            while (x >= x_max) {
                rev_bytes.push_back(static_cast<uint8_t>(x & 0xFF));
                rev_bytes.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
                x >>= 16;
            }
            st[lane] = ((x / f) << 12) + (x % f) + c;
        }
    }
    std::vector<uint8_t> out(16 + rev_bytes.size());
    std::memcpy(out.data(), st, 16);
    for (size_t i = 0; i < rev_bytes.size(); ++i) {
        out[16 + i] = rev_bytes[rev_bytes.size() - 1 - i];
    }
    return out;
}

static inline void rans4_decode_row256(
    const uint8_t* __restrict cptr,
    size_t clen,
    const Rans12Table& t,
    uint8_t* __restrict dst256) {
    uint32_t st[4];
    std::memcpy(st, cptr, 16);
    const uint8_t* ptr = cptr + 16;
    const uint8_t* end = cptr + clen;
    for (size_t i = 0; i < 256; i += 4) {
        uint32_t m0 = st[0] & 0xFFFU;
        uint32_t m1 = st[1] & 0xFFFU;
        uint32_t m2 = st[2] & 0xFFFU;
        uint32_t m3 = st[3] & 0xFFFU;
        uint8_t s0 = t.slot_to_sym[m0];
        uint8_t s1 = t.slot_to_sym[m1];
        uint8_t s2 = t.slot_to_sym[m2];
        uint8_t s3 = t.slot_to_sym[m3];
        dst256[i + 0] = s0;
        dst256[i + 1] = s1;
        dst256[i + 2] = s2;
        dst256[i + 3] = s3;
        st[0] = t.freq[s0] * (st[0] >> 12) + m0 - t.cum[s0];
        st[1] = t.freq[s1] * (st[1] >> 12) + m1 - t.cum[s1];
        st[2] = t.freq[s2] * (st[2] >> 12) + m2 - t.cum[s2];
        st[3] = t.freq[s3] * (st[3] >> 12) + m3 - t.cum[s3];
        if (st[0] < (1U << 16) && ptr + 2 <= end) {
            st[0] = (st[0] << 16) | ptr[1] | (uint32_t(ptr[0]) << 8);
            ptr += 2;
        }
        if (st[1] < (1U << 16) && ptr + 2 <= end) {
            st[1] = (st[1] << 16) | ptr[1] | (uint32_t(ptr[0]) << 8);
            ptr += 2;
        }
        if (st[2] < (1U << 16) && ptr + 2 <= end) {
            st[2] = (st[2] << 16) | ptr[1] | (uint32_t(ptr[0]) << 8);
            ptr += 2;
        }
        if (st[3] < (1U << 16) && ptr + 2 <= end) {
            st[3] = (st[3] << 16) | ptr[1] | (uint32_t(ptr[0]) << 8);
            ptr += 2;
        }
    }
}

// Fixed-slot 7-bit stripped FP8 row (224B) + 3-byte 8x3b E8M0 scale + sparse bit6=0 patch
static inline void unpack_7b_row256(
    const uint8_t* __restrict pk224,
    const uint8_t* __restrict exc_idx,
    uint8_t n_exc,
    uint32_t packed_scales24,
    const uint8_t scale_lut[8],
    uint8_t* __restrict out_w256,
    uint8_t* __restrict out_s8) {
    for (int k = 0; k < 8; ++k) {
        out_s8[k] = scale_lut[(packed_scales24 >> (3 * k)) & 7U];
    }
    for (size_t g = 0; g < 32; ++g) {
        uint64_t w56 = 0;
        std::memcpy(&w56, pk224 + g * 7, 7);
        for (int j = 0; j < 8; ++j) {
            uint8_t v7 = static_cast<uint8_t>((w56 >> (7 * j)) & 0x7FU);
            out_w256[g * 8 + j] = static_cast<uint8_t>(((v7 & 0x40U) << 1) | 0x40U | (v7 & 0x3FU));
        }
    }
    for (uint8_t e = 0; e < n_exc; ++e) {
        out_w256[exc_idx[e]] &= ~uint8_t(0x40U);
    }
}

int main() {
    // 264 MB cold pool (1,048,576 rows x 264B > 128 MB Apple M-Ultra SLC)
    constexpr size_t N_ROWS = 1024 * 1024;
    std::vector<uint8_t> raw_w(N_ROWS * 256);
    std::vector<uint8_t> raw_s(N_ROWS * 8);

    uint64_t seed = 1214;
    uint64_t hist[256] = {0};
    const uint8_t scale_lut[8] = {124, 125, 126, 127, 128, 129, 130, 131};
    for (size_t i = 0; i < N_ROWS * 256; ++i) {
        uint64_t r = splitmix64(seed);
        uint8_t sign = (r & 1ULL) ? 0x80U : 0x00U;
        uint8_t b6 = ((r >> 8) % 10000ULL < 9881ULL) ? 0x40U : 0x00U;
        uint8_t b5 = ((r >> 24) % 1000ULL < 826ULL) ? 0x20U : 0x00U;
        uint8_t low5 = static_cast<uint8_t>((r >> 40) & 0x1FU);
        if (((r >> 46) % 100ULL) < 14ULL) low5 &= 0x1BU;
        uint8_t v = sign | b6 | b5 | low5;
        raw_w[i] = v;
        hist[v]++;
    }
    for (size_t i = 0; i < N_ROWS * 8; ++i) {
        uint64_t r = splitmix64(seed);
        uint8_t idx = ((r % 100ULL) < 82ULL) ? 3 : (((r % 100ULL) < 94ULL) ? 2 : static_cast<uint8_t>(r % 7ULL));
        raw_s[i] = scale_lut[idx];
    }

    struct FixedSlot240 {
        uint8_t pk224[224];
        uint32_t s24;
        uint8_t n_exc;
        uint8_t exc[11];
    };
    static_assert(sizeof(FixedSlot240) == 240);
    std::vector<FixedSlot240> pool_7b(N_ROWS);
    for (size_t r = 0; r < N_ROWS; ++r) {
        const uint8_t* rw = raw_w.data() + r * 256;
        auto& sl = pool_7b[r];
        sl.n_exc = 0;
        for (size_t g = 0; g < 32; ++g) {
            uint64_t w56 = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t v = rw[g * 8 + j];
                if ((v & 0x40U) == 0 && sl.n_exc < 11) {
                    sl.exc[sl.n_exc++] = static_cast<uint8_t>(g * 8 + j);
                }
                uint64_t v7 = ((v & 0x80U) >> 1) | (v & 0x3FU);
                w56 |= (v7 << (7 * j));
            }
            std::memcpy(sl.pk224 + g * 7, &w56, 7);
        }
        sl.s24 = 0x333333U;
    }

    Rans12Table rans_tab = build_engram_rans_table(hist, N_ROWS * 256);
    std::vector<uint64_t> rans_offs(N_ROWS + 1, 0);
    std::vector<uint8_t> rans_pool;
    rans_pool.reserve(N_ROWS * 225);
    constexpr size_t ENCODE_SUB = 65536;
    std::vector<std::vector<uint8_t>> sub_enc(ENCODE_SUB);
    for (size_t r = 0; r < ENCODE_SUB; ++r) {
        sub_enc[r] = rans4_encode_row256(raw_w.data() + r * 256, rans_tab);
    }
    for (size_t r = 0; r < N_ROWS; ++r) {
        rans_offs[r] = rans_pool.size();
        const auto& e = sub_enc[r & (ENCODE_SUB - 1)];
        rans_pool.insert(rans_pool.end(), e.begin(), e.end());
    }
    rans_offs[N_ROWS] = rans_pool.size();

    constexpr size_t CHUNK_ROWS = 64;  // 16 KB = 64 rows
    constexpr size_t N_CHUNKS = N_ROWS / CHUNK_ROWS;
    std::vector<uint64_t> zstd_offs(N_CHUNKS + 1, 0);
    std::vector<uint8_t> zstd_pool;
    zstd_pool.reserve(N_ROWS * 215);
    std::vector<std::vector<uint8_t>> sub_zstd(1024);
    for (size_t c = 0; c < 1024; ++c) {
        size_t bnd = ZSTD_compressBound(16384);
        sub_zstd[c].resize(bnd);
        size_t csz = ZSTD_compress(sub_zstd[c].data(), bnd, raw_w.data() + c * 16384, 16384, 3);
        sub_zstd[c].resize(csz);
    }
    for (size_t c = 0; c < N_CHUNKS; ++c) {
        zstd_offs[c] = zstd_pool.size();
        const auto& zc = sub_zstd[c & 1023];
        zstd_pool.insert(zstd_pool.end(), zc.begin(), zc.end());
    }
    zstd_offs[N_CHUNKS] = zstd_pool.size();

    constexpr size_t N_TOKENS = 4000;
    constexpr size_t LOOKUPS_PER_TOK = 48;
    std::vector<uint32_t> queries(N_TOKENS * LOOKUPS_PER_TOK);
    for (auto& q : queries) {
        q = static_cast<uint32_t>(splitmix64(seed) & (N_ROWS - 1));
    }

    volatile uint64_t sink = 0;
    {
        uint8_t buf_w[256], buf_s[8];
        uint64_t acc = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t tok = 0; tok < N_TOKENS; ++tok) {
            for (size_t h = 0; h < LOOKUPS_PER_TOK; ++h) {
                uint32_t rid = queries[tok * LOOKUPS_PER_TOK + h];
                std::memcpy(buf_w, raw_w.data() + size_t(rid) * 256, 256);
                std::memcpy(buf_s, raw_s.data() + size_t(rid) * 8, 8);
                acc += buf_w[0] + buf_w[127] + buf_w[255] + buf_s[0];
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        sink ^= acc;
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_TOKENS;
        std::printf("Raw Uncompressed (1T):       %.2f us/tok (%.1f ns/row)\n", us, (us * 1000.0) / LOOKUPS_PER_TOK);
    }
    {
        uint8_t buf_w[256], buf_s[8];
        uint64_t acc = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t tok = 0; tok < N_TOKENS; ++tok) {
            for (size_t h = 0; h < LOOKUPS_PER_TOK; ++h) {
                uint32_t rid = queries[tok * LOOKUPS_PER_TOK + h];
                const auto& sl = pool_7b[rid];
                unpack_7b_row256(sl.pk224, sl.exc, sl.n_exc, sl.s24, scale_lut, buf_w, buf_s);
                acc += buf_w[0] + buf_w[127] + buf_w[255] + buf_s[0];
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        sink ^= acc;
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_TOKENS;
        std::printf("Per-Row 7b+3b Strip (1T):    %.2f us/tok (%.1f ns/row)\n", us, (us * 1000.0) / LOOKUPS_PER_TOK);
    }
    {
        uint8_t buf_w[256];
        uint64_t acc = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t tok = 0; tok < N_TOKENS; ++tok) {
            for (size_t h = 0; h < LOOKUPS_PER_TOK; ++h) {
                uint32_t rid = queries[tok * LOOKUPS_PER_TOK + h];
                rans4_decode_row256(rans_pool.data() + rans_offs[rid], rans_offs[rid + 1] - rans_offs[rid], rans_tab, buf_w);
                acc += buf_w[0] + buf_w[127] + buf_w[255];
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        sink ^= acc;
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_TOKENS;
        std::printf("Per-Row 4-Way rANS (1T):     %.2f us/tok (%.1f ns/row)\n", us, (us * 1000.0) / LOOKUPS_PER_TOK);
    }
    {
        constexpr size_t Z_TOKS = 400;
        std::vector<uint8_t> chunk_out(16384);
        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        uint64_t acc = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t tok = 0; tok < Z_TOKS; ++tok) {
            for (size_t h = 0; h < LOOKUPS_PER_TOK; ++h) {
                uint32_t rid = queries[tok * LOOKUPS_PER_TOK + h];
                uint32_t cid = rid / CHUNK_ROWS;
                ZSTD_decompressDCtx(dctx, chunk_out.data(), 16384, zstd_pool.data() + zstd_offs[cid],
                                    zstd_offs[cid + 1] - zstd_offs[cid]);
                acc += chunk_out[(rid % CHUNK_ROWS) * 256];
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        ZSTD_freeDCtx(dctx);
        sink ^= acc;
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / Z_TOKS;
        std::printf("16KB Chunked Zstd-3 (1T):    %.2f us/tok (64x read amplification)\n", us);
    }
    if (sink == 0xdeadbeefULL) std::printf("sink\n");
    return 0;
}
