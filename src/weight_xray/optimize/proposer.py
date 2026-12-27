"""Async Proposer Client (mlx-serve / OpenAI API) with Truncation-Rescue Prefill & Built-in Reference Kernels."""

from __future__ import annotations

import re
from typing import Any

from weight_xray.optimize.manifest import ProposerConfig

# High-speed reference ARM64 NEON (+ x86_64 SSSE3/AVX2 & scalar fallback) 2-bit OOB LUT + Per-Layer ColMode + Sparse (u16, u8) Escape Kernel
REFERENCE_NEON_LUT2_SOURCE = r'''
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__SSSE3__)
#include <emmintrin.h>
#include <tmmintrin.h>
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// Packet layout (per tensor):
// [0..3]   uint32_t magic = 0x57585232 ('WXR2')
// [4..7]   uint32_t num_subtiles
// [8..11]  uint8_t  lut[4]
// [12..15] uint32_t total_escapes
// [16 .. 16 + (num_subtiles+1)*4] uint32_t subtile_esc_offsets[num_subtiles + 1]
// [aligned 16] uint8_t packed_2bit[(num_elems + 3) / 4]
// [aligned 16] uint16_t esc_local_idx[total_escapes]
// [aligned 16] uint8_t  esc_residual_val[total_escapes]

static inline size_t align16(size_t x) { return (x + 15ULL) & ~15ULL; }

extern "C" size_t wxray_pack_expert(
    const uint8_t* raw_in,
    size_t num_elems,
    uint32_t /*rows*/,
    uint32_t cols,
    const uint8_t* shared_ctx,
    size_t shared_ctx_bytes,
    uint8_t* packed_out,
    size_t packed_cap) {
    if (num_elems == 0) return 0;
    const bool has_ctx = (shared_ctx != nullptr && shared_ctx_bytes >= cols && cols > 0);

    std::vector<uint8_t> res(num_elems);
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < num_elems; ++i) {
        uint8_t r = has_ctx ? static_cast<uint8_t>(raw_in[i] - shared_ctx[i % cols]) : raw_in[i];
        res[i] = r;
        hist[r]++;
    }

    std::pair<uint64_t, uint8_t> syms[256];
    for (uint32_t v = 0; v < 256; ++v) syms[v] = {hist[v], static_cast<uint8_t>(v)};
    std::sort(syms, syms + 256, [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    uint8_t lut[4] = {syms[0].second, syms[1].second, syms[2].second, syms[3].second};
    int8_t code_map[256];
    std::memset(code_map, -1, sizeof(code_map));
    for (int k = 0; k < 4; ++k) code_map[lut[k]] = static_cast<int8_t>(k);

    constexpr size_t kSub = 65536;
    uint32_t n_sub = static_cast<uint32_t>((num_elems + kSub - 1) / kSub);
    std::vector<uint32_t> sub_off(n_sub + 1, 0);
    std::vector<uint16_t> esc_idx;
    std::vector<uint8_t> esc_val;

    size_t packed_2b_len = (num_elems + 3) / 4;
    std::vector<uint8_t> p2b(align16(packed_2b_len), 0);

    uint32_t cur_esc = 0;
    for (uint32_t s = 0; s < n_sub; ++s) {
        sub_off[s] = cur_esc;
        size_t base = static_cast<size_t>(s) * kSub;
        size_t end = std::min(num_elems, base + kSub);
        for (size_t i = base; i < end; ++i) {
            uint8_t v = res[i];
            int8_t c = code_map[v];
            uint8_t bits = 0;
            if (c >= 0) {
                bits = static_cast<uint8_t>(c);
            } else {
                esc_idx.push_back(static_cast<uint16_t>(i - base));
                esc_val.push_back(v);
                cur_esc++;
            }
            p2b[i >> 2] |= static_cast<uint8_t>(bits << ((i & 3) * 2));
        }
    }
    sub_off[n_sub] = cur_esc;

    size_t off_hdr = 0;
    size_t off_p2b = align16(16 + static_cast<size_t>(n_sub + 1) * 4);
    size_t off_eidx = align16(off_p2b + packed_2b_len);
    size_t off_eval = align16(off_eidx + esc_idx.size() * sizeof(uint16_t));
    size_t total_sz = align16(off_eval + esc_val.size());
    if (total_sz > packed_cap) return 0;

    std::memset(packed_out, 0, total_sz);
    uint32_t magic = 0x57585232U;
    std::memcpy(packed_out + off_hdr + 0, &magic, 4);
    std::memcpy(packed_out + off_hdr + 4, &n_sub, 4);
    std::memcpy(packed_out + off_hdr + 8, lut, 4);
    std::memcpy(packed_out + off_hdr + 12, &cur_esc, 4);
    std::memcpy(packed_out + 16, sub_off.data(), static_cast<size_t>(n_sub + 1) * 4);
    std::memcpy(packed_out + off_p2b, p2b.data(), packed_2b_len);
    if (!esc_idx.empty()) {
        std::memcpy(packed_out + off_eidx, esc_idx.data(), esc_idx.size() * sizeof(uint16_t));
        std::memcpy(packed_out + off_eval, esc_val.data(), esc_val.size());
    }
    return total_sz;
}

extern "C" void wxray_unpack_expert_neon(
    const uint8_t* __restrict packed_in,
    size_t packed_bytes,
    const uint8_t* __restrict shared_ctx,
    uint8_t* __restrict raw_out,
    uint32_t rows,
    uint32_t cols) {
    size_t num_elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (num_elems == 0) return;
    if (packed_in == nullptr || raw_out == nullptr || packed_bytes < 20) return;

    uint32_t magic = 0, n_sub = 0, total_esc = 0;
    uint8_t lut_bytes[4];
    std::memcpy(&magic, packed_in + 0, 4);
    std::memcpy(&n_sub, packed_in + 4, 4);
    std::memcpy(lut_bytes, packed_in + 8, 4);
    std::memcpy(&total_esc, packed_in + 12, 4);
    if (magic != 0x57585232U) return;

    constexpr size_t kSub = 65536;
    size_t expected_sub = (num_elems + kSub - 1) / kSub;
    if (static_cast<size_t>(n_sub) != expected_sub) return;

    size_t packed_2b_len = (num_elems + 3) / 4;
    size_t hdr_end = 16 + static_cast<size_t>(n_sub + 1) * 4;
    if (hdr_end > packed_bytes) return;
    size_t off_p2b = align16(hdr_end);
    if (off_p2b + packed_2b_len > packed_bytes) return;
    size_t off_eidx = align16(off_p2b + packed_2b_len);
    size_t esc_idx_bytes = static_cast<size_t>(total_esc) * sizeof(uint16_t);
    if (total_esc > num_elems || off_eidx + esc_idx_bytes > packed_bytes) return;
    size_t off_eval = align16(off_eidx + esc_idx_bytes);
    if (off_eval + static_cast<size_t>(total_esc) > packed_bytes) return;

    const uint8_t* p2b = packed_in + off_p2b;
    const uint8_t* esc_idx_raw = packed_in + off_eidx;
    const uint8_t* esc_val = packed_in + off_eval;

    size_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    // 1. Branchless ARM64 NEON 2-bit LUT fast path (64 elements per iteration via vqtbl1q_u8 + vst4q_u8)
    uint8x16_t v_lut = {
        lut_bytes[0], lut_bytes[1], lut_bytes[2], lut_bytes[3],
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    uint8x16_t m2 = vdupq_n_u8(0x03);
    for (; i + 64 <= num_elems; i += 64) {
        uint8x16_t pk = vld1q_u8(p2b + (i >> 2));
        uint8x16x4_t lanes;
        lanes.val[0] = vqtbl1q_u8(v_lut, vandq_u8(pk, m2));
        lanes.val[1] = vqtbl1q_u8(v_lut, vandq_u8(vshrq_n_u8(pk, 2), m2));
        lanes.val[2] = vqtbl1q_u8(v_lut, vandq_u8(vshrq_n_u8(pk, 4), m2));
        lanes.val[3] = vqtbl1q_u8(v_lut, vshrq_n_u8(pk, 6));
        vst4q_u8(raw_out + i, lanes);
    }
#elif defined(__SSSE3__)
    // 1b. Branchless x86_64 SSSE3/AVX2 2-bit LUT fast path (64 elements per iteration via _mm_shuffle_epi8)
    const __m128i v_lut = _mm_setr_epi8(
        static_cast<char>(lut_bytes[0]), static_cast<char>(lut_bytes[1]),
        static_cast<char>(lut_bytes[2]), static_cast<char>(lut_bytes[3]),
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i m2 = _mm_set1_epi8(0x03);
    for (; i + 64 <= num_elems; i += 64) {
        __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2b + (i >> 2)));
        __m128i l0 = _mm_shuffle_epi8(v_lut, _mm_and_si128(pk, m2));
        __m128i l1 = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(pk, 2), m2));
        __m128i l2 = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(pk, 4), m2));
        __m128i l3 = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(pk, 6), m2));
        __m128i p01_lo = _mm_unpacklo_epi8(l0, l1);
        __m128i p01_hi = _mm_unpackhi_epi8(l0, l1);
        __m128i p23_lo = _mm_unpacklo_epi8(l2, l3);
        __m128i p23_hi = _mm_unpackhi_epi8(l2, l3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw_out + i + 0), _mm_unpacklo_epi16(p01_lo, p23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw_out + i + 16), _mm_unpackhi_epi16(p01_lo, p23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw_out + i + 32), _mm_unpacklo_epi16(p01_hi, p23_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(raw_out + i + 48), _mm_unpackhi_epi16(p01_hi, p23_hi));
    }
#endif
    for (; i < num_elems; ++i) {
        uint8_t c = (p2b[i >> 2] >> ((i & 3) * 2)) & 0x03;
        raw_out[i] = lut_bytes[c];
    }

    // 2. Sparse OOB escape scatter (<< 0.5% of elements)
    struct UnalignedU16View {
        const uint8_t* ptr;
        uint16_t operator[](uint32_t idx) const {
            uint16_t v = 0;
            std::memcpy(&v, ptr + static_cast<size_t>(idx) * sizeof(uint16_t), sizeof(uint16_t));
            return v;
        }
    } esc_idx{esc_idx_raw};
    for (uint32_t s = 0; s < n_sub; ++s) {
        size_t base = static_cast<size_t>(s) * kSub;
        uint32_t eb = 0, ee = 0;
        std::memcpy(&eb, packed_in + 16 + static_cast<size_t>(s) * 4, 4);
        std::memcpy(&ee, packed_in + 16 + static_cast<size_t>(s + 1) * 4, 4);
        if (eb > ee || ee > total_esc) return;
        for (uint32_t e = eb; e < ee; ++e) {
            if (base + esc_idx[e] < num_elems) {
                raw_out[base + esc_idx[e]] = esc_val[e];
            }
        }
    }

    // 3. Add per-layer shared 1D column mode baseline (SIMD vectorized along columns)
    if (shared_ctx != nullptr && cols > 0) {
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t* rp = raw_out + static_cast<size_t>(r) * cols;
            uint32_t c = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            for (; c + 16 <= cols; c += 16) {
                vst1q_u8(rp + c, vaddq_u8(vld1q_u8(rp + c), vld1q_u8(shared_ctx + c)));
            }
#elif defined(__SSSE3__)
            for (; c + 16 <= cols; c += 16) {
                __m128i vr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp + c));
                __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(shared_ctx + c));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rp + c), _mm_add_epi8(vr, vs));
            }
#endif
            for (; c < cols; ++c) {
                rp[c] = static_cast<uint8_t>(rp[c] + shared_ctx[c]);
            }
        }
    }
}
'''

REFERENCE_METAL_LUT2_SOURCE = r'''
#include <metal_stdlib>
using namespace metal;

struct MetalUnpackParams {
    uint num_elems;
    uint rows;
    uint cols;
    uint packed_bytes;
};

inline uint align16_u(uint x) { return (x + 15u) & ~15u; }

kernel void wxray_unpack_expert_metal(
    device const uchar* packed_in [[buffer(0)]],
    device const uchar* shared_ctx [[buffer(1)]],
    device uchar* raw_out [[buffer(2)]],
    constant MetalUnpackParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_elems || p.packed_bytes < 20u) return;

    uint n_sub = *reinterpret_cast<device const uint*>(packed_in + 4);
    uchar4 lut = *reinterpret_cast<device const uchar4*>(packed_in + 8);
    uint total_esc = *reinterpret_cast<device const uint*>(packed_in + 12);
    if (16u + (n_sub + 1u) * 4u > p.packed_bytes) return;
    device const uint* sub_off = reinterpret_cast<device const uint*>(packed_in + 16);

    uint packed_2b_len = (p.num_elems + 3u) >> 2;
    uint off_p2b = align16_u(16u + (n_sub + 1u) * 4u);
    uint off_eidx = align16_u(off_p2b + packed_2b_len);
    uint off_eval = align16_u(off_eidx + total_esc * 2u);
    if (off_p2b + packed_2b_len > p.packed_bytes || off_eval + total_esc > p.packed_bytes) return;

    uchar pk = packed_in[off_p2b + (tid >> 2)];
    uint code = (pk >> ((tid & 3u) * 2u)) & 3u;
    uchar val = lut[code];

    // Binary search sparse OOB escape table inside this 65536-element subtile
    uint sub_id = tid >> 16;
    if (sub_id < n_sub) {
        ushort local_idx = static_cast<ushort>(tid & 0xFFFFu);
        uint lo = sub_off[sub_id];
        uint hi = min(sub_off[sub_id + 1u], total_esc);
        device const ushort* esc_idx = reinterpret_cast<device const ushort*>(packed_in + off_eidx);
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            ushort m_idx = esc_idx[mid];
            if (m_idx == local_idx) {
                val = packed_in[off_eval + mid];
                break;
            } else if (m_idx < local_idx) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
    }

    uchar base_col = (shared_ctx != nullptr && p.cols > 0u) ? shared_ctx[tid % p.cols] : static_cast<uchar>(0);
    raw_out[tid] = static_cast<uchar>(val + base_col);
}
'''


def extract_code_block(text: str, lang_hint: str = "cpp") -> str:
    """Extracts fenced C/C++ or Metal source block from LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:cpp|c\+\+|c|metal|objc)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        hint = lang_hint.strip().lower()
        ordered = sorted(blocks, key=len, reverse=True)
        if hint == "metal":
            for b in ordered:
                if "kernel void" in b:
                    return b.strip()
        else:
            for b in ordered:
                if "wxray_pack_expert" in b or "wxray_unpack_expert_neon" in b:
                    return b.strip()
        for b in ordered:
            if "wxray_pack_expert" in b or "kernel void" in b:
                return b.strip()
        return blocks[0].strip()
    return cleaned.strip()


async def query_proposer_async(
    cfg: ProposerConfig,
    messages: list[dict[str, str]],
    lang_hint: str = "cpp",
) -> tuple[str, dict[str, Any]]:
    """Queries mlx-serve or OpenAI-compatible chat completions endpoint with truncation-rescue prefill."""
    try:
        import httpx
    except ImportError as exc:
        raise ValueError(
            "LLM kernel synthesis requires 'httpx'. Install optional extras with: pip install 'wxray[proposals]'"
        ) from exc

    fence_lang = "metal" if lang_hint.strip().lower() == "metal" else "cpp"
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
    }
    if cfg.reasoning_effort:
        payload["reasoning_effort"] = cfg.reasoning_effort

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason", "")
        rescued = False

        # Truncation-rescue prefill: if model exhausted max_tokens inside <think> before emitting closing ```
        if cfg.truncation_rescue_prefill and finish_reason == "length" and content.count("```") < 2:
            rescued = True
            rescue_prefill = f"</think>\n```{fence_lang}\n"
            if "```" in content:
                # Partial code already started; continue directly from cutoff
                partial_code = content.split("```", 1)[1]
                if "\n" in partial_code:
                    partial_code = partial_code.split("\n", 1)[1]
                rescue_prefill = f"</think>\n```{fence_lang}\n" + partial_code

            rescue_msgs = list(messages) + [
                {"role": "assistant", "content": rescue_prefill},
            ]
            rescue_payload = dict(payload)
            rescue_payload["messages"] = rescue_msgs
            rescue_payload["continue_final_message"] = True
            r2 = await client.post(url, headers=headers, json=rescue_payload)
            if r2.status_code == 200:
                c2 = r2.json()["choices"][0]["message"].get("content") or ""
                content = rescue_prefill + c2

        meta = {
            "finish_reason": finish_reason,
            "truncation_rescued": rescued,
            "usage": data.get("usage", {}),
        }
        return content, meta
