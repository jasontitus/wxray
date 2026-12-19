#include "probes/probes.hpp"
#include "core/thread_pool.hpp"
#include "sim/sim_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace wxray {

namespace {

constexpr size_t kApplePage = 16384;
constexpr size_t kCacheLine = 128;

inline uint64_t align_slack_u64(uint64_t len, uint64_t boundary) {
    uint64_t rem = len % boundary;
    return rem == 0 ? 0 : (boundary - rem);
}

template <typename T>
T exact_quantile(std::vector<T> vals, double q) {
    if (vals.empty()) return T{};
    double pos = q * static_cast<double>(vals.size() - 1);
    size_t idx = static_cast<size_t>(std::llround(pos));
    idx = std::min(idx, vals.size() - 1);
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

double shannon_entropy_from_counts(const uint64_t* counts, size_t n_bins, uint64_t total) {
    if (total == 0) return 0.0;
    double inv = 1.0 / static_cast<double>(total);
    double h = 0.0;
    for (size_t i = 0; i < n_bins; ++i) {
        uint64_t c = counts[i];
        if (c > 0) {
            double p = static_cast<double>(c) * inv;
            h -= p * std::log2(p);
        }
    }
    return h;
}

// Fast 4-way unrolled 256-bin byte histogram to prevent store-to-load forwarding stalls.
void histogram_u8_fast(const uint8_t* data, size_t len, uint64_t out_hist[256]) {
    uint64_t h0[256] = {0};
    uint64_t h1[256] = {0};
    uint64_t h2[256] = {0};
    uint64_t h3[256] = {0};

    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        h0[data[i]]++;
        h1[data[i + 1]]++;
        h2[data[i + 2]]++;
        h3[data[i + 3]]++;
    }
    for (; i < len; ++i) {
        h0[data[i]]++;
    }
    for (size_t b = 0; b < 256; ++b) {
        out_hist[b] = h0[b] + h1[b] + h2[b] + h3[b];
    }
}

void histogram_nibbles_fast(const uint8_t* data, size_t byte_len, uint64_t out_hist[16]) {
    uint64_t byte_hist[256];
    histogram_u8_fast(data, byte_len, byte_hist);
    std::memset(out_hist, 0, 16 * sizeof(uint64_t));
    for (size_t b = 0; b < 256; ++b) {
        uint64_t c = byte_hist[b];
        if (c > 0) {
            out_hist[b & 0x0F] += c;
            out_hist[(b >> 4) & 0x0F] += c;
        }
    }
}

void histogram_u16_fast(const uint8_t* data, size_t byte_len, std::vector<uint64_t>& out_hist) {
    out_hist.assign(65536, 0);
    size_t n = byte_len / 2;
    const auto* ptr = reinterpret_cast<const uint16_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        out_hist[ptr[i]]++;
    }
}

// Measures 32-lane SIMD bitmask LUT escape statistics using ARM64 NEON for 8-bit streams.
void simd32_escape_stats_u8(
    const uint8_t* data,
    size_t len,
    const uint8_t* top_syms,
    size_t k,
    uint64_t& out_warps_total,
    uint64_t& out_warps_with_escape) {
    out_warps_total = 0;
    out_warps_with_escape = 0;
    if (len < 32 || k == 0) return;

    // Build 256-byte membership indicator table (0 = in top-K, 1 = escape)
    uint8_t is_esc[256];
    std::memset(is_esc, 1, sizeof(is_esc));
    for (size_t i = 0; i < k; ++i) {
        is_esc[top_syms[i]] = 0;
    }

    size_t n_warps = len / 32;
    out_warps_total = n_warps;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (k == 4) {
        uint8x16_t s0 = vdupq_n_u8(top_syms[0]);
        uint8x16_t s1 = vdupq_n_u8(top_syms[1]);
        uint8x16_t s2 = vdupq_n_u8(top_syms[2]);
        uint8x16_t s3 = vdupq_n_u8(top_syms[3]);
        for (size_t w = 0; w < n_warps; ++w) {
            const uint8_t* p = data + w * 32;
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t hit0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, s0), vceqq_u8(v0, s1)),
                                       vorrq_u8(vceqq_u8(v0, s2), vceqq_u8(v0, s3)));
            uint8x16_t hit1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, s0), vceqq_u8(v1, s1)),
                                       vorrq_u8(vceqq_u8(v1, s2), vceqq_u8(v1, s3)));
            uint8x16_t both = vandq_u8(hit0, hit1);
            if (vminvq_u8(both) == 0) {
                out_warps_with_escape++;
            }
        }
        return;
    }
#endif

    for (size_t w = 0; w < n_warps; ++w) {
        const uint8_t* p = data + w * 32;
        uint8_t any = 0;
        for (size_t j = 0; j < 32; ++j) {
            any |= is_esc[p[j]];
        }
        if (any) out_warps_with_escape++;
    }
}

struct PerTensorAccum {
    std::string name;
    uint64_t num_elems = 0;
    uint64_t byte_len = 0;
    bool unaligned_16k = false;
    uint32_t active_codes = 0;
    double h0_bpw = 0.0;
    std::array<uint64_t, 7> oob_escapes{};     // K = 2, 4, 8, 16, 32, 64, 128
    std::array<uint64_t, 7> inband_escapes{};  // K = 1, 3, 7, 15, 31, 63, 127
    uint64_t tile_elems = 0;
    uint64_t fp32_neg_zero = 0, fp32_nan = 0, fp32_subnormal = 0;
    uint64_t tile128_oob2_esc = 0;
    uint64_t tile1024_oob2_esc = 0;
    uint64_t simd32_warps_k4 = 0;
    uint64_t simd32_esc_warps_k4 = 0;
    std::vector<uint64_t> hist;
    std::array<uint64_t, 16> zero_runs{};
    std::array<uint64_t, 16> one_runs{};
    std::array<uint64_t, 16> zero_ones_sum{};
    std::array<uint64_t, 16> one_ones_sum{};
    std::array<uint64_t, 256> byte_hi_hist{};
    std::array<uint64_t, 256> byte_lo_hist{};
    std::array<uint64_t, 256> low0{}, low1{};
    std::array<uint64_t, 2> exp_escapes{};
};

void compute_bitplane_runs_sample(
    const uint8_t* data,
    size_t byte_len,
    uint32_t bit_width,
    PerTensorAccum& acc) {
    // The caller supplies a bounded sample of contiguous runs.
    size_t max_elems = 65536;
    if (bit_width == 8) {
        size_t n = std::min(byte_len, max_elems);
        if (n == 0) return;
        for (uint32_t b = 0; b < 8; ++b) {
            uint8_t prev = (data[0] >> b) & 1;
            uint64_t cur_len = 1;
            for (size_t i = 1; i < n; ++i) {
                uint8_t bit = (data[i] >> b) & 1;
                if (bit == prev) {
                    cur_len++;
                } else {
                    if (prev == 0) {
                        acc.zero_runs[b]++;
                        acc.zero_ones_sum[b] += cur_len;
                    } else {
                        acc.one_runs[b]++;
                        acc.one_ones_sum[b] += cur_len;
                    }
                    prev = bit;
                    cur_len = 1;
                }
            }
            if (prev == 0) {
                acc.zero_runs[b]++;
                acc.zero_ones_sum[b] += cur_len;
            } else {
                acc.one_runs[b]++;
                acc.one_ones_sum[b] += cur_len;
            }
        }
    } else if (bit_width == 2) {
        size_t n_bytes = std::min(byte_len, max_elems / 4);
        if (n_bytes == 0) return;
        for (uint32_t b = 0; b < 2; ++b) {
            uint8_t prev = 0;
            uint64_t cur_len = 0;
            for (size_t i = 0; i < n_bytes; ++i) {
                uint8_t v = data[i];
                uint8_t lanes[4] = {
                    static_cast<uint8_t>((v >> b) & 1U),
                    static_cast<uint8_t>((v >> (b + 2)) & 1U),
                    static_cast<uint8_t>((v >> (b + 4)) & 1U),
                    static_cast<uint8_t>((v >> (b + 6)) & 1U),
                };
                for (uint8_t bit : lanes) {
                    if (cur_len == 0) {
                        prev = bit;
                        cur_len = 1;
                    } else if (bit == prev) {
                        cur_len++;
                    } else {
                        if (prev == 0) {
                            acc.zero_runs[b]++;
                            acc.zero_ones_sum[b] += cur_len;
                        } else {
                            acc.one_runs[b]++;
                            acc.one_ones_sum[b] += cur_len;
                        }
                        prev = bit;
                        cur_len = 1;
                    }
                }
            }
            if (cur_len > 0) {
                if (prev == 0) {
                    acc.zero_runs[b]++;
                    acc.zero_ones_sum[b] += cur_len;
                } else {
                    acc.one_runs[b]++;
                    acc.one_ones_sum[b] += cur_len;
                }
            }
        }
    } else if (bit_width == 4) {
        size_t n_bytes = std::min(byte_len, max_elems / 2);
        if (n_bytes == 0) return;
        for (uint32_t b = 0; b < 4; ++b) {
            uint8_t prev = (data[0] >> b) & 1;
            uint64_t cur_len = 0;
            for (size_t i = 0; i < n_bytes; ++i) {
                uint8_t lo = (data[i] >> b) & 1;
                uint8_t hi = (data[i] >> (b + 4)) & 1;
                for (uint8_t bit : {lo, hi}) {
                    if (cur_len == 0) {
                        prev = bit;
                        cur_len = 1;
                    } else if (bit == prev) {
                        cur_len++;
                    } else {
                        if (prev == 0) {
                            acc.zero_runs[b]++;
                            acc.zero_ones_sum[b] += cur_len;
                        } else {
                            acc.one_runs[b]++;
                            acc.one_ones_sum[b] += cur_len;
                        }
                        prev = bit;
                        cur_len = 1;
                    }
                }
            }
            if (cur_len > 0) {
                if (prev == 0) {
                    acc.zero_runs[b]++;
                    acc.zero_ones_sum[b] += cur_len;
                } else {
                    acc.one_runs[b]++;
                    acc.one_ones_sum[b] += cur_len;
                }
            }
        }
    } else if (bit_width == 16) {
        size_t n = std::min(byte_len / 2, max_elems);
        if (n == 0) return;
        const auto* ptr = reinterpret_cast<const uint16_t*>(data);
        for (uint32_t b = 0; b < 16; ++b) {
            uint16_t prev = (ptr[0] >> b) & 1;
            uint64_t cur_len = 1;
            for (size_t i = 1; i < n; ++i) {
                uint16_t bit = (ptr[i] >> b) & 1;
                if (bit == prev) {
                    cur_len++;
                } else {
                    if (prev == 0) {
                        acc.zero_runs[b]++;
                        acc.zero_ones_sum[b] += cur_len;
                    } else {
                        acc.one_runs[b]++;
                        acc.one_ones_sum[b] += cur_len;
                    }
                    prev = bit;
                    cur_len = 1;
                }
            }
            if (prev == 0) {
                acc.zero_runs[b]++;
                acc.zero_ones_sum[b] += cur_len;
            } else {
                acc.one_runs[b]++;
                acc.one_ones_sum[b] += cur_len;
            }
        }
    }
}

uint64_t tiled_oob2_escapes_u8(const uint8_t* data, size_t len, size_t tile_size) {
    uint64_t total_esc = 0;
    uint32_t counts[256];
    for (size_t off = 0; off < len; off += tile_size) {
        size_t chunk = std::min(tile_size, len - off);
        std::memset(counts, 0, sizeof(counts));
        for (size_t i = 0; i < chunk; ++i) counts[data[off + i]]++;
        // Find top-4 sums without full sort
        uint32_t top4[4] = {0, 0, 0, 0};
        for (size_t b = 0; b < 256; ++b) {
            uint32_t c = counts[b];
            if (c > top4[3]) {
                top4[3] = c;
                for (int k = 3; k > 0 && top4[k] > top4[k - 1]; --k) {
                    std::swap(top4[k], top4[k - 1]);
                }
            }
        }
        uint64_t covered = static_cast<uint64_t>(top4[0]) + top4[1] + top4[2] + top4[3];
        total_esc += (chunk - covered);
    }
    return total_esc;
}

}  // namespace

P1P2P3CombinedResult run_probes_p1_p2_p3(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads,
    bool evict_pages) {
    P1P2P3CombinedResult out{};
    if (tensors.empty()) return out;

    LogicalDType dt = tensors[0].dtype;
    uint32_t W = logical_bit_width(dt);
    // Cap exact histogram symbol space at 16 bits (for 32-bit floats, analyze high 16 BF16 bits)
    uint32_t eff_W = std::min<uint32_t>(W, 16);
    size_t n_bins = 1ULL << eff_W;

    std::vector<PerTensorAccum> accs(tensors.size());
    constexpr std::array<uint32_t, 7> kOobK = {2, 4, 8, 16, 32, 64, 128};
    constexpr std::array<uint32_t, 7> kInbandK = {1, 3, 7, 15, 31, 63, 127};

    parallel_for(tensors.size(), num_threads, [&](size_t idx, size_t) {
        const auto& td = tensors[idx];
        auto& acc = accs[idx];
        acc.name = td.name;
        acc.byte_len = td.byte_length;
        acc.unaligned_16k = (td.byte_offset % kApplePage) != 0;
        acc.hist.assign(n_bins, 0);

        TensorSample view(td, td.sample_cap);
        const uint8_t* ptr = view.data();
        size_t blen = view.size();

        if (W == 2) {
            acc.num_elems = blen * 4;
            uint64_t h4[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < blen; ++i) {
                uint8_t b = ptr[i];
                h4[b & 3U]++;
                h4[(b >> 2) & 3U]++;
                h4[(b >> 4) & 3U]++;
                h4[(b >> 6) & 3U]++;
            }
            for (size_t k = 0; k < 4; ++k) acc.hist[k] = h4[k];
        } else if (W == 4) {
            acc.num_elems = blen * 2;
            uint64_t h16[16];
            histogram_nibbles_fast(ptr, blen, h16);
            for (size_t b = 0; b < 16; ++b) acc.hist[b] = h16[b];
        } else if (W == 8) {
            acc.num_elems = blen;
            uint64_t h256[256];
            histogram_u8_fast(ptr, blen, h256);
            for (size_t b = 0; b < 256; ++b) acc.hist[b] = h256[b];
            TensorSample tiles(td, 262144, 1024);
            acc.tile_elems = tiles.size();
            acc.tile128_oob2_esc = tiled_oob2_escapes_u8(tiles.data(), tiles.size(), 128);
            acc.tile1024_oob2_esc = tiled_oob2_escapes_u8(tiles.data(), tiles.size(), 1024);
        } else if (W == 16) {
            acc.num_elems = blen / 2;
            histogram_u16_fast(ptr, blen, acc.hist);
            for (size_t v = 0; v < 65536; ++v) {
                uint64_t c = acc.hist[v];
                if (c > 0) {
                    acc.byte_lo_hist[v & 0xFF] += c;
                    acc.byte_hi_hist[(v >> 8) & 0xFF] += c;
                }
            }
        } else {
            // 32-bit: analyze upper 16 bits (sign + 8-bit exp + 7-bit mantissa = BF16 prefix)
            acc.num_elems = blen / 4;
            const auto* u32p = reinterpret_cast<const uint32_t*>(ptr);
            for (size_t i = 0; i < acc.num_elems; ++i) {
                uint32_t word = u32p[i];
                uint16_t hi = static_cast<uint16_t>(word >> 16);
                if (dt == LogicalDType::FP32) {
                    uint32_t mag = word & 0x7FFFFFFF;
                    acc.fp32_neg_zero += word == 0x80000000;
                    acc.fp32_nan += mag > 0x7F800000;
                    acc.fp32_subnormal += mag && mag < 0x00800000;
                }
                acc.low0[ptr[4 * i]]++;
                acc.low1[ptr[4 * i + 1]]++;
                acc.hist[hi]++;
                acc.byte_lo_hist[hi & 0xFF]++;
                acc.byte_hi_hist[(hi >> 8) & 0xFF]++;
            }
        }

        if (dt == LogicalDType::BF16 || dt == LogicalDType::FP32) {
            std::array<uint64_t, 256> counts{};
            for (size_t v = 0; v < acc.hist.size(); ++v) counts[(v >> 7) & 255] += acc.hist[v];
            std::partial_sort(counts.begin(), counts.begin() + 16, counts.end(), std::greater<>());
            for (unsigned bits : {3, 4}) {
                acc.exp_escapes[bits - 3] = acc.num_elems -
                    std::accumulate(counts.begin(), counts.begin() + (1 << bits), uint64_t{0});
            }
        }
        TensorSample runs(td, 65536 * W / 8);
        if (W == 32) {
            std::vector<uint16_t> high(runs.size() / 4);
            for (size_t i = 0; i < high.size(); ++i) std::memcpy(&high[i], runs.data() + 4 * i + 2, 2);
            compute_bitplane_runs_sample(reinterpret_cast<const uint8_t*>(high.data()), high.size() * 2, 16, acc);
        } else {
            compute_bitplane_runs_sample(runs.data(), runs.size(), eff_W, acc);
        }

        // Sort symbol counts descending
        std::vector<std::pair<uint64_t, uint32_t>> sorted_syms;
        sorted_syms.reserve(256);
        for (size_t v = 0; v < n_bins; ++v) {
            if (acc.hist[v] > 0) {
                sorted_syms.emplace_back(acc.hist[v], static_cast<uint32_t>(v));
            }
        }
        acc.active_codes = static_cast<uint32_t>(sorted_syms.size());
        std::sort(sorted_syms.begin(), sorted_syms.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        acc.h0_bpw = shannon_entropy_from_counts(acc.hist.data(), n_bins, acc.num_elems);

        std::vector<uint64_t> prefix_cov(sorted_syms.size() + 1, 0);
        for (size_t i = 0; i < sorted_syms.size(); ++i) {
            prefix_cov[i + 1] = prefix_cov[i] + sorted_syms[i].first;
        }

        for (size_t ki = 0; ki < 7; ++ki) {
            size_t ko = std::min<size_t>(kOobK[ki], sorted_syms.size());
            acc.oob_escapes[ki] = acc.num_elems - prefix_cov[ko];
            size_t kin = std::min<size_t>(kInbandK[ki], sorted_syms.size());
            acc.inband_escapes[ki] = acc.num_elems - prefix_cov[kin];
        }

        if (W == 8 && !sorted_syms.empty()) {
            uint8_t top4[4] = {0, 0, 0, 0};
            for (size_t j = 0; j < 4; ++j) {
                top4[j] = static_cast<uint8_t>(sorted_syms[std::min(j, sorted_syms.size() - 1)].second);
            }
            simd32_escape_stats_u8(ptr, blen, top4, std::min<size_t>(4, sorted_syms.size()),
                                   acc.simd32_warps_k4, acc.simd32_esc_warps_k4);
        }

        if (evict_pages) {
            view.evict_pages();
        }
    });

    // Reduce across all tensors
    std::vector<uint64_t> global_hist(n_bins, 0);
    uint64_t total_elems = 0;
    double weighted_tensor_h0 = 0.0;
    std::array<uint64_t, 16> z_runs{}, o_runs{}, z_sum{}, o_sum{};
    std::array<uint64_t, 256> glob_hi{}, glob_lo{}, low0{}, low1{};

    std::vector<uint32_t> active_vec;
    active_vec.reserve(accs.size());
    uint32_t max_active = 0;
    std::string max_active_name;

    uint64_t total_128_slack = 0;
    uint64_t total_16k_slack = 0;
    uint64_t unaligned_count = 0;

    uint64_t tile_sample_elems = 0;
    uint64_t tile128_esc_sum = 0;
    uint64_t tile1024_esc_sum = 0;
    uint64_t total_simd32_warps = 0;
    uint64_t total_simd32_esc_warps = 0;

    for (const auto& acc : accs) {
        total_elems += acc.num_elems;
        out.p1.evaluated_bytes += acc.num_elems * W / 8;
        weighted_tensor_h0 += acc.h0_bpw * static_cast<double>(acc.num_elems);
        for (size_t v = 0; v < n_bins; ++v) global_hist[v] += acc.hist[v];
        for (size_t b = 0; b < eff_W; ++b) {
            z_runs[b] += acc.zero_runs[b];
            o_runs[b] += acc.one_runs[b];
            z_sum[b] += acc.zero_ones_sum[b];
            o_sum[b] += acc.one_ones_sum[b];
        }
        if (eff_W == 16) {
            for (size_t b = 0; b < 256; ++b) {
                low0[b] += acc.low0[b];
                low1[b] += acc.low1[b];
                glob_hi[b] += acc.byte_hi_hist[b];
                glob_lo[b] += acc.byte_lo_hist[b];
            }
        }
        active_vec.push_back(acc.active_codes);
        if (acc.active_codes > max_active) {
            max_active = acc.active_codes;
            max_active_name = acc.name;
        }
        total_128_slack += align_slack_u64(acc.byte_len, kCacheLine);
        total_16k_slack += align_slack_u64(acc.byte_len, kApplePage);
        if (acc.unaligned_16k) unaligned_count++;

        if (W == 8) {
            tile_sample_elems += acc.tile_elems;
            tile128_esc_sum += acc.tile128_oob2_esc;
            tile1024_esc_sum += acc.tile1024_oob2_esc;
            total_simd32_warps += acc.simd32_warps_k4;
            total_simd32_esc_warps += acc.simd32_esc_warps_k4;
        }
    }

    // --- Populate P1 ---
    out.p1.physical_bit_width = W;
    out.p1.bit_width = eff_W;
    out.p1.plane_one_prob.resize(eff_W, 0.0);
    out.p1.plane_entropy.resize(eff_W, 0.0);
    out.p1.zero_run_mean.resize(eff_W, 0.0);
    out.p1.one_run_mean.resize(eff_W, 0.0);
    out.p1.mutual_info.assign(eff_W, std::vector<double>(eff_W, 0.0));

    if (total_elems > 0) {
        double inv_n = 1.0 / static_cast<double>(total_elems);
        for (uint32_t b = 0; b < eff_W; ++b) {
            uint64_t ones = 0;
            for (size_t v = 0; v < n_bins; ++v) {
                if ((v >> b) & 1ULL) ones += global_hist[v];
            }
            double p1 = static_cast<double>(ones) * inv_n;
            out.p1.plane_one_prob[b] = p1;
            double h = 0.0;
            if (p1 > 0.0 && p1 < 1.0) {
                h = -p1 * std::log2(p1) - (1.0 - p1) * std::log2(1.0 - p1);
            }
            out.p1.plane_entropy[b] = h;
            out.p1.zero_run_mean[b] = z_runs[b] ? static_cast<double>(z_sum[b]) / z_runs[b] : 0.0;
            out.p1.one_run_mean[b] = o_runs[b] ? static_cast<double>(o_sum[b]) / o_runs[b] : 0.0;
        }

        // Pairwise mutual information I(b_i; b_j) directly from global_hist
        for (uint32_t i = 0; i < eff_W; ++i) {
            out.p1.mutual_info[i][i] = out.p1.plane_entropy[i];
            for (uint32_t j = i + 1; j < eff_W; ++j) {
                uint64_t c00 = 0, c01 = 0, c10 = 0, c11 = 0;
                for (size_t v = 0; v < n_bins; ++v) {
                    uint64_t cnt = global_hist[v];
                    if (!cnt) continue;
                    uint32_t bi = (v >> i) & 1U;
                    uint32_t bj = (v >> j) & 1U;
                    if (bi == 0 && bj == 0) c00 += cnt;
                    else if (bi == 0 && bj == 1) c01 += cnt;
                    else if (bi == 1 && bj == 0) c10 += cnt;
                    else c11 += cnt;
                }
                uint64_t joint[4] = {c00, c01, c10, c11};
                double h_joint = shannon_entropy_from_counts(joint, 4, total_elems);
                double mi = std::max(0.0, out.p1.plane_entropy[i] + out.p1.plane_entropy[j] - h_joint);
                out.p1.mutual_info[i][j] = mi;
                out.p1.mutual_info[j][i] = mi;
                if (mi > out.p1.top_mi_bits) {
                    out.p1.top_mi_bits = mi;
                    out.p1.top_mi_bit_a = j;  // MSB first
                    out.p1.top_mi_bit_b = i;
                }
            }
        }

        // Constant MSB prefix bits (longest k from MSB where top prefix covers >= 98%)
        for (uint32_t prefix_bits = eff_W; prefix_bits >= 1; --prefix_bits) {
            uint32_t shift = eff_W - prefix_bits;
            size_t p_bins = 1ULL << prefix_bits;
            std::vector<uint64_t> p_hist(p_bins, 0);
            for (size_t v = 0; v < n_bins; ++v) {
                p_hist[v >> shift] += global_hist[v];
            }
            uint64_t best = *std::max_element(p_hist.begin(), p_hist.end());
            double cov = static_cast<double>(best) * inv_n;
            if (cov >= 0.98) {
                out.p1.constant_msb_prefix_bits = prefix_bits;
                out.p1.constant_msb_coverage = cov;
                break;
            }
        }

        // Field stream entropies (sign / exponent / mantissa)
        auto compute_field_entropies = [&](uint32_t sign_bit, uint32_t exp_shift, uint32_t exp_bits, uint32_t mant_bits) {
            if (sign_bit < eff_W) {
                out.p1.sign_entropy_bits = out.p1.plane_entropy[sign_bit];
            }
            if (exp_bits > 0) {
                std::vector<uint64_t> e_hist(1ULL << exp_bits, 0);
                uint32_t emask = (1U << exp_bits) - 1U;
                for (size_t v = 0; v < n_bins; ++v) e_hist[(v >> exp_shift) & emask] += global_hist[v];
                out.p1.exponent_entropy_bits = shannon_entropy_from_counts(e_hist.data(), e_hist.size(), total_elems);
            }
            if (mant_bits > 0) {
                std::vector<uint64_t> m_hist(1ULL << mant_bits, 0);
                uint32_t mmask = (1U << mant_bits) - 1U;
                for (size_t v = 0; v < n_bins; ++v) m_hist[v & mmask] += global_hist[v];
                out.p1.mantissa_entropy_bits = shannon_entropy_from_counts(m_hist.data(), m_hist.size(), total_elems);
            }
        };

        switch (dt) {
            case LogicalDType::E8M0:
                compute_field_entropies(99, 0, 8, 0);
                break;
            case LogicalDType::FP4_E2M1_PACKED_U8:
                compute_field_entropies(3, 1, 2, 1);
                break;
            case LogicalDType::FP8_E4M3:
                compute_field_entropies(7, 3, 4, 3);
                break;
            case LogicalDType::FP8_E5M2:
                compute_field_entropies(7, 2, 5, 2);
                break;
            case LogicalDType::BF16:
            case LogicalDType::FP32:
                compute_field_entropies(15, 7, 8, 7);
                break;
            case LogicalDType::FP16:
                compute_field_entropies(15, 10, 5, 10);
                break;
            default:
                compute_field_entropies(eff_W - 1, 0, 0, eff_W - 1);
                break;
        }

        if (eff_W == 16) {
            out.p1.byte_plane_h0_bits = {
                shannon_entropy_from_counts(glob_lo.data(), 256, total_elems),
                shannon_entropy_from_counts(glob_hi.data(), 256, total_elems),
            };
        }
    }

    if (W == 32 && total_elems) {
        double h0 = shannon_entropy_from_counts(low0.data(), 256, total_elems);
        double h1 = shannon_entropy_from_counts(low1.data(), 256, total_elems);
        out.p1.byte_plane_h0_bits.insert(out.p1.byte_plane_h0_bits.begin(), {h0, h1});
        if (dt == LogicalDType::FP32) out.p1.mantissa_entropy_bits += h0 + h1;
    }

    // --- Populate P2 ---
    if (total_elems && (dt == LogicalDType::FP32 || dt == LogicalDType::FP16)) {
        auto append_constant = [&](const auto& hist) {
            auto it = std::find(hist.begin(), hist.end(), total_elems);
            if (it == hist.end()) return false;
            out.p2.constant_low_bytes.push_back(static_cast<uint32_t>(it - hist.begin()));
            return true;
        };
        if (dt == LogicalDType::FP16) append_constant(glob_lo);
        else if (append_constant(low0)) append_constant(low1);
    }
    if (total_elems && (dt == LogicalDType::BF16 || dt == LogicalDType::FP32)) {
        size_t width = W / 8 - out.p2.constant_low_bytes.size();
        for (unsigned bits : {3, 4}) {
            uint64_t bytes = 0;
            for (const auto& acc : accs) {
                if (acc.num_elems) bytes += exponent_lut_bytes(acc.num_elems, width, bits, acc.exp_escapes[bits - 3]);
            }
            out.p1.exponent_lut_bpw.push_back(8.0 * bytes / total_elems);
        }
    }
    out.p2.symbol_space = static_cast<uint32_t>(n_bins);
    bool seen_any = false;
    uint32_t gmin = 0, gmax = 0, g_active = 0;
    uint32_t gcd_val = 0;
    for (size_t v = 0; v < n_bins; ++v) {
        if (global_hist[v] > 0) {
            uint32_t uv = static_cast<uint32_t>(v);
            if (!seen_any) {
                gmin = uv;
                seen_any = true;
            } else {
                gcd_val = std::gcd(gcd_val, uv - gmin);
            }
            gmax = uv;
            g_active++;
        } else if (out.p2.dead_code_examples.size() < 8) {
            char hexbuf[16];
            if (eff_W <= 4) std::snprintf(hexbuf, sizeof(hexbuf), "0x%X", static_cast<unsigned>(v));
            else if (eff_W <= 8) std::snprintf(hexbuf, sizeof(hexbuf), "0x%02X", static_cast<unsigned>(v));
            else std::snprintf(hexbuf, sizeof(hexbuf), "0x%04X", static_cast<unsigned>(v));
            out.p2.dead_code_examples.emplace_back(hexbuf);
        }
    }
    out.p2.global_min = gmin;
    out.p2.global_max = gmax;
    out.p2.active_codepoints_global = g_active;
    out.p2.dead_codepoints_global = static_cast<uint32_t>(n_bins) - g_active;
    out.p2.base_offset = gmin;
    out.p2.gcd_step = gcd_val == 0 ? 1 : gcd_val;

    // FP trap audit
    if (dt == LogicalDType::E8M0) {
        out.p2.nan_count = global_hist[0xFF];
        int32_t emin = 999, emax = -999;
        uint32_t eact = 0;
        for (uint32_t v = 0; v < 255; ++v) {
            if (global_hist[v] > 0) {
                emin = std::min<int32_t>(emin, static_cast<int32_t>(v));
                emax = std::max<int32_t>(emax, static_cast<int32_t>(v));
                eact++;
            }
        }
        out.p2.min_exponent = emin == 999 ? 0 : emin;
        out.p2.max_exponent = emax == -999 ? 0 : emax;
        out.p2.active_exponent_count = eact;
    } else if (dt == LogicalDType::FP4_E2M1_PACKED_U8) {
        out.p2.neg_zero_count = global_hist[0x8];
        out.p2.subnormal_count = global_hist[0x1] + global_hist[0x9];
    } else if (dt == LogicalDType::FP8_E4M3) {
        out.p2.neg_zero_count = global_hist[0x80];
        out.p2.nan_count = global_hist[0x7F] + global_hist[0xFF];
        for (uint32_t m = 1; m < 8; ++m) {
            out.p2.subnormal_count += global_hist[m] + global_hist[0x80 | m];
        }
    } else if (dt == LogicalDType::FP32) {
        for (const auto& acc : accs) {
            out.p2.neg_zero_count += acc.fp32_neg_zero;
            out.p2.nan_count += acc.fp32_nan;
            out.p2.subnormal_count += acc.fp32_subnormal;
        }
    } else if (dt == LogicalDType::BF16) {
        out.p2.neg_zero_count = global_hist[0x8000];
        for (size_t v = 0; v < 65536; ++v) {
            if (!global_hist[v]) continue;
            uint32_t exp = (v >> 7) & 0xFF;
            uint32_t mant = v & 0x7F;
            if (exp == 0xFF && mant != 0) out.p2.nan_count += global_hist[v];
            if (exp == 0 && mant != 0) out.p2.subnormal_count += global_hist[v];
        }
    } else if (dt == LogicalDType::FP16) {
        out.p2.neg_zero_count = global_hist[0x8000];
        for (size_t v = 0; v < 65536; ++v) {
            if (!global_hist[v]) continue;
            uint32_t exp = (v >> 10) & 0x1F;
            uint32_t mant = v & 0x3FF;
            if (exp == 0x1F && mant != 0) out.p2.nan_count += global_hist[v];
            if (exp == 0 && mant != 0) out.p2.subnormal_count += global_hist[v];
        }
    }

    out.p2.active_per_tensor_p50 = exact_quantile(active_vec, 0.50);
    out.p2.active_per_tensor_p95 = exact_quantile(active_vec, 0.95);
    out.p2.active_per_tensor_p99 = exact_quantile(active_vec, 0.99);
    out.p2.active_per_tensor_max = max_active;
    out.p2.max_active_tensor = max_active_name;
    out.p2.cacheline_128b_slack_bytes = total_128_slack;
    out.p2.page_16k_slack_bytes = total_16k_slack;
    out.p2.unaligned_16k_offset_tensors = unaligned_count;

    // --- Populate P3 ---
    out.p3.global_h0_bpw = shannon_entropy_from_counts(global_hist.data(), n_bins, total_elems);
    out.p3.per_tensor_h0_mean_bpw = total_elems ? (weighted_tensor_h0 / static_cast<double>(total_elems)) : 0.0;

    if (W == 8 && tile_sample_elems > 0) {
        double eps128 = static_cast<double>(tile128_esc_sum) / static_cast<double>(tile_sample_elems);
        double eps1024 = static_cast<double>(tile1024_esc_sum) / static_cast<double>(tile_sample_elems);
        out.p3.tile128_oob_2bit_bpw = 2.0 + (4.0 * 8.0) / 128.0 + eps128 * (8.0 + 8.0);
        out.p3.tile1024_oob_2bit_bpw = 2.0 + (4.0 * 8.0) / 1024.0 + eps1024 * (10.0 + 8.0);
    }

    for (size_t ki = 0; ki < 7; ++ki) {
        uint32_t idx_bits = static_cast<uint32_t>(ki + 1);
        if (idx_bits >= eff_W) break;

        // OOB point
        {
            LutPointStats pt{};
            pt.k_entries = kOobK[ki];
            pt.index_bits = idx_bits;
            pt.in_band = false;
            uint64_t sum_esc = 0;
            uint64_t max_esc = 0;
            std::string worst;
            std::vector<double> rates;
            rates.reserve(accs.size());
            for (const auto& acc : accs) {
                uint64_t e = acc.oob_escapes[ki];
                sum_esc += e;
                double r = acc.num_elems ? static_cast<double>(e) / static_cast<double>(acc.num_elems) : 0.0;
                rates.push_back(r);
                if (e > max_esc || worst.empty()) {
                    if (e >= max_esc) {
                        max_esc = e;
                        worst = acc.name;
                    }
                }
            }
            pt.escape_rate_mean = total_elems ? static_cast<double>(sum_esc) / static_cast<double>(total_elems) : 0.0;
            pt.escape_rate_p50 = exact_quantile(rates, 0.50);
            pt.escape_rate_p95 = exact_quantile(rates, 0.95);
            pt.escape_rate_p99 = exact_quantile(rates, 0.99);
            pt.max_escapes_elements = max_esc;
            pt.worst_tensor = worst;

            // Cost: k bits/elem + (u16 offset + W-bit literal) per escape + LUT table + 32-bit count per 65536 subtile
            double avg_elems = accs.empty() ? 1.0 : static_cast<double>(total_elems) / static_cast<double>(accs.size());
            double header_bpw = (pt.k_entries * eff_W + std::ceil(avg_elems / 65536.0) * 32.0) / std::max(1.0, avg_elems);
            pt.effective_bpw = static_cast<double>(idx_bits) + pt.escape_rate_mean * (16.0 + eff_W) + header_bpw;

            if (ki == 1 && total_simd32_warps > 0) {
                pt.simd32_prob_any_escape =
                    static_cast<double>(total_simd32_esc_warps) / static_cast<double>(total_simd32_warps);
                pt.simd32_effective_bpw =
                    static_cast<double>(idx_bits) + (1.0 / 32.0) + pt.simd32_prob_any_escape * (32.0 / 32.0) +
                    pt.escape_rate_mean * eff_W;
            }
            out.p3.oob_curves.push_back(std::move(pt));
        }

        // In-band point
        {
            LutPointStats pt{};
            pt.k_entries = kInbandK[ki];
            pt.index_bits = idx_bits;
            pt.in_band = true;
            uint64_t sum_esc = 0;
            uint64_t max_esc = 0;
            std::string worst;
            std::vector<double> rates;
            rates.reserve(accs.size());
            for (const auto& acc : accs) {
                uint64_t e = acc.inband_escapes[ki];
                sum_esc += e;
                double r = acc.num_elems ? static_cast<double>(e) / static_cast<double>(acc.num_elems) : 0.0;
                rates.push_back(r);
                if (e > max_esc || worst.empty()) {
                    if (e >= max_esc) {
                        max_esc = e;
                        worst = acc.name;
                    }
                }
            }
            pt.escape_rate_mean = total_elems ? static_cast<double>(sum_esc) / static_cast<double>(total_elems) : 0.0;
            pt.escape_rate_p50 = exact_quantile(rates, 0.50);
            pt.escape_rate_p95 = exact_quantile(rates, 0.95);
            pt.escape_rate_p99 = exact_quantile(rates, 0.99);
            pt.max_escapes_elements = max_esc;
            pt.worst_tensor = worst;
            double avg_elems = accs.empty() ? 1.0 : static_cast<double>(total_elems) / static_cast<double>(accs.size());
            double header_bpw = (pt.k_entries * eff_W) / std::max(1.0, avg_elems);
            pt.effective_bpw = static_cast<double>(idx_bits) + pt.escape_rate_mean * eff_W + header_bpw;
            out.p3.inband_curves.push_back(std::move(pt));
        }
    }

    return out;
}

}  // namespace wxray
