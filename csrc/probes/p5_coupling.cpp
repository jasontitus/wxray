#include "probes/probes.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace wxray {

namespace {

std::string canonical_stem(const std::string& name) {
    static constexpr const char* kKnownSuffixes[] = {
        ".weight_scale_inv",
        ".weight_scale",
        ".scales",
        ".scale",
        ".qweight",
        ".weight",
        "_weight_scale_inv",
        "_weight_scale",
        "_scales",
        "_scale",
        "_qweight",
        "_weight",
    };
    std::string cur = name;
    bool stripped_any = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const char* suf : kKnownSuffixes) {
            size_t slen = std::strlen(suf);
            if (cur.size() > slen && cur.compare(cur.size() - slen, slen, suf) == 0) {
                cur.resize(cur.size() - slen);
                stripped_any = true;
                changed = true;
                break;
            }
        }
    }
    if (stripped_any) return cur;
    auto pos = name.rfind('.');
    if (pos == std::string::npos) return name;
    return name.substr(0, pos);
}

inline uint8_t extract_scale_bin(const uint8_t* raw, size_t elem_idx, LogicalDType sdt) {
    uint32_t sW = logical_bit_width(sdt);
    if (sW == 8) {
        return raw[elem_idx];
    }
    if (sW == 16) {
        uint16_t u16 = 0;
        std::memcpy(&u16, raw + elem_idx * 2, 2);
        return (sdt == LogicalDType::FP16) ? static_cast<uint8_t>((u16 >> 10) & 0x1F)
                                           : static_cast<uint8_t>((u16 >> 7) & 0xFF);
    }
    if (sW == 32) {
        uint32_t u32 = 0;
        std::memcpy(&u32, raw + elem_idx * 4, 4);
        return static_cast<uint8_t>((u32 >> 23) & 0xFF);
    }
    if (sW == 64) {
        uint64_t u64 = 0;
        std::memcpy(&u64, raw + elem_idx * 8, 8);
        return static_cast<uint8_t>(((u64 >> 52) & 0x7FFULL) >> 3);
    }
    return 0;
}

struct P5WorkerAccum {
    uint64_t total_elems = 0;
    uint64_t total_blocks = 0;
    uint64_t nib_hist[16] = {0};
    uint64_t byte_hist[256] = {0};
    uint64_t block_active_hist[17] = {0};
    uint64_t blocks_max_bin_le_3 = 0;
    uint64_t blocks_top_le_1 = 0;
    uint64_t blocks_top_le_2 = 0;
    uint64_t bimodal_total_bits = 0;
    uint64_t scale_weight_joint[256][16] = {{0}};
    uint64_t rel_scale_weight_joint[256][16] = {{0}};
    uint64_t coupled_elems = 0;
    std::vector<uint64_t> pair16_hist;
    uint64_t pair16_count = 0;
    uint64_t markov_joint[256][256] = {{0}};
    uint64_t markov_transitions = 0;
    uint64_t zero_elems = 0;
    uint64_t groups_4 = 0, sparse_2_4 = 0;
    uint64_t groups_8 = 0, sparse_4_8 = 0;
    uint64_t vec16_total = 0, vec16_zero = 0;
    uint64_t vec32_total = 0, vec32_zero = 0;
};

double conditional_entropy_w_given_s(const uint64_t joint[256][16], uint64_t total) {
    if (total == 0) return 0.0;
    double inv_tot = 1.0 / static_cast<double>(total);
    double h_cond = 0.0;
    for (size_t s = 0; s < 256; ++s) {
        uint64_t s_sum = 0;
        for (size_t w = 0; w < 16; ++w) s_sum += joint[s][w];
        if (s_sum == 0) continue;
        double p_s = static_cast<double>(s_sum) * inv_tot;
        double inv_s = 1.0 / static_cast<double>(s_sum);
        double h_w_s = 0.0;
        for (size_t w = 0; w < 16; ++w) {
            uint64_t c = joint[s][w];
            if (c > 0) {
                double p = static_cast<double>(c) * inv_s;
                h_w_s -= p * std::log2(p);
            }
        }
        h_cond += p_s * h_w_s;
    }
    return h_cond;
}

double evaluate_scale_permutation_gain(const TensorDescriptor& scale_td, bool evict_pages) {
    uint32_t sW = logical_bit_width(scale_td.dtype);
    if (sW != 8 && sW != 16 && sW != 32 && sW != 64) return 0.0;
    size_t elem_bytes = std::max<size_t>(1, sW / 8);
    size_t raw_cols = scale_td.cols > 0 ? static_cast<size_t>(scale_td.cols) : 1;
    size_t max_read = std::min<size_t>(scale_td.byte_length, 512 * raw_cols * elem_bytes);
    if (max_read == 0) return 0.0;
    TensorSample view(scale_td, max_read, raw_cols * elem_bytes);
    size_t rows = view.size() / (raw_cols * elem_bytes);
    rows = std::min<size_t>(rows, 512);
    size_t cols = std::min<size_t>(raw_cols, 1024);
    if (rows < 4 || cols < 4) {
        if (evict_pages) view.evict_pages();
        return 0.0;
    }

    std::vector<uint8_t> mat_buf;
    const uint8_t* mat = view.data();
    size_t row_stride = raw_cols;
    if (sW != 8) {
        mat_buf.resize(rows * cols);
        const uint8_t* raw = view.data();
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                mat_buf[r * cols + c] = extract_scale_bin(raw, r * raw_cols + c, scale_td.dtype);
            }
        }
        mat = mat_buf.data();
        row_stride = cols;
    }

    auto row_delta_h0 = [&](const std::vector<size_t>& col_order) {
        uint64_t dz_hist[256] = {0};
        uint64_t cnt = 0;
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* rp = mat + r * row_stride;
            for (size_t j = 1; j < col_order.size(); ++j) {
                int8_t d = static_cast<int8_t>(rp[col_order[j]] - rp[col_order[j - 1]]);
                uint8_t zz = static_cast<uint8_t>((static_cast<uint8_t>(d) << 1) ^ static_cast<uint8_t>(d >> 7));
                dz_hist[zz]++;
                cnt++;
            }
        }
        if (!cnt) return 0.0;
        double inv = 1.0 / static_cast<double>(cnt);
        double h = 0.0;
        for (uint64_t c : dz_hist) {
            if (c) {
                double p = static_cast<double>(c) * inv;
                h -= p * std::log2(p);
            }
        }
        return h;
    };

    std::vector<size_t> ident(cols);
    for (size_t c = 0; c < cols; ++c) ident[c] = c;
    double base_h = row_delta_h0(ident);

    // Greedy nearest-neighbor L1 column permutation
    std::vector<bool> used(cols, false);
    std::vector<size_t> perm;
    perm.reserve(cols);
    perm.push_back(0);
    used[0] = true;
    for (size_t step = 1; step < cols; ++step) {
        size_t cur = perm.back();
        size_t best_next = 0;
        uint64_t best_dist = UINT64_MAX;
        for (size_t cand = 0; cand < cols; ++cand) {
            if (used[cand]) continue;
            uint64_t dist = 0;
            for (size_t r = 0; r < rows; r += 2) {
                dist += static_cast<uint64_t>(
                    std::abs(static_cast<int>(mat[r * row_stride + cur]) - static_cast<int>(mat[r * row_stride + cand])));
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_next = cand;
            }
        }
        used[best_next] = true;
        perm.push_back(best_next);
    }
    double perm_h = row_delta_h0(perm);
    if (evict_pages) view.evict_pages();
    return std::max(0.0, base_h - perm_h);
}

}  // namespace

P5CouplingResult run_probe_p5(
    const std::vector<TensorDescriptor>& weight_tensors,
    const std::vector<TensorDescriptor>& scale_tensors,
    uint32_t block_size,
    bool allow_permutations,
    size_t num_threads,
    bool evict_pages) {
    P5CouplingResult out{};
    out.block_size = block_size == 0 ? 32 : block_size;
    if (weight_tensors.empty()) return out;

    LogicalDType w_dt = weight_tensors[0].dtype;
    uint32_t W = logical_bit_width(w_dt);
    if (w_dt == LogicalDType::UINT2_PACKED_U8) out.weight_dtype = "uint2";
    else if (w_dt == LogicalDType::FP4_E2M1_PACKED_U8) out.weight_dtype = "fp4_e2m1";
    else if (w_dt == LogicalDType::UINT4_PACKED_U8) out.weight_dtype = "uint4";
    else if (w_dt == LogicalDType::INT4_PACKED_U8) out.weight_dtype = "int4";
    else if (w_dt == LogicalDType::FP8_E4M3) out.weight_dtype = "fp8_e4m3";
    else if (w_dt == LogicalDType::FP8_E5M2) out.weight_dtype = "fp8_e5m2";
    else if (w_dt == LogicalDType::E8M0) out.weight_dtype = "e8m0";
    else if (w_dt == LogicalDType::INT8) out.weight_dtype = "int8";
    else out.weight_dtype = (W == 4) ? "fp4" : "uint8";

    std::unordered_map<std::string, const TensorDescriptor*> scale_by_stem;
    for (const auto& st : scale_tensors) {
        scale_by_stem[canonical_stem(st.name)] = &st;
    }

    // Size worker accumulators to O(num_threads) rather than O(weight_tensors.size())
    // so 50,000-tensor MoE sweeps allocate ~10 MB instead of >50 GB.
    size_t eff_threads = (num_threads == 0) ? default_hardware_threads() : num_threads;
    size_t n_workers = std::max<size_t>(1, std::min<size_t>({eff_threads, weight_tensors.size(), size_t(128)}));
    std::vector<P5WorkerAccum> workers(n_workers);
    for (auto& w : workers) {
        w.pair16_hist.assign(65536, 0);
    }

    size_t align_bytes = 2;
    if (W == 2) {
        size_t blk_elems = std::max<size_t>(4, (out.block_size / 4) * 4);
        align_bytes = std::max<size_t>(2, blk_elems / 4);
    } else if (W == 4) {
        size_t blk_elems = std::max<size_t>(2, (out.block_size / 2) * 2);
        align_bytes = std::max<size_t>(2, blk_elems / 2);
    } else {
        align_bytes = std::max<size_t>(2, static_cast<size_t>(out.block_size) * std::max<size_t>(1, W / 8));
    }

    parallel_for(weight_tensors.size(), n_workers, [&](size_t idx, size_t wid) {
        const auto& wtd = weight_tensors[idx];
        auto& acc = workers[wid];

        // Cap per-tensor scan to 2 MB so large MoE weight sweeps stay sub-second
        TensorSample w_view(wtd, 2ULL * 1024 * 1024, align_bytes);
        const uint8_t* w_ptr = w_view.data();
        size_t w_bytes = w_view.size();
        size_t scan_bytes = std::min<size_t>(w_bytes, 2ULL * 1024 * 1024);
        size_t run_b = std::max<size_t>(1, w_view.run_bytes());

        const TensorDescriptor* std_ptr = nullptr;
        auto it = scale_by_stem.find(canonical_stem(wtd.name));
        if (it != scale_by_stem.end()) std_ptr = it->second;

        MappedView s_view;
        const uint8_t* s_ptr = nullptr;
        size_t s_num_elems = 0;
        LogicalDType s_dt = LogicalDType::UINT8;
        std::vector<uint8_t> s_col_medians;
        size_t s_cols = 1;
        if (std_ptr) {
            s_dt = std_ptr->dtype;
            uint32_t sW = logical_bit_width(s_dt);
            if (sW == 8 || sW == 16 || sW == 32 || sW == 64) {
                size_t s_elem_bytes = sW / 8;
                s_view = MmapArena::instance().acquire(
                    std_ptr->shard_path, std_ptr->byte_offset, std_ptr->byte_length, true);
                s_ptr = s_view.data();
                s_num_elems = s_view.size() / s_elem_bytes;
                s_cols = std_ptr->cols > 0 ? static_cast<size_t>(std_ptr->cols) : 1;
                size_t total_s_rows = s_num_elems / s_cols;
                size_t s_rows = std::min<size_t>(total_s_rows, 512);
                if (s_rows > 0) {
                    s_col_medians.resize(s_cols, 127);
                    std::vector<uint8_t> col_vals(s_rows);
                    for (size_t c = 0; c < s_cols; ++c) {
                        for (size_t r = 0; r < s_rows; ++r) {
                            size_t source_row = stratified_index(r, s_rows, total_s_rows);
                            col_vals[r] = extract_scale_bin(s_ptr, source_row * s_cols + c, s_dt);
                        }
                        std::nth_element(col_vals.begin(), col_vals.begin() + s_rows / 2, col_vals.end());
                        s_col_medians[c] = col_vals[s_rows / 2];
                    }
                }
            }
        }

        // 16-bit pair joint histogram (2-byte pairs within contiguous sample slabs; alignment-safe load)
        for (size_t slab_off = 0; slab_off < scan_bytes; slab_off += run_b) {
            size_t slab_len = std::min(run_b, scan_bytes - slab_off);
            size_t slab_pairs = slab_len / 2;
            const uint8_t* sp = w_ptr + slab_off;
            for (size_t i = 0; i < slab_pairs; ++i) {
                uint16_t pair_v = static_cast<uint16_t>(sp[2 * i]) |
                                  (static_cast<uint16_t>(sp[2 * i + 1]) << 8);
                acc.pair16_hist[pair_v]++;
            }
            acc.pair16_count += slab_pairs;
        }

        if (W == 2) {
            size_t blk_elems = std::max<size_t>(4, (out.block_size / 4) * 4);
            size_t blk_bytes = blk_elems / 4;
            size_t n_blocks = (blk_bytes > 0) ? (scan_bytes / blk_bytes) : 0;
            acc.total_blocks += n_blocks;
            acc.total_elems += n_blocks * blk_elems;
            uint8_t prev_c = 0;
            bool has_prev = false;
            for (size_t b = 0; b < n_blocks; ++b) {
                size_t byte_off = b * blk_bytes;
                if (byte_off % run_b == 0) has_prev = false;
                const uint8_t* bp = w_ptr + byte_off;
                uint16_t active_mask = 0;
                for (size_t j = 0; j < blk_bytes; ++j) {
                    if (j > 0 && (byte_off + j) % run_b == 0) has_prev = false;
                    uint8_t bv = bp[j];
                    uint8_t cs[4] = {
                        static_cast<uint8_t>(bv & 3U),
                        static_cast<uint8_t>((bv >> 2) & 3U),
                        static_cast<uint8_t>((bv >> 4) & 3U),
                        static_cast<uint8_t>((bv >> 6) & 3U),
                    };
                    for (uint8_t c : cs) {
                        acc.nib_hist[c]++;
                        active_mask |= static_cast<uint16_t>(1U << c);
                        if (c == 1) acc.zero_elems++;  // standard symmetric ternary {-1,0,+1} -> {0,1,2} zero bin
                        if (has_prev) {
                            acc.markov_joint[prev_c][c]++;
                            acc.markov_transitions++;
                        }
                        prev_c = c;
                        has_prev = true;
                    }
                }
                uint32_t act = static_cast<uint32_t>(std::popcount(active_mask));
                acc.block_active_hist[std::min<uint32_t>(act, 16)]++;
            }
        } else if (W == 4) {
            size_t blk_elems = std::max<size_t>(2, (static_cast<size_t>(out.block_size) / 2) * 2);
            size_t blk_bytes = blk_elems / 2;
            size_t n_blocks = (blk_bytes > 0) ? (scan_bytes / blk_bytes) : 0;
            acc.total_blocks += n_blocks;
            acc.total_elems += n_blocks * blk_elems;

            auto is_top_bin = [&](uint8_t nib) -> bool {
                if (w_dt == LogicalDType::UINT4_PACKED_U8) {
                    return std::abs(static_cast<int>(nib) - 8) >= 4;
                }
                if (w_dt == LogicalDType::INT4_PACKED_U8) {
                    // Signed 4-bit two's complement [-8, 7]: center 8 bins are [-4, 3]; outliers are [-8, -5] U [4, 7]
                    return ((nib >> 3) ^ ((nib >> 2) & 1U)) != 0;
                }
                // E2M1: bit 2 (0x4) == 1 iff |w| >= 2.0
                return (nib & 0x04) != 0;
            };

            auto is_zero = [&](uint8_t nib) -> bool {
                if (w_dt == LogicalDType::UINT4_PACKED_U8) return nib == 8;
                if (w_dt == LogicalDType::INT4_PACKED_U8) return nib == 0;
                return (nib & 0x07) == 0;  // +0.0 or -0.0 in FP4 E2M1
            };

            uint8_t prev_nib = 0;
            bool has_prev = false;

            for (size_t b = 0; b < n_blocks; ++b) {
                size_t byte_off = b * blk_bytes;
                if (byte_off % run_b == 0) has_prev = false;
                const uint8_t* bp = w_ptr + byte_off;
                uint16_t active_mask = 0;
                uint32_t top_count = 0;

                size_t scale_idx = w_view.source_offset(byte_off) / blk_bytes;
                bool has_scale = (s_ptr != nullptr && scale_idx < s_num_elems);
                uint8_t sc = has_scale ? extract_scale_bin(s_ptr, scale_idx, s_dt) : 0;
                uint8_t rel_sc = (has_scale && !s_col_medians.empty())
                                     ? static_cast<uint8_t>(sc - s_col_medians[scale_idx % s_cols])
                                     : 0;

                bool vec16_all_z0 = true, vec16_all_z1 = true;
                for (size_t j = 0; j < blk_bytes; ++j) {
                    if (j > 0 && (byte_off + j) % run_b == 0) has_prev = false;
                    uint8_t byte_v = bp[j];
                    uint8_t n0 = byte_v & 0x0F;
                    uint8_t n1 = (byte_v >> 4) & 0x0F;

                    acc.nib_hist[n0]++;
                    acc.nib_hist[n1]++;
                    active_mask |= static_cast<uint16_t>((1U << n0) | (1U << n1));

                    if (is_top_bin(n0)) top_count++;
                    if (is_top_bin(n1)) top_count++;

                    bool z0 = is_zero(n0);
                    bool z1 = is_zero(n1);
                    if (z0) acc.zero_elems++;
                    if (z1) acc.zero_elems++;

                    if (j < 8 && (!z0 || !z1)) vec16_all_z0 = false;
                    if (j >= 8 && j < 16 && (!z0 || !z1)) vec16_all_z1 = false;

                    if (has_prev) {
                        acc.markov_joint[prev_nib][n0]++;
                        acc.markov_transitions++;
                    }
                    acc.markov_joint[n0][n1]++;
                    acc.markov_transitions++;
                    prev_nib = n1;
                    has_prev = true;

                    if (has_scale) {
                        acc.scale_weight_joint[sc][n0]++;
                        acc.scale_weight_joint[sc][n1]++;
                        acc.rel_scale_weight_joint[rel_sc][n0]++;
                        acc.rel_scale_weight_joint[rel_sc][n1]++;
                        acc.coupled_elems += 2;
                    }
                }

                // Semi-structured 2:4 and 4:8 sparsity on 32-element block
                if (blk_bytes >= 16) {
                    acc.vec16_total += 2;
                    if (vec16_all_z0) acc.vec16_zero++;
                    if (vec16_all_z1) acc.vec16_zero++;
                    acc.vec32_total += 1;
                    if (vec16_all_z0 && vec16_all_z1) acc.vec32_zero++;

                    for (size_t g = 0; g < 16; g += 2) {
                        uint8_t b0 = bp[g], b1 = bp[g + 1];
                        uint8_t ns[4] = {uint8_t(b0 & 0xF), uint8_t(b0 >> 4), uint8_t(b1 & 0xF), uint8_t(b1 >> 4)};
                        int zc = 0;
                        for (uint8_t nib : ns) {
                            if (is_zero(nib)) zc++;
                        }
                        acc.groups_4++;
                        if (zc >= 2) acc.sparse_2_4++;
                    }
                    for (size_t g = 0; g < 16; g += 4) {
                        int zc = 0;
                        for (size_t k = 0; k < 4; ++k) {
                            uint8_t bv = bp[g + k];
                            uint8_t lo = bv & 0xF, hi = bv >> 4;
                            if (is_zero(lo)) zc++;
                            if (is_zero(hi)) zc++;
                        }
                        acc.groups_8++;
                        if (zc >= 4) acc.sparse_4_8++;
                    }
                }

                uint32_t act_cnt = static_cast<uint32_t>(std::popcount(active_mask));
                acc.block_active_hist[std::min<uint32_t>(16, act_cnt)]++;
                if (top_count == 0) acc.blocks_max_bin_le_3++;
                if (top_count <= 1) acc.blocks_top_le_1++;
                if (top_count <= 2) acc.blocks_top_le_2++;

                // Bimodal block coding bit budget for 32-element block:
                // Mode 0 (tag=0): 1 + 32*4 = 129 bits
                // Mode 1 (tag=1, top_count <= 2): 1 (tag) + 2 (count 0..2) + 96 (3b narrowed stream) + 5*top_count
                if (blk_elems == 32) {
                    if (top_count <= 2) {
                        acc.bimodal_total_bits += (1 + 2 + 96 + 5 * top_count);
                    } else {
                        acc.bimodal_total_bits += 129;
                    }
                } else {
                    acc.bimodal_total_bits += blk_elems * 4;
                }
            }
        } else {
            // 8-bit weights / stream analysis
            acc.total_elems += scan_bytes;
            for (size_t i = 0; i < scan_bytes; ++i) {
                uint8_t v = w_ptr[i];
                acc.byte_hist[v]++;
                if (v == 0) acc.zero_elems++;
                if (i % run_b != 0) {
                    acc.markov_joint[w_ptr[i - 1]][v]++;
                    acc.markov_transitions++;
                }
            }
            for (size_t slab_off = 0; slab_off < scan_bytes; slab_off += run_b) {
                size_t slab_len = std::min(run_b, scan_bytes - slab_off);
                for (size_t off = 0; off + 32 <= slab_len; off += 32) {
                    const uint8_t* sp = w_ptr + slab_off + off;
                    bool z0 = true, z1 = true;
                    for (size_t k = 0; k < 16; ++k) {
                        if (sp[k] != 0) z0 = false;
                        if (sp[16 + k] != 0) z1 = false;
                    }
                    acc.vec16_total += 2;
                    if (z0) acc.vec16_zero++;
                    if (z1) acc.vec16_zero++;
                    acc.vec32_total += 1;
                    if (z0 && z1) acc.vec32_zero++;
                }
            }
        }

        if (evict_pages) {
            w_view.evict_pages();
            if (s_view.valid()) s_view.evict_pages();
        }
    });

    // Reduce worker accumulators
    P5WorkerAccum tot{};
    tot.pair16_hist.assign(65536, 0);
    for (const auto& a : workers) {
        tot.total_elems += a.total_elems;
        tot.total_blocks += a.total_blocks;
        tot.blocks_max_bin_le_3 += a.blocks_max_bin_le_3;
        tot.blocks_top_le_1 += a.blocks_top_le_1;
        tot.blocks_top_le_2 += a.blocks_top_le_2;
        tot.bimodal_total_bits += a.bimodal_total_bits;
        tot.coupled_elems += a.coupled_elems;
        tot.pair16_count += a.pair16_count;
        tot.markov_transitions += a.markov_transitions;
        tot.zero_elems += a.zero_elems;
        tot.groups_4 += a.groups_4;
        tot.sparse_2_4 += a.sparse_2_4;
        tot.groups_8 += a.groups_8;
        tot.sparse_4_8 += a.sparse_4_8;
        tot.vec16_total += a.vec16_total;
        tot.vec16_zero += a.vec16_zero;
        tot.vec32_total += a.vec32_total;
        tot.vec32_zero += a.vec32_zero;
        for (size_t i = 0; i < 16; ++i) tot.nib_hist[i] += a.nib_hist[i];
        for (size_t i = 0; i < 256; ++i) tot.byte_hist[i] += a.byte_hist[i];
        for (size_t i = 0; i <= 16; ++i) tot.block_active_hist[i] += a.block_active_hist[i];
        for (size_t s = 0; s < 256; ++s) {
            for (size_t w = 0; w < 16; ++w) {
                tot.scale_weight_joint[s][w] += a.scale_weight_joint[s][w];
                tot.rel_scale_weight_joint[s][w] += a.rel_scale_weight_joint[s][w];
            }
            for (size_t b = 0; b < 256; ++b) {
                tot.markov_joint[s][b] += a.markov_joint[s][b];
            }
        }
        for (size_t p = 0; p < 65536; ++p) tot.pair16_hist[p] += a.pair16_hist[p];
    }

    if (W == 2) {
        out.bimodal_effective_bpw = 2.0;
        uint32_t active_glob = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            if (tot.nib_hist[c] == 0) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "0x%X", c);
                out.dead_weight_codes.emplace_back(buf);
            } else {
                active_glob++;
            }
        }
        if (active_glob <= 3 && tot.total_elems > 0) {
            // 5 ternary trits packed into 1 byte (3^5 = 243 <= 256) -> 8 bits / 5 elems = 1.600 bpw!
            out.bimodal_effective_bpw = 1.60;
            out.bimodal_est_savings_bpw = 0.40;
            // Symmetric ternary schemes ({0,1,2}, {0,2,3}, {1,2,3}) always peak at the 0 trit
            tot.zero_elems = *std::max_element(tot.nib_hist, tot.nib_hist + 4);
        }
        if (tot.total_blocks > 0) {
            double sum_act = 0.0;
            uint64_t cum = 0;
            bool got_p50 = false, got_p95 = false;
            for (uint32_t k = 0; k <= 4; ++k) {
                sum_act += static_cast<double>(k) * static_cast<double>(tot.block_active_hist[k]);
                cum += tot.block_active_hist[k];
                if (!got_p50 && cum * 2 >= tot.total_blocks) {
                    out.active_symbols_per_block_p50 = k;
                    got_p50 = true;
                }
                if (!got_p95 && cum * 100 >= tot.total_blocks * 95) {
                    out.active_symbols_per_block_p95 = k;
                    got_p95 = true;
                }
            }
            out.active_symbols_per_block_mean = sum_act / static_cast<double>(tot.total_blocks);
        }
    } else if (W == 4) {
        for (uint32_t c = 0; c < 16; ++c) {
            if (tot.nib_hist[c] == 0) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "0x%X", c);
                out.dead_weight_codes.emplace_back(buf);
            }
        }
        if (tot.total_blocks > 0) {
            double sum_act = 0.0;
            uint64_t cum = 0;
            bool got_p50 = false, got_p95 = false;
            for (uint32_t k = 0; k <= 16; ++k) {
                sum_act += static_cast<double>(k) * static_cast<double>(tot.block_active_hist[k]);
                cum += tot.block_active_hist[k];
                if (!got_p50 && cum * 2 >= tot.total_blocks) {
                    out.active_symbols_per_block_p50 = k;
                    got_p50 = true;
                }
                if (!got_p95 && cum * 100 >= tot.total_blocks * 95) {
                    out.active_symbols_per_block_p95 = k;
                    got_p95 = true;
                }
            }
            out.active_symbols_per_block_mean = sum_act / static_cast<double>(tot.total_blocks);
            out.blocks_max_bin_le_3_pct = 100.0 * static_cast<double>(tot.blocks_max_bin_le_3) / tot.total_blocks;
            out.blocks_top_outliers_le_1_pct = 100.0 * static_cast<double>(tot.blocks_top_le_1) / tot.total_blocks;
            out.blocks_top_outliers_le_2_pct = 100.0 * static_cast<double>(tot.blocks_top_le_2) / tot.total_blocks;
        }
        if (tot.total_elems > 0) {
            out.bimodal_effective_bpw = static_cast<double>(tot.bimodal_total_bits) / static_cast<double>(tot.total_elems);
            out.bimodal_est_savings_bpw = std::max(0.0, 4.0 - out.bimodal_effective_bpw);
        }
        out.h_weight_given_scale_bpw = conditional_entropy_w_given_s(tot.scale_weight_joint, tot.coupled_elems);
        out.h_weight_given_scale_rel_col_bpw =
            conditional_entropy_w_given_s(tot.rel_scale_weight_joint, tot.coupled_elems);
    }

    // 16-bit pair entropy normalized per logical element (4 nibbles in 16 bits for W=4; 2 bytes for W=8)
    if (tot.pair16_count > 0) {
        double inv = 1.0 / static_cast<double>(tot.pair16_count);
        double h16 = 0.0;
        for (uint64_t c : tot.pair16_hist) {
            if (c > 0) {
                double p = static_cast<double>(c) * inv;
                h16 -= p * std::log2(p);
            }
        }
        double elems_per_u16 = (W == 2) ? 8.0 : ((W == 4) ? 4.0 : 2.0);
        out.joint_2byte_h_bpw = h16 / elems_per_u16;
    }

    // 1st-order Markov conditional entropy H(X_t | X_{t-1})
    if (tot.markov_transitions > 0) {
        size_t max_sym = (W == 2) ? 4 : ((W == 4) ? 16 : 256);
        double inv_tot = 1.0 / static_cast<double>(tot.markov_transitions);
        double h1 = 0.0;
        for (size_t prev = 0; prev < max_sym; ++prev) {
            uint64_t row_sum = 0;
            for (size_t cur = 0; cur < max_sym; ++cur) row_sum += tot.markov_joint[prev][cur];
            if (!row_sum) continue;
            double p_prev = static_cast<double>(row_sum) * inv_tot;
            double inv_row = 1.0 / static_cast<double>(row_sum);
            double h_row = 0.0;
            for (size_t cur = 0; cur < max_sym; ++cur) {
                uint64_t c = tot.markov_joint[prev][cur];
                if (c > 0) {
                    double p = static_cast<double>(c) * inv_row;
                    h_row -= p * std::log2(p);
                }
            }
            h1 += p_prev * h_row;
        }
        out.markov_h1_bpw = h1;
    }

    if (tot.total_elems > 0) {
        out.zero_density = static_cast<double>(tot.zero_elems) / static_cast<double>(tot.total_elems);
    }
    if (tot.groups_4 > 0) out.sparsity_2_4_rate = static_cast<double>(tot.sparse_2_4) / tot.groups_4;
    if (tot.groups_8 > 0) out.sparsity_4_8_rate = static_cast<double>(tot.sparse_4_8) / tot.groups_8;
    if (tot.vec16_total > 0) out.simd_16b_all_zero_rate = static_cast<double>(tot.vec16_zero) / tot.vec16_total;
    if (tot.vec32_total > 0) out.simd_32b_all_zero_rate = static_cast<double>(tot.vec32_zero) / tot.vec32_total;

    if (allow_permutations && !scale_tensors.empty()) {
        out.permutation_evaluated = true;
        size_t n_eval = std::min<size_t>(scale_tensors.size(), 8);
        double sum_gain = 0.0;
        for (size_t i = 0; i < n_eval; ++i) {
            sum_gain += evaluate_scale_permutation_gain(scale_tensors[i], evict_pages);
        }
        out.permuted_col_delta_savings_bpw = sum_gain / static_cast<double>(n_eval);
    }

    return out;
}

}  // namespace wxray
