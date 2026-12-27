#include "probes/probes.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace wxray {

namespace {

inline uint8_t zigzag_i8(int8_t d) {
    return static_cast<uint8_t>((static_cast<uint8_t>(d) << 1) ^ static_cast<uint8_t>(d >> 7));
}

inline int8_t wrapped_delta(uint8_t cur, uint8_t prev, uint32_t plane_w) {
    if (plane_w == 2) {
        uint8_t u = (cur - prev) & 0x03U;
        return (u >= 2) ? static_cast<int8_t>(static_cast<int>(u) - 4) : static_cast<int8_t>(u);
    }
    if (plane_w == 4) {
        uint8_t u = (cur - prev) & 0x0FU;
        return (u >= 8) ? static_cast<int8_t>(static_cast<int>(u) - 16) : static_cast<int8_t>(u);
    }
    return static_cast<int8_t>(cur - prev);
}

inline uint32_t bitwidth_for_span(uint32_t span) {
    if (span == 0) return 0;
    return 32U - static_cast<uint32_t>(std::countl_zero(span));
}

double entropy_256(const uint64_t counts[256], uint64_t total) {
    if (total == 0) return 0.0;
    double inv = 1.0 / static_cast<double>(total);
    double h = 0.0;
    for (size_t i = 0; i < 256; ++i) {
        if (counts[i] > 0) {
            double p = static_cast<double>(counts[i]) * inv;
            h -= p * std::log2(p);
        }
    }
    return h;
}

uint8_t exact_mode_u8(const uint32_t counts[256]) {
    uint32_t best_c = counts[0];
    uint8_t best_v = 0;
    for (uint32_t v = 1; v < 256; ++v) {
        if (counts[v] > best_c) {
            best_c = counts[v];
            best_v = static_cast<uint8_t>(v);
        }
    }
    return best_v;
}

struct OrderStats3 {
    uint32_t min0 = 0xFFFFFFFFU, min1 = 0xFFFFFFFFU, min2 = 0xFFFFFFFFU;
    uint32_t max0 = 0, max1 = 0, max2 = 0;

    inline void push(uint32_t v) {
        if (v <= min0) {
            min2 = min1;
            min1 = min0;
            min0 = v;
        } else if (v <= min1) {
            min2 = min1;
            min1 = v;
        } else if (v < min2) {
            min2 = v;
        }

        if (v >= max0) {
            max2 = max1;
            max1 = max0;
            max0 = v;
        } else if (v >= max1) {
            max2 = max1;
            max1 = v;
        } else if (v > max2) {
            max2 = v;
        }
    }

    uint32_t span_m0() const { return max0 >= min0 ? (max0 - min0) : 0; }

    uint32_t span_m1() const {
        uint32_t drop_hi = max1 >= min0 ? (max1 - min0) : 0;
        uint32_t drop_lo = max0 >= min1 ? (max0 - min1) : 0;
        return std::min(drop_hi, drop_lo);
    }

    uint32_t span_m2() const {
        uint32_t s0 = max2 >= min0 ? (max2 - min0) : 0;
        uint32_t s1 = max1 >= min1 ? (max1 - min1) : 0;
        uint32_t s2 = max0 >= min2 ? (max0 - min2) : 0;
        return std::min({s0, s1, s2});
    }
};

// Materializes a 2D uint8 symbol plane (rows x cols) from a TensorSample.
void extract_2d_u8_plane(
    const uint8_t* ptr,
    size_t byte_len,
    LogicalDType dt,
    uint64_t desc_cols,
    std::vector<uint8_t>& out_buf,
    size_t& out_rows,
    size_t& out_cols) {
    uint32_t W = logical_bit_width(dt);
    constexpr size_t kMaxPlaneElems = 2ULL * 1024 * 1024;
    if (W == 2) {
        size_t total_elems = byte_len * 4;
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : total_elems;
        out_cols = std::min(out_cols, std::max<size_t>(1, total_elems));
        out_rows = std::max<size_t>(1, total_elems / std::max<size_t>(1, out_cols));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(out_rows, std::min<size_t>(256, row_cap));
        size_t needed = out_rows * out_cols;
        out_buf.resize(needed, 0);
        size_t full_bytes = std::min(byte_len, needed / 4);
        for (size_t i = 0; i < full_bytes; ++i) {
            uint8_t b = ptr[i];
            out_buf[4 * i + 0] = b & 0x03;
            out_buf[4 * i + 1] = (b >> 2) & 0x03;
            out_buf[4 * i + 2] = (b >> 4) & 0x03;
            out_buf[4 * i + 3] = (b >> 6) & 0x03;
        }
        for (size_t rem_i = full_bytes * 4; rem_i < needed && (rem_i / 4) < byte_len; ++rem_i) {
            out_buf[rem_i] = (ptr[rem_i / 4] >> ((rem_i & 3) * 2)) & 0x03;
        }
    } else if (W == 4) {
        size_t total_elems = byte_len * 2;
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : total_elems;
        out_cols = std::min(out_cols, std::max<size_t>(1, total_elems));
        out_rows = std::max<size_t>(1, total_elems / std::max<size_t>(1, out_cols));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(out_rows, std::min<size_t>(256, row_cap));
        size_t needed = out_rows * out_cols;
        out_buf.resize(needed, 0);
        size_t full_bytes = std::min(byte_len, needed / 2);
        for (size_t i = 0; i < full_bytes; ++i) {
            out_buf[2 * i] = ptr[i] & 0x0F;
            out_buf[2 * i + 1] = (ptr[i] >> 4) & 0x0F;
        }
        if ((needed & 1U) != 0U && full_bytes < byte_len) {
            out_buf[needed - 1] = ptr[full_bytes] & 0x0F;
        }
    } else if (W == 8) {
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : byte_len;
        out_cols = std::min(out_cols, std::max<size_t>(1, byte_len));
        out_rows = std::max<size_t>(1, byte_len / std::max<size_t>(1, out_cols));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(out_rows, std::min<size_t>(4096, row_cap));
        size_t needed = std::min(byte_len, out_rows * out_cols);
        out_rows = needed / std::max<size_t>(1, out_cols);
        out_buf.assign(ptr, ptr + out_rows * out_cols);
    } else if (W == 16) {
        size_t elems = byte_len / 2;
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : elems;
        out_cols = std::min(out_cols, std::max<size_t>(1, elems));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(std::max<size_t>(1, elems / std::max<size_t>(1, out_cols)), std::min<size_t>(1024, row_cap));
        size_t needed = out_rows * out_cols;
        out_buf.resize(needed);
        for (size_t i = 0; i < needed; ++i) {
            out_buf[i] = ptr[2 * i + 1];
        }
    } else if (W == 32) {
        size_t elems = byte_len / 4;
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : elems;
        out_cols = std::min(out_cols, std::max<size_t>(1, elems));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(std::max<size_t>(1, elems / std::max<size_t>(1, out_cols)), std::min<size_t>(1024, row_cap));
        size_t needed = out_rows * out_cols;
        out_buf.resize(needed);
        for (size_t i = 0; i < needed; ++i) {
            out_buf[i] = ptr[4 * i + 3];
        }
    } else {
        size_t elems = byte_len / 8;
        out_cols = desc_cols > 0 ? static_cast<size_t>(desc_cols) : elems;
        out_cols = std::min(out_cols, std::max<size_t>(1, elems));
        size_t row_cap = std::max<size_t>(4, kMaxPlaneElems / std::max<size_t>(1, out_cols));
        out_rows = std::min<size_t>(std::max<size_t>(1, elems / std::max<size_t>(1, out_cols)), std::min<size_t>(1024, row_cap));
        size_t needed = out_rows * out_cols;
        out_buf.resize(needed);
        for (size_t i = 0; i < needed; ++i) {
            out_buf[i] = ptr[8 * i + 7];
        }
    }
}

struct P4WorkerAccum {
    uint64_t elems = 0;
    uint64_t raw_hist[256] = {0};
    std::array<std::array<uint64_t, 256>, 7> tail_lo_hists{};
    uint64_t row_res_hist[256] = {0};
    uint64_t col_res_hist[256] = {0};
    uint64_t r1_res_hist[256] = {0};
    uint64_t row_dz_hist[256] = {0};
    uint64_t col_dz_hist[256] = {0};
    uint64_t row_delta_elems = 0;
    uint64_t col_delta_elems = 0;
    uint64_t row_zero_deltas = 0;
    uint64_t col_zero_deltas = 0;
    uint64_t row_xor_bits = 0;
    uint64_t col_xor_bits = 0;
    // PFOR accumulators: [0]=1D_row_32, [1]=1D_row_128, [2]=1D_col_32, [3]=2D_16x16
    double pfor_bits_m0[4] = {0};
    double pfor_bits_m1[4] = {0};
    double pfor_bits_m2[4] = {0};
    uint64_t pfor_elems[4] = {0};
};

void eval_1d_row_pfor(
    const uint8_t* mat,
    size_t rows,
    size_t cols,
    size_t tile_len,
    uint32_t elem_w,
    double& bits_m0,
    double& bits_m1,
    double& bits_m2,
    uint64_t& total_elems) {
    uint32_t idx_bits = bitwidth_for_span(static_cast<uint32_t>(tile_len - 1));
    double header = static_cast<double>(elem_w + 4);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = mat + r * cols;
        for (size_t c = 0; c + tile_len <= cols; c += tile_len) {
            OrderStats3 os;
            for (size_t k = 0; k < tile_len; ++k) os.push(row[c + k]);
            bits_m0 += header + tile_len * bitwidth_for_span(os.span_m0());
            bits_m1 += header + 1.0 * (idx_bits + elem_w) + tile_len * bitwidth_for_span(os.span_m1());
            bits_m2 += header + 2.0 * (idx_bits + elem_w) + tile_len * bitwidth_for_span(os.span_m2());
            total_elems += tile_len;
        }
    }
}

void eval_1d_col_pfor(
    const uint8_t* mat,
    size_t rows,
    size_t cols,
    size_t slab_rows,
    size_t tile_len,
    uint32_t elem_w,
    double& bits_m0,
    double& bits_m1,
    double& bits_m2,
    uint64_t& total_elems) {
    if (slab_rows < tile_len) return;
    uint32_t idx_bits = bitwidth_for_span(static_cast<uint32_t>(tile_len - 1));
    double header = static_cast<double>(elem_w + 4);
    size_t step_slab = slab_rows;
    for (size_t s0 = 0; s0 < rows; s0 += step_slab) {
        size_t s_end = std::min(rows, s0 + step_slab);
        for (size_t r = s0; r + tile_len <= s_end; r += tile_len) {
            for (size_t c = 0; c < cols; ++c) {
                OrderStats3 os;
                for (size_t k = 0; k < tile_len; ++k) os.push(mat[(r + k) * cols + c]);
                bits_m0 += header + tile_len * bitwidth_for_span(os.span_m0());
                bits_m1 += header + 1.0 * (idx_bits + elem_w) + tile_len * bitwidth_for_span(os.span_m1());
                bits_m2 += header + 2.0 * (idx_bits + elem_w) + tile_len * bitwidth_for_span(os.span_m2());
                total_elems += tile_len;
            }
        }
    }
}

void eval_2d_pfor(
    const uint8_t* mat,
    size_t rows,
    size_t cols,
    size_t slab_rows,
    size_t tile_side,
    uint32_t elem_w,
    double& bits_m0,
    double& bits_m1,
    double& bits_m2,
    uint64_t& total_elems) {
    if (slab_rows < tile_side) return;
    size_t t_elems = tile_side * tile_side;
    uint32_t idx_bits = bitwidth_for_span(static_cast<uint32_t>(t_elems - 1));
    double header = static_cast<double>(elem_w + 4);
    size_t step_slab = slab_rows;
    for (size_t s0 = 0; s0 < rows; s0 += step_slab) {
        size_t s_end = std::min(rows, s0 + step_slab);
        for (size_t r = s0; r + tile_side <= s_end; r += tile_side) {
            for (size_t c = 0; c + tile_side <= cols; c += tile_side) {
                OrderStats3 os;
                for (size_t dr = 0; dr < tile_side; ++dr) {
                    const uint8_t* rp = mat + (r + dr) * cols + c;
                    for (size_t dc = 0; dc < tile_side; ++dc) os.push(rp[dc]);
                }
                bits_m0 += header + t_elems * bitwidth_for_span(os.span_m0());
                bits_m1 += header + 1.0 * (idx_bits + elem_w) + t_elems * bitwidth_for_span(os.span_m1());
                bits_m2 += header + 2.0 * (idx_bits + elem_w) + t_elems * bitwidth_for_span(os.span_m2());
                total_elems += t_elems;
            }
        }
    }
}

}  // namespace

P4SpatialResult run_probe_p4(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads,
    bool evict_pages) {
    P4SpatialResult out{};
    if (tensors.empty()) return out;

    uint32_t orig_W = logical_bit_width(tensors[0].dtype);
    uint32_t plane_W = (orig_W <= 4) ? orig_W : 8;

    size_t n_workers = (num_threads == 0) ? default_hardware_threads() : num_threads;
    n_workers = std::min<size_t>(std::max<size_t>(1, n_workers), std::min<size_t>(tensors.size(), 128));
    std::vector<P4WorkerAccum> workers(n_workers);

    parallel_for(tensors.size(), n_workers, [&](size_t idx, size_t wid) {
        const auto& td = tensors[idx];
        auto& acc = workers[wid];
        const size_t row_cap = orig_W <= 4 ? 256 : (orig_W == 8 ? 4096 : 1024);
        const size_t elems = std::min<size_t>(2ULL * 1024 * 1024, static_cast<size_t>(row_cap * std::max<uint64_t>(1, td.cols)));
        const size_t cap_bytes = std::max<size_t>(1, (elems * orig_W + 7) / 8);
        const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>((td.cols * orig_W) / 8));
        // Sample <= 16 contiguous multi-row slabs (at least 32 rows each when possible) to preserve 2D vertical locality.
        const size_t slab_align = (row_bytes * 32 <= cap_bytes) ? (row_bytes * 32) : std::min(row_bytes, cap_bytes);
        TensorSample view(td, cap_bytes, std::max<size_t>(1, slab_align), 16);
        const auto available = logical_element_count(view.size(), td.dtype);
        if (!available) {
            if (evict_pages) view.evict_pages();
            return;
        }

        std::vector<uint8_t> mat;
        size_t rows = 0, cols = 0;
        extract_2d_u8_plane(view.data(), view.size(), td.dtype, std::min(td.cols, available), mat, rows, cols);
        if (rows > 0 && cols > 0 && orig_W >= 16) {
            size_t n_el = rows * cols;
            size_t elem_b = orig_W / 8;
            const uint8_t* raw_p = view.data();
            for (size_t i = 0; i < n_el; ++i) {
                for (size_t bp = 0; bp + 1 < elem_b; ++bp) {
                    acc.tail_lo_hists[bp][raw_p[elem_b * i + bp]]++;
                }
            }
        }
        size_t slab_rows = rows;
        if (view.is_sampled() && cols > 0) {
            size_t elems_per_run = logical_element_count(view.run_bytes(), td.dtype);
            slab_rows = elems_per_run / cols;  // 0 if < 1 full row per sampled run
        }
        if (evict_pages) view.evict_pages();
        if (rows == 0 || cols == 0) return;

        acc.elems += rows * cols;
        std::vector<uint8_t> row_modes(rows, 0);
        std::vector<uint8_t> col_modes(cols, 0);

        uint32_t counts[256];
        for (size_t r = 0; r < rows; ++r) {
            std::memset(counts, 0, sizeof(counts));
            const uint8_t* rp = mat.data() + r * cols;
            for (size_t c = 0; c < cols; ++c) {
                uint8_t v = rp[c];
                acc.raw_hist[v]++;
                counts[v]++;
            }
            row_modes[r] = exact_mode_u8(counts);
        }

        for (size_t c = 0; c < cols; ++c) {
            std::memset(counts, 0, sizeof(counts));
            for (size_t r = 0; r < rows; ++r) {
                counts[mat[r * cols + c]]++;
            }
            col_modes[c] = exact_mode_u8(counts);
        }

        std::vector<uint8_t> r1_col_modes(cols, 0);
        for (size_t c = 0; c < cols; ++c) {
            std::memset(counts, 0, sizeof(counts));
            for (size_t r = 0; r < rows; ++r) {
                uint8_t res = static_cast<uint8_t>(mat[r * cols + c] - row_modes[r]);
                counts[res]++;
            }
            r1_col_modes[c] = exact_mode_u8(counts);
        }

        uint8_t mask = (plane_W == 2) ? 0x03 : ((plane_W == 4) ? 0x0F : 0xFF);
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* rp = mat.data() + r * cols;
            uint8_t rm = row_modes[r];
            bool has_above_neighbor = (r > 0) && (slab_rows > 1) && ((r % slab_rows) != 0);
            for (size_t c = 0; c < cols; ++c) {
                uint8_t v = rp[c];
                acc.row_res_hist[static_cast<uint8_t>(v - rm) & mask]++;
                acc.col_res_hist[static_cast<uint8_t>(v - col_modes[c]) & mask]++;
                acc.r1_res_hist[static_cast<uint8_t>(v - rm - r1_col_modes[c]) & mask]++;

                if (c > 0) {
                    int8_t d = wrapped_delta(v, rp[c - 1], plane_W);
                    acc.row_dz_hist[zigzag_i8(d)]++;
                    if (d == 0) acc.row_zero_deltas++;
                    acc.row_xor_bits += static_cast<uint64_t>(std::popcount(static_cast<uint8_t>((v ^ rp[c - 1]) & mask)));
                    acc.row_delta_elems++;
                }
                if (has_above_neighbor) {
                    uint8_t prev = mat[(r - 1) * cols + c];
                    int8_t d = wrapped_delta(v, prev, plane_W);
                    acc.col_dz_hist[zigzag_i8(d)]++;
                    if (d == 0) acc.col_zero_deltas++;
                    acc.col_xor_bits += static_cast<uint64_t>(std::popcount(static_cast<uint8_t>((v ^ prev) & mask)));
                    acc.col_delta_elems++;
                }
            }
        }

        eval_1d_row_pfor(mat.data(), rows, cols, 32, plane_W,
                         acc.pfor_bits_m0[0], acc.pfor_bits_m1[0], acc.pfor_bits_m2[0], acc.pfor_elems[0]);
        eval_1d_row_pfor(mat.data(), rows, cols, 128, plane_W,
                         acc.pfor_bits_m0[1], acc.pfor_bits_m1[1], acc.pfor_bits_m2[1], acc.pfor_elems[1]);
        eval_1d_col_pfor(mat.data(), rows, cols, slab_rows, 32, plane_W,
                         acc.pfor_bits_m0[2], acc.pfor_bits_m1[2], acc.pfor_bits_m2[2], acc.pfor_elems[2]);
        eval_2d_pfor(mat.data(), rows, cols, slab_rows, 16, plane_W,
                     acc.pfor_bits_m0[3], acc.pfor_bits_m1[3], acc.pfor_bits_m2[3], acc.pfor_elems[3]);
    });

    uint64_t tot_elems = 0;
    uint64_t g_raw[256] = {0}, g_row[256] = {0}, g_col[256] = {0}, g_r1[256] = {0};
    uint64_t g_rdz[256] = {0}, g_cdz[256] = {0};
    std::array<std::array<uint64_t, 256>, 7> g_lo{};
    uint64_t r_de = 0, c_de = 0, r_zd = 0, c_zd = 0, r_xb = 0, c_xb = 0;
    double pf_m0[4] = {0}, pf_m1[4] = {0}, pf_m2[4] = {0};
    uint64_t pf_el[4] = {0};

    for (const auto& acc : workers) {
        tot_elems += acc.elems;
        r_de += acc.row_delta_elems;
        c_de += acc.col_delta_elems;
        r_zd += acc.row_zero_deltas;
        c_zd += acc.col_zero_deltas;
        r_xb += acc.row_xor_bits;
        c_xb += acc.col_xor_bits;
        for (size_t b = 0; b < 256; ++b) {
            g_raw[b] += acc.raw_hist[b];
            g_row[b] += acc.row_res_hist[b];
            g_col[b] += acc.col_res_hist[b];
            g_r1[b] += acc.r1_res_hist[b];
            g_rdz[b] += acc.row_dz_hist[b];
            g_cdz[b] += acc.col_dz_hist[b];
            for (size_t bp = 0; bp < 7; ++bp) {
                g_lo[bp][b] += acc.tail_lo_hists[bp][b];
            }
        }
        for (int k = 0; k < 4; ++k) {
            pf_m0[k] += acc.pfor_bits_m0[k];
            pf_m1[k] += acc.pfor_bits_m1[k];
            pf_m2[k] += acc.pfor_bits_m2[k];
            pf_el[k] += acc.pfor_elems[k];
        }
    }

    // Account for untouched lower byte planes when orig_W > 8 so all bpw figures are full-element bpw
    double tail_h0_bpw = 0.0;
    double tail_raw_bits = 0.0;
    if (orig_W >= 16) {
        size_t n_tail_bytes = (orig_W / 8) - 1;
        for (size_t bp = 0; bp < n_tail_bytes; ++bp) {
            tail_h0_bpw += entropy_256(g_lo[bp].data(), tot_elems);
        }
        tail_raw_bits = static_cast<double>(n_tail_bytes * 8);
    }

    out.raw_h0_bpw = tail_h0_bpw + entropy_256(g_raw, tot_elems);
    out.sub_row_mode_h0_bpw = tail_h0_bpw + entropy_256(g_row, tot_elems);
    out.sub_col_mode_h0_bpw = tail_h0_bpw + entropy_256(g_col, tot_elems);
    out.sub_rank1_mode_h0_bpw = tail_h0_bpw + entropy_256(g_r1, tot_elems);
    out.row_delta_zigzag_h0_bpw = tail_h0_bpw + entropy_256(g_rdz, r_de);
    out.col_delta_zigzag_h0_bpw = tail_h0_bpw + entropy_256(g_cdz, c_de);
    out.row_zero_delta_rate = r_de ? static_cast<double>(r_zd) / static_cast<double>(r_de) : 0.0;
    out.col_zero_delta_rate = c_de ? static_cast<double>(c_zd) / static_cast<double>(c_de) : 0.0;
    out.row_xor_mean_hamming = r_de ? static_cast<double>(r_xb) / static_cast<double>(r_de) : 0.0;
    out.col_xor_mean_hamming = c_de ? static_cast<double>(c_xb) / static_cast<double>(c_de) : 0.0;

    const char* labels[4] = {"row_1x32", "row_1x128", "col_32x1", "tile_16x16"};
    for (int k = 0; k < 4; ++k) {
        if (pf_el[k] > 0) {
            double denom = static_cast<double>(pf_el[k]);
            out.tiled_pfor.push_back(PforTileStats{
                labels[k],
                tail_raw_bits + pf_m0[k] / denom,
                tail_raw_bits + pf_m1[k] / denom,
                tail_raw_bits + pf_m2[k] / denom,
            });
        }
    }
    return out;
}

}  // namespace wxray
