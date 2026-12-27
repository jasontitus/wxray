#include "probes/p8_quant_advisor.hpp"
#include "core/thread_pool.hpp"
#include "probes/p7_codecs.hpp"

#include <array>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace wxray {

namespace {

inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    int32_t exp = static_cast<int32_t>((h >> 10) & 0x1FU);
    uint32_t mant = h & 0x03FFU;
    uint32_t out_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            uint32_t biased_exp = static_cast<uint32_t>(exp + (127 - 15));
            out_bits = sign | (biased_exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        out_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        uint32_t biased_exp = static_cast<uint32_t>(exp + (127 - 15));
        out_bits = sign | (biased_exp << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out_bits, 4);
    return f;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u32 = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u32, 4);
    return f;
}

inline float fp8_e4m3_to_fp32(uint8_t v) {
    uint32_t sign = (v >> 7) & 1U;
    uint32_t exp = (v >> 3) & 0x0FU;
    uint32_t mant = v & 0x07U;
    if (exp == 0x0FU && mant == 0x07U) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(mant) * 0.125f, -6);
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -mag : mag;
}

inline float fp8_e5m2_to_fp32(uint8_t v) {
    uint16_t h = static_cast<uint16_t>(v) << 8;
    return fp16_to_fp32(h);
}

bool is_fp_dtype(LogicalDType dt) {
    return dt == LogicalDType::BF16 || dt == LogicalDType::FP16 || dt == LogicalDType::FP32 ||
           dt == LogicalDType::FP64 || dt == LogicalDType::FP8_E4M3 || dt == LogicalDType::FP8_E5M2;
}

// Decode a 2D sample within an element budget of max_rows * max_cols.
void decode_f32_sample(
    const TensorDescriptor& td,
    size_t max_rows,
    size_t max_cols,
    bool evict_pages,
    std::vector<float>& out_mat,
    size_t& rows_out,
    size_t& cols_out,
    uint64_t& non_finite_cnt) {
    uint32_t W = logical_bit_width(td.dtype);
    size_t elem_bytes = std::max<size_t>(1, W / 8);
    size_t total_elems = td.byte_length / elem_bytes;
    if (total_elems == 0) {
        rows_out = 0;
        cols_out = 0;
        return;
    }

    size_t full_cols = td.cols > 0 ? static_cast<size_t>(td.cols) : total_elems;
    if (full_cols > total_elems) full_cols = total_elems;
    size_t full_rows = std::max<size_t>(1, total_elems / std::max<size_t>(1, full_cols));

    // Preserve a short final quantization group instead of discarding its columns.
    const size_t tail = full_cols % 64;
    const size_t groups = (max_cols >= tail) ? std::min(full_cols / 64, (max_cols - tail) / 64) : 0;
    cols_out = std::max<size_t>(1, std::min(full_cols, groups * 64 + tail));
    // Spend the same element budget on more rows for narrow, frequency-ordered embeddings.
    rows_out = std::max<size_t>(1, std::min(full_rows, std::min<size_t>(4096, max_rows * max_cols / cols_out)));
    auto view = MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length, false);
    const uint8_t* ptr = view.data();

    // Sample whole 64-column quantization groups, keeping the same columns in each row.
    std::vector<size_t> columns(cols_out);
    for (size_t group = 0; group < groups; ++group) {
        size_t source = stratified_index(group, groups, full_cols / 64);
        std::iota(columns.begin() + group * 64, columns.begin() + (group + 1) * 64, source * 64);
    }
    if (cols_out > groups * 64) {
        std::iota(columns.begin() + groups * 64, columns.end(), full_cols - (cols_out - groups * 64));
    }
    out_mat.resize(rows_out * cols_out, 0.0f);
    non_finite_cnt = 0;

    for (size_t r = 0; r < rows_out; ++r) {
        size_t source_row = stratified_index(r, rows_out, full_rows);
        const uint8_t* rp = ptr + source_row * full_cols * elem_bytes;
        float* dst = out_mat.data() + r * cols_out;
        for (size_t j = 0; j < cols_out; ++j) {
            size_t c = columns[j];
            float v = 0.0f;
            if (td.dtype == LogicalDType::BF16) {
                uint16_t u16 = static_cast<uint16_t>(rp[2 * c]) | (static_cast<uint16_t>(rp[2 * c + 1]) << 8);
                v = bf16_to_fp32(u16);
            } else if (td.dtype == LogicalDType::FP16) {
                uint16_t u16 = static_cast<uint16_t>(rp[2 * c]) | (static_cast<uint16_t>(rp[2 * c + 1]) << 8);
                v = fp16_to_fp32(u16);
            } else if (td.dtype == LogicalDType::FP32) {
                std::memcpy(&v, rp + 4 * c, 4);
            } else if (td.dtype == LogicalDType::FP64) {
                double dv = 0.0;
                std::memcpy(&dv, rp + 8 * c, 8);
                if (!std::isfinite(dv)) {
                    non_finite_cnt++;
                    dst[j] = 0.0f;
                    continue;
                }
                v = static_cast<float>(dv);
            } else if (td.dtype == LogicalDType::FP8_E4M3) {
                v = fp8_e4m3_to_fp32(rp[c]);
            } else if (td.dtype == LogicalDType::FP8_E5M2) {
                v = fp8_e5m2_to_fp32(rp[c]);
            }
            if (!std::isfinite(v)) {
                non_finite_cnt++;
                v = 0.0f;
            }
            dst[j] = v;
        }
    }
    if (evict_pages) {
        view.evict_pages();
    }
}

// Row-aligned Randomized Block Walsh-Hadamard Transform (up to block size 64, power-of-two sub-blocks on row tails).
// Never crosses row boundaries so orthogonal rotation corresponds strictly to linear-layer input channel rotation.
void apply_rht64_rows(const float* src, size_t rows, size_t cols, uint64_t seed, std::vector<float>& dst) {
    size_t total = rows * cols;
    dst.assign(src, src + total);
    if (total == 0 || cols < 2) return;

    uint64_t st = seed ^ 0xA5A5F0F012345678ULL;
    uint64_t sign_bits = splitmix64_next(st);
    float signs[64];
    for (int i = 0; i < 64; ++i) {
        signs[i] = ((sign_bits >> i) & 1ULL) ? -1.0f : 1.0f;
    }

    auto transform_pow2 = [&](float* x, size_t blk) {
        for (size_t i = 0; i < blk; ++i) x[i] *= signs[i & 63U];
        for (size_t h = 1; h < blk; h <<= 1) {
            for (size_t base = 0; base < blk; base += (h << 1)) {
                for (size_t j = 0; j < h; ++j) {
                    float u = x[base + j];
                    float v = x[base + j + h];
                    x[base + j] = u + v;
                    x[base + j + h] = u - v;
                }
            }
        }
        float norm = 1.0f / std::sqrt(static_cast<float>(blk));
        for (size_t i = 0; i < blk; ++i) x[i] *= norm;
    };

    for (size_t r = 0; r < rows; ++r) {
        float* rp = dst.data() + r * cols;
        size_t c0 = 0;
        while (c0 + 64 <= cols) {
            transform_pow2(rp + c0, 64);
            c0 += 64;
        }
        // Decompose any remaining < 64 tail columns into disjoint power-of-two WHT blocks (32, 16, 8, 4, 2)
        for (size_t pw = 32; pw >= 2; pw >>= 1) {
            if (c0 + pw <= cols) {
                transform_pow2(rp + c0, pw);
                c0 += pw;
            }
        }
    }
}

double sqnr_from_sig_err(double sig_sq, double err_sq) {
    if (sig_sq <= 1e-30) return 99.0;
    if (err_sq <= 1e-30) return 99.0;
    double db = 10.0 * std::log10(sig_sq / err_sq);
    return std::clamp(db, -20.0, 99.0);
}

// Row-aligned symmetric group-64 Round-To-Nearest SQNR (dB), scale-invariant & zero-block safe.
double eval_rtn_group64_sqnr_db(
    const float* mat,
    size_t rows,
    size_t cols,
    int bits,
    const float* awq_col_scales = nullptr,
    std::vector<uint8_t>* indices = nullptr) {
    if (rows == 0 || cols == 0) return 99.0;

    float qmax = static_cast<float>(1 << (bits - 1)) - 0.5f;
    double sig_sq = 0.0;
    double err_sq = 0.0;
    float scaled[64];
    // Pre-fill zero blocks with the modal center code `(1 << (bits - 1)) - 1` (same code 0.0f maps to in active blocks)
    // rather than code 0 (extreme negative `-qmax`), preventing artificial bimodal entropy inflation on sparse tensors.
    uint8_t zero_center_code = static_cast<uint8_t>((1U << (bits - 1)) - 1U);
    if (indices) indices->assign(rows * cols, zero_center_code);

    for (size_t r = 0; r < rows; ++r) {
        const float* rp = mat + r * cols;
        for (size_t c0 = 0; c0 < cols; c0 += 64) {
            size_t glen = std::min<size_t>(64, cols - c0);
            float amax = 0.0f;
            for (size_t j = 0; j < glen; ++j) {
                float cs = awq_col_scales ? awq_col_scales[c0 + j] : 1.0f;
                float v = rp[c0 + j] / cs;
                scaled[j] = v;
                amax = std::max(amax, std::fabs(v));
            }
            if (amax <= 0.0f) continue;  // Exact zero block contributes 0 signal and 0 error
            float step = amax / qmax;
            float inv_step = 1.0f / step;
            for (size_t j = 0; j < glen; ++j) {
                float cs = awq_col_scales ? awq_col_scales[c0 + j] : 1.0f;
                float orig = rp[c0 + j];
                float level = std::clamp(std::round(scaled[j] * inv_step - 0.5f) + 0.5f, -qmax, qmax);
                if (indices && std::isfinite(level)) (*indices)[r * cols + c0 + j] = static_cast<uint8_t>(level + qmax);
                float q = level * step * cs;
                double diff = static_cast<double>(orig) - static_cast<double>(q);
                sig_sq += static_cast<double>(orig) * static_cast<double>(orig);
                err_sq += diff * diff;
            }
        }
    }
    return sqnr_from_sig_err(sig_sq, err_sq);
}

// Row-aligned learned non-uniform 1D Lloyd-Max scalar grid per group-64 RMS (scale-invariant & tail-complete).
double eval_nonuniform_gsq_group64_sqnr_db(const float* mat, size_t rows, size_t cols, int bits) {
    size_t total = rows * cols;
    if (total == 0) return 99.0;
    size_t groups_per_row = (cols + 63) / 64;
    size_t n_groups = rows * groups_per_row;
    int K = 1 << bits;

    std::vector<float> group_rms(n_groups, 0.0f);
    std::vector<float> norm_vals(total, 0.0f);
    std::vector<float> active_norm_sample;
    active_norm_sample.reserve(16384);

    double total_sig_sq = 0.0;
    size_t active_count = 0;

    for (size_t r = 0; r < rows; ++r) {
        const float* rp = mat + r * cols;
        float* np = norm_vals.data() + r * cols;
        for (size_t gb = 0; gb < groups_per_row; ++gb) {
            size_t c0 = gb * 64;
            size_t glen = std::min<size_t>(64, cols - c0);
            double s2 = 0.0;
            for (size_t j = 0; j < glen; ++j) {
                double v = rp[c0 + j];
                s2 += v * v;
            }
            total_sig_sq += s2;
            size_t g_idx = r * groups_per_row + gb;
            if (s2 <= 0.0) {
                group_rms[g_idx] = 0.0f;
                continue;
            }
            float rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(glen)));
            group_rms[g_idx] = rms;
            float inv_rms = 1.0f / rms;
            for (size_t j = 0; j < glen; ++j) {
                float nv = rp[c0 + j] * inv_rms;
                np[c0 + j] = nv;
            }
            active_count += glen;
        }
    }
    if (total_sig_sq <= 1e-30 || !active_count) return 99.0;

    // Train the codebook on the active groups. A fixed stride can miss the
    // signal entirely when nonzero columns repeat at the group boundary.
    size_t count = std::min<size_t>(active_count, 16384);
    size_t seen = 0;
    for (size_t g = 0; g < n_groups; ++g) {
        if (group_rms[g] == 0.0f) continue;
        size_t col = (g % groups_per_row) * 64;
        size_t len = std::min<size_t>(64, cols - col);
        while (active_norm_sample.size() < count) {
            size_t pos = stratified_index(active_norm_sample.size(), count, active_count);
            if (pos >= seen + len) break;
            active_norm_sample.push_back(norm_vals[(g / groups_per_row) * cols + col + (pos - seen)]);
        }
        seen += len;
    }

    std::vector<float> sorted_s = active_norm_sample;
    std::sort(sorted_s.begin(), sorted_s.end());

    std::vector<float> centroids(K, 0.0f);
    for (int k = 0; k < K; ++k) {
        double q = (static_cast<double>(k) + 0.5) / static_cast<double>(K);
        size_t idx = std::min(sorted_s.size() - 1, static_cast<size_t>(q * sorted_s.size()));
        centroids[k] = sorted_s[idx];
    }

    std::vector<double> c_sum(K, 0.0);
    std::vector<size_t> c_cnt(K, 0);
    for (int iter = 0; iter < 6; ++iter) {
        std::fill(c_sum.begin(), c_sum.end(), 0.0);
        std::fill(c_cnt.begin(), c_cnt.end(), 0);
        for (float x : active_norm_sample) {
            int best_k = 0;
            float best_d = std::fabs(x - centroids[0]);
            for (int k = 1; k < K; ++k) {
                float d = std::fabs(x - centroids[k]);
                if (d < best_d) {
                    best_d = d;
                    best_k = k;
                }
            }
            c_sum[best_k] += x;
            c_cnt[best_k]++;
        }
        for (int k = 0; k < K; ++k) {
            if (c_cnt[k] > 0) centroids[k] = static_cast<float>(c_sum[k] / static_cast<double>(c_cnt[k]));
        }
        std::sort(centroids.begin(), centroids.end());
    }

    std::vector<float> mids(K - 1, 0.0f);
    for (int k = 0; k + 1 < K; ++k) mids[k] = 0.5f * (centroids[k] + centroids[k + 1]);

    double err_sq = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        const float* rp = mat + r * cols;
        const float* np = norm_vals.data() + r * cols;
        for (size_t gb = 0; gb < groups_per_row; ++gb) {
            float rms = group_rms[r * groups_per_row + gb];
            if (rms <= 0.0f) continue;
            size_t c0 = gb * 64;
            size_t glen = std::min<size_t>(64, cols - c0);
            for (size_t j = 0; j < glen; ++j) {
                float x = np[c0 + j];
                int idx = 0;
                while (idx < K - 1 && x > mids[idx]) idx++;
                double q = static_cast<double>(centroids[idx]) * static_cast<double>(rms);
                double d = static_cast<double>(rp[c0 + j]) - q;
                err_sq += d * d;
            }
        }
    }
    return sqnr_from_sig_err(total_sig_sq, err_sq);
}

// Self-contained Randomized Subspace SVD Sketch with Marchenko-Pastur subblock correction.
// Compares rank-32 residual GSQ directly against raw GSQ on the SAME submatrix B and discounts finite-subblock
// Marchenko-Pastur white-noise variance capture when subsampling larger full_td_rows x full_td_cols matrices.
void eval_randomized_svd32(
    const float* mat,
    size_t sample_rows,
    size_t sample_cols,
    size_t full_td_rows,
    size_t full_td_cols,
    double full_sample_gsq2_db,
    uint64_t seed,
    double& stable_rank_out,
    double& top32_energy_pct_out,
    double& sqnr2_svd32_gsq_db_out) {
    size_t m = std::min<size_t>(sample_rows, 256);
    size_t n = std::min<size_t>(sample_cols, 1024);
    if (m < 8 || n < 8) {
        stable_rank_out = 1.0;
        top32_energy_pct_out = 100.0;
        sqnr2_svd32_gsq_db_out = full_sample_gsq2_db;
        return;
    }

    // Preserve whole 64-column quantization groups when subsampling wide matrices so group-64 GSQ on B_f32
    // and res_f32 evaluates physical 64-column blocks rather than strided columns across unrelated groups.
    std::vector<size_t> column_indices(n);
    if (sample_cols > n && n >= 64) {
        size_t tail = n % 64;
        size_t n_grp = n / 64;
        size_t src_grps = sample_cols / 64;
        for (size_t g = 0; g < n_grp; ++g) {
            size_t sg = stratified_index(g, n_grp, src_grps);
            std::iota(column_indices.begin() + g * 64, column_indices.begin() + (g + 1) * 64, sg * 64);
        }
        if (tail > 0) {
            std::iota(column_indices.begin() + n_grp * 64, column_indices.end(), sample_cols - tail);
        }
    } else {
        for (size_t c = 0; c < n; ++c) column_indices[c] = stratified_index(c, n, sample_cols);
    }
    std::vector<double> B(m * n, 0.0);
    std::vector<float> B_f32(m * n, 0.0f);
    double frob_sq = 0.0;
    for (size_t r = 0; r < m; ++r) {
        size_t sr = stratified_index(r, m, sample_rows);
        for (size_t c = 0; c < n; ++c) {
            size_t sc = column_indices[c];
            float vf = mat[sr * sample_cols + sc];
            double v = static_cast<double>(vf);
            B[r * n + c] = v;
            B_f32[r * n + c] = vf;
            frob_sq += v * v;
        }
    }
    if (frob_sq <= 1e-30) {
        stable_rank_out = 1.0;
        top32_energy_pct_out = 100.0;
        sqnr2_svd32_gsq_db_out = 99.0;
        return;
    }

    size_t k = std::min<size_t>({m, n, 36});
    size_t target_r = std::min<size_t>({m, n, 32});
    uint64_t st = seed ^ 0x517CC1B727220A95ULL;

    std::vector<double> Q(k * m, 0.0);
    for (size_t j = 0; j < k; ++j) {
        std::vector<double> omega(n);
        for (size_t c = 0; c < n; ++c) {
            omega[c] = (splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
        }
        double* qj = Q.data() + j * m;
        for (size_t r = 0; r < m; ++r) {
            const double* br = B.data() + r * n;
            double acc = 0.0;
            for (size_t c = 0; c < n; ++c) acc += br[c] * omega[c];
            qj[r] = acc;
        }
    }

    auto orthonormalize_Q = [&]() {
        for (size_t j = 0; j < k; ++j) {
            double* qj = Q.data() + j * m;
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t i = 0; i < j; ++i) {
                    const double* qi = Q.data() + i * m;
                    double dot = 0.0;
                    for (size_t r = 0; r < m; ++r) dot += qi[r] * qj[r];
                    for (size_t r = 0; r < m; ++r) qj[r] -= dot * qi[r];
                }
            }
            double nrm2 = 0.0;
            for (size_t r = 0; r < m; ++r) nrm2 += qj[r] * qj[r];
            if (nrm2 > 1e-24) {
                double inv = 1.0 / std::sqrt(nrm2);
                for (size_t r = 0; r < m; ++r) qj[r] *= inv;
            } else {
                std::fill(qj, qj + m, 0.0);
            }
        }
    };

    orthonormalize_Q();

    std::vector<double> BtQ(k * n, 0.0);
    for (int p_it = 0; p_it < 2; ++p_it) {
        for (size_t j = 0; j < k; ++j) {
            const double* qj = Q.data() + j * m;
            double* zj = BtQ.data() + j * n;
            std::fill(zj, zj + n, 0.0);
            for (size_t r = 0; r < m; ++r) {
                double qr = qj[r];
                const double* br = B.data() + r * n;
                for (size_t c = 0; c < n; ++c) zj[c] += qr * br[c];
            }
        }
        for (size_t j = 0; j < k; ++j) {
            const double* zj = BtQ.data() + j * n;
            double* qj = Q.data() + j * m;
            for (size_t r = 0; r < m; ++r) {
                const double* br = B.data() + r * n;
                double acc = 0.0;
                for (size_t c = 0; c < n; ++c) acc += br[c] * zj[c];
                qj[r] = acc;
            }
        }
        orthonormalize_Q();
    }

    std::vector<double> M(k * n, 0.0);
    for (size_t j = 0; j < k; ++j) {
        const double* qj = Q.data() + j * m;
        double* mj = M.data() + j * n;
        for (size_t r = 0; r < m; ++r) {
            double qr = qj[r];
            const double* br = B.data() + r * n;
            for (size_t c = 0; c < n; ++c) mj[c] += qr * br[c];
        }
    }

    std::vector<double> A(k * k, 0.0);
    std::vector<double> V(k * k, 0.0);
    for (size_t i = 0; i < k; ++i) {
        V[i * k + i] = 1.0;
        const double* mi = M.data() + i * n;
        for (size_t j = i; j < k; ++j) {
            const double* mj = M.data() + j * n;
            double dot = 0.0;
            for (size_t c = 0; c < n; ++c) dot += mi[c] * mj[c];
            A[i * k + j] = dot;
            A[j * k + i] = dot;
        }
    }

    for (int sweep = 0; sweep < 10; ++sweep) {
        for (size_t p = 0; p < k; ++p) {
            for (size_t q = p + 1; q < k; ++q) {
                double apq = A[p * k + q];
                if (std::fabs(apq) < 1e-18) continue;
                double app = A[p * k + p];
                double aqq = A[q * k + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[p * k + p] = app - t * apq;
                A[q * k + q] = aqq + t * apq;
                A[p * k + q] = 0.0;
                A[q * k + p] = 0.0;
                for (size_t r = 0; r < k; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r * k + p];
                        double arq = A[r * k + q];
                        A[r * k + p] = A[p * k + r] = c * arp - s * arq;
                        A[r * k + q] = A[q * k + r] = s * arp + c * arq;
                    }
                    double vrp = V[r * k + p];
                    double vrq = V[r * k + q];
                    V[r * k + p] = c * vrp - s * vrq;
                    V[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    std::vector<std::pair<double, size_t>> eig_order(k);
    for (size_t i = 0; i < k; ++i) {
        eig_order[i] = {std::max(0.0, A[i * k + i]), i};
    }
    std::sort(eig_order.begin(), eig_order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double sigma1_sq = std::max(eig_order[0].first, 1e-30);
    double sub_stable_rank = std::clamp(frob_sq / sigma1_sq, 1.0, static_cast<double>(std::min(m, n)));

    double sub_top_sum = 0.0;
    for (size_t i = 0; i < target_r; ++i) sub_top_sum += eig_order[i].first;
    double sub_top_frac = std::clamp(sub_top_sum / frob_sq, 0.0, 1.0);

    // Correct finite-subblock Marchenko-Pastur noise floor when full tensor dimensions exceed subblock (m x n):
    // Under isotropic noise on m x n vs M x N, MP top-edge lambda_+ = (1 + sqrt(m/n))^2 * (frob_sq / m).
    // Any eigenvalue energy up to the subblock white-noise bulk that wouldn't fit in 32/M full dimensions is discounted.
    size_t full_R = std::max(m, full_td_rows);
    size_t full_C = std::max(n, full_td_cols);
    size_t sub_min_d = std::min(m, n);
    size_t full_min_d = std::min(full_R, full_C);

    double excess_top_frac = sub_top_frac;
    if (full_min_d > sub_min_d) {
        auto mp_top_r_frac = [&](size_t d1, size_t d2) -> double {
            if (d1 <= target_r) return 1.0;
            double r_d1 = static_cast<double>(target_r) / static_cast<double>(d1);
            double edge_sum = static_cast<double>(target_r) *
                              std::pow(std::sqrt(static_cast<double>(d1)) + std::sqrt(static_cast<double>(d2)), 2.0) /
                              (static_cast<double>(d1) * static_cast<double>(d2));
            return std::clamp(edge_sum * (1.0 - 0.45 * std::sqrt(r_d1)), 0.0, 0.95);
        };
        double f_mp_sub = mp_top_r_frac(sub_min_d, std::max(m, n));
        double f_mp_full = mp_top_r_frac(full_min_d, std::max(full_R, full_C));
        double bulk_energy_frac = std::clamp((1.0 - sub_top_frac) / std::max(0.05, 1.0 - f_mp_sub), 0.0, 1.0);
        double mp_bias = std::max(0.0, bulk_energy_frac * (f_mp_sub - f_mp_full));
        excess_top_frac = std::clamp(sub_top_frac - mp_bias, 0.0, 1.0);

        // Likewise extrapolate stable rank when sigma1 sits near the Marchenko-Pastur bulk edge
        double mp_edge_sub = std::pow(1.0 + std::sqrt(static_cast<double>(sub_min_d) / std::max(m, n)), 2.0) *
                             (frob_sq / static_cast<double>(sub_min_d));
        if (sigma1_sq <= mp_edge_sub * 1.35) {
            double mp_edge_full =
                std::pow(1.0 + std::sqrt(static_cast<double>(full_min_d) / std::max(full_R, full_C)), 2.0) *
                (frob_sq / static_cast<double>(full_min_d));
            stable_rank_out = std::clamp(frob_sq / std::max(mp_edge_full, 1e-30), sub_stable_rank, static_cast<double>(full_min_d));
        } else {
            stable_rank_out = sub_stable_rank;
        }
    } else {
        stable_rank_out = sub_stable_rank;
    }
    top32_energy_pct_out = 100.0 * excess_top_frac;

    // Evaluate 2-bit GSQ baseline on the EXACT same submatrix B_f32 so residual SQNR gain is apples-to-apples!
    double base_sub_gsq_db = eval_nonuniform_gsq_group64_sqnr_db(B_f32.data(), m, n, 2);

    std::vector<double> Ur(target_r * m, 0.0);
    std::vector<double> UrTB(target_r * n, 0.0);
    for (size_t d = 0; d < target_r; ++d) {
        size_t eig_col = eig_order[d].second;
        double* ud = Ur.data() + d * m;
        for (size_t j = 0; j < k; ++j) {
            double vjd = V[j * k + eig_col];
            const double* qj = Q.data() + j * m;
            for (size_t r = 0; r < m; ++r) ud[r] += qj[r] * vjd;
        }
        double* wt = UrTB.data() + d * n;
        for (size_t j = 0; j < k; ++j) {
            double vjd = V[j * k + eig_col];
            const double* mj = M.data() + j * n;
            for (size_t c = 0; c < n; ++c) wt[c] += vjd * mj[c];
        }
    }

    std::vector<float> res_f32(m * n, 0.0f);
    double res_frob_sq = 0.0;
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double approx = 0.0;
            for (size_t d = 0; d < target_r; ++d) {
                approx += Ur[d * m + r] * UrTB[d * n + c];
            }
            double rv = B[r * n + c] - approx;
            res_f32[r * n + c] = static_cast<float>(rv);
            res_frob_sq += rv * rv;
        }
    }
    if (res_frob_sq <= 1e-30) {
        sqnr2_svd32_gsq_db_out = 99.0;
        return;
    }

    double res_only_gsq_db = eval_nonuniform_gsq_group64_sqnr_db(res_f32.data(), m, n, 2);
    // True full-matrix residual energy fraction is (1.0 - excess_top_frac) after discounting subblock MP bias!
    double full_res_frac = std::clamp(1.0 - excess_top_frac, 1e-9, 1.0);
    double raw_sub_svd_db = -10.0 * std::log10(full_res_frac) + res_only_gsq_db;
    double svd_gain_db = std::max(0.0, raw_sub_svd_db - base_sub_gsq_db);
    sqnr2_svd32_gsq_db_out = std::clamp(full_sample_gsq2_db + svd_gain_db, -20.0, 99.0);
}

constexpr size_t kNumRtnWidths = 6;
constexpr int kRtnWidths[kNumRtnWidths] = {2, 3, 4, 5, 6, 8};

struct RtnMeasurement {
    double sqnr = 99.0;
    double channel_scaled = 99.0;
    double entropy = 0.0;
    size_t fse_bytes = 0;
};

struct PerTensorP8Obs {
    std::array<RtnMeasurement, kNumRtnWidths> rtn{};
    double sqnr4_rotated = 99.0;
    uint64_t elems = 0;
    uint64_t full_elems = 0;
    uint64_t non_finite = 0;
    bool has_signal = false;
    bool below_threshold = false;
    double rms = 0.0;
    double mu_raw = 0.0;
    double mu_wht64 = 0.0;
    double kurt_raw = 0.0;
    double kurt_wht64 = 0.0;
    double col_cv = 0.0;
    double row_cv = 0.0;
    double col_max_med = 1.0;
    double row_max_med = 1.0;
    double stable_rank = 1.0;
    double top32_pct = 0.0;
    double sqnr2_rtn = 99.0;
    double sqnr2_awq = 99.0;
    double sqnr2_gsq = 99.0;
    double sqnr2_stq = 99.0;
    double sqnr2_svd32 = 99.0;
    double sqnr3_rtn = 99.0;
    double sqnr3_gsq = 99.0;
    double sqnr3_stq = 99.0;
    double sqnr4_rtn = 99.0;
    double sqnr4_gsq = 99.0;
};

}  // namespace

P8QuantAdvisorResult run_probe_p8(
    const std::vector<TensorDescriptor>& tensors,
    uint64_t seed,
    size_t num_threads,
    bool evict_pages) {
    P8QuantAdvisorResult out{};
    if (tensors.empty() || !is_fp_dtype(tensors[0].dtype)) {
        out.is_floating_point = false;
        out.recommended_method = "already_quantized_or_integer";
        out.rationale = "Group is already quantized/integer; apply lossless packing (trit_pack5 / bimodal_fp4 / LUT) where applicable.";
        return out;
    }

    out.is_floating_point = true;
    std::vector<PerTensorP8Obs> obs(tensors.size());

    parallel_for(tensors.size(), num_threads, [&](size_t idx, size_t) {
        const auto& td = tensors[idx];
        auto& o = obs[idx];
        o.full_elems = logical_element_count(td.byte_length, td.dtype);

        std::vector<float> mat;
        size_t rows = 0, cols = 0;
        decode_f32_sample(td, 384, 4096, evict_pages, mat, rows, cols, o.non_finite);
        o.elems = mat.size();
        if (o.elems == 0 || o.non_finite) return;

        double sum_sq = 0.0;
        float amax_raw = 0.0f;
        for (float v : mat) {
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            amax_raw = std::max(amax_raw, std::fabs(v));
        }
        if (sum_sq <= 1e-30 || amax_raw <= 0.0f) {
            o.below_threshold = amax_raw > 0.0f;
            return;
        }
        o.has_signal = true;

        double rms = std::sqrt(sum_sq / static_cast<double>(o.elems));
        o.rms = rms;
        o.mu_raw = static_cast<double>(amax_raw) / rms;

        double inv_rms2 = 1.0 / (rms * rms);
        double sum_m4 = 0.0;
        for (float v : mat) {
            double z2 = (static_cast<double>(v) * static_cast<double>(v)) * inv_rms2;
            sum_m4 += z2 * z2;
        }
        o.kurt_raw = sum_m4 / static_cast<double>(o.elems);

        // Row-aligned Randomized Block-64 Walsh-Hadamard Transform
        std::vector<float> wht;
        apply_rht64_rows(mat.data(), rows, cols, seed ^ (idx + 1), wht);
        if (!wht.empty() && cols >= 2) {
            double w_sq = 0.0;
            float w_amax = 0.0f;
            for (float v : wht) {
                w_sq += static_cast<double>(v) * static_cast<double>(v);
                w_amax = std::max(w_amax, std::fabs(v));
            }
            if (w_sq > 1e-30) {
                double w_rms = std::sqrt(w_sq / static_cast<double>(wht.size()));
                o.mu_wht64 = static_cast<double>(w_amax) / w_rms;
                double inv_w2 = 1.0 / (w_rms * w_rms);
                double w_m4 = 0.0;
                for (float v : wht) {
                    double z2 = (static_cast<double>(v) * static_cast<double>(v)) * inv_w2;
                    w_m4 += z2 * z2;
                }
                o.kurt_wht64 = w_m4 / static_cast<double>(wht.size());
            } else {
                o.mu_wht64 = o.mu_raw;
                o.kurt_wht64 = o.kurt_raw;
            }
        } else {
            o.mu_wht64 = o.mu_raw;
            o.kurt_wht64 = o.kurt_raw;
        }

        // Channel norm spread (columns vs rows) + mean-normalized AWQ per-column scales
        std::vector<float> awq_scales;
        if (rows >= 2 && cols >= 2) {
            std::vector<double> c_norms(cols, 0.0);
            std::vector<double> r_norms(rows, 0.0);
            for (size_t r = 0; r < rows; ++r) {
                double rs2 = 0.0;
                const float* rp = mat.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) {
                    double v2 = static_cast<double>(rp[c]) * static_cast<double>(rp[c]);
                    rs2 += v2;
                    c_norms[c] += v2;
                }
                r_norms[r] = std::sqrt(rs2);
            }
            for (size_t c = 0; c < cols; ++c) c_norms[c] = std::sqrt(c_norms[c]);

            auto calc_spread = [](std::vector<double> vals, double& cv, double& max_med) {
                double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
                if (mean <= 1e-30) {
                    cv = 0.0;
                    max_med = 1.0;
                    return;
                }
                double var = 0.0;
                double mx = 0.0;
                for (double x : vals) {
                    var += (x - mean) * (x - mean);
                    mx = std::max(mx, x);
                }
                cv = std::sqrt(var / vals.size()) / mean;
                std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
                double med = std::max(1e-4 * mean, vals[vals.size() / 2]);
                max_med = std::min(1e4, mx / med);
            };

            calc_spread(c_norms, o.col_cv, o.col_max_med);
            calc_spread(r_norms, o.row_cv, o.row_max_med);

            double mean_cn = std::accumulate(c_norms.begin(), c_norms.end(), 0.0) / cols;
            if (mean_cn > 1e-30) {
                awq_scales.resize(cols, 1.0f);
                double sum_sc = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    double rel = std::max(1e-3, c_norms[c] / mean_cn);
                    double sc = std::sqrt(rel);
                    awq_scales[c] = static_cast<float>(sc);
                    sum_sc += sc;
                }
                float mean_sc = static_cast<float>(sum_sc / cols);
                if (mean_sc > 0.0f) {
                    for (float& s : awq_scales) s /= mean_sc;
                }
            }
        }

        // Empirical SQNRs across bit-widths & families (identical row-aligned coverage across all methods!)
        std::vector<uint8_t> indices;
        for (size_t wi = 0; wi < kNumRtnWidths; ++wi) {
            int bits = kRtnWidths[wi];
            auto& rate = o.rtn[wi];
            rate.sqnr = eval_rtn_group64_sqnr_db(mat.data(), rows, cols, bits, nullptr, &indices);
            rate.channel_scaled = awq_scales.empty() ? rate.sqnr :
                eval_rtn_group64_sqnr_db(mat.data(), rows, cols, bits, awq_scales.data());
            size_t hist[256] = {};
            for (auto code : indices) ++hist[code];
            for (auto count : hist) {
                if (!count) continue;
                double p = static_cast<double>(count) / indices.size();
                rate.entropy -= p * std::log2(p);
            }
            rate.fse_bytes = measured_fse_bytes(indices);
        }
        o.sqnr2_rtn = o.rtn[0].sqnr;
        o.sqnr2_awq = o.rtn[0].channel_scaled;
        o.sqnr2_gsq = eval_nonuniform_gsq_group64_sqnr_db(mat.data(), rows, cols, 2);
        o.sqnr2_stq = wht.empty() ? o.sqnr2_gsq : eval_nonuniform_gsq_group64_sqnr_db(wht.data(), rows, cols, 2);

        o.sqnr3_rtn = o.rtn[1].sqnr;
        o.sqnr3_gsq = eval_nonuniform_gsq_group64_sqnr_db(mat.data(), rows, cols, 3);
        o.sqnr3_stq = wht.empty() ? o.sqnr3_gsq : eval_nonuniform_gsq_group64_sqnr_db(wht.data(), rows, cols, 3);

        o.sqnr4_rtn = o.rtn[2].sqnr;
        o.sqnr4_gsq = eval_nonuniform_gsq_group64_sqnr_db(mat.data(), rows, cols, 4);

        o.sqnr4_rotated = wht.empty() ? o.sqnr4_gsq : eval_nonuniform_gsq_group64_sqnr_db(wht.data(), rows, cols, 4);

        size_t full_r = td.rows > 0 ? static_cast<size_t>(td.rows) : rows;
        size_t full_c = td.cols > 0 ? static_cast<size_t>(td.cols) : cols;
        eval_randomized_svd32(
            mat.data(), rows, cols, full_r, full_c, o.sqnr2_gsq, seed ^ (idx + 17),
            o.stable_rank, o.top32_pct, o.sqnr2_svd32);
    });

    bool any_below_threshold = false;
    size_t signal_tensor_count = 0;
    for (const auto& o : obs) {
        if (o.elems == 0) continue;
        out.evaluated_tensors++;
        out.evaluated_elements += o.elems;
        out.non_finite_count += o.non_finite;
        any_below_threshold |= o.below_threshold;
        if (o.has_signal) signal_tensor_count++;
    }
    if (out.non_finite_count || (signal_tensor_count == 0 && any_below_threshold)) {
        out.recommended_method = "Lossless only";
        out.rationale = out.non_finite_count
            ? "Non-finite weights detected. Inspect the checkpoint before quantization."
            : "Sampled signal power is too small for reliable quantization estimates.";
        return out;
    }

    auto db_to_nmse = [](double db) -> double {
        return (db >= 98.999) ? 0.0 : std::pow(10.0, -db / 10.0);
    };
    auto nmse_to_db = [](double nmse) -> double {
        return (nmse <= 1e-12) ? 99.0 : std::clamp(-10.0 * std::log10(nmse), -20.0, 99.0);
    };

    double signal_full_weight = 0.0;
    double signal_sampled_elems = 0.0;
    std::array<double, kNumRtnWidths> rtn_nmse_acc{};
    std::array<double, kNumRtnWidths> awq_nmse_acc{};
    double nmse4_rot = 0.0;
    double nmse2_rtn = 0.0, nmse2_awq = 0.0, nmse2_gsq = 0.0, nmse2_stq = 0.0, nmse2_svd32 = 0.0;
    double nmse3_rtn = 0.0, nmse3_gsq = 0.0, nmse3_stq = 0.0;
    double nmse4_rtn = 0.0, nmse4_gsq = 0.0;

    for (const auto& o : obs) {
        if (!o.has_signal) continue;
        double w_full = static_cast<double>(std::max<uint64_t>(o.elems, o.full_elems));
        signal_full_weight += w_full;
        signal_sampled_elems += static_cast<double>(o.elems);
        for (size_t wi = 0; wi < kNumRtnWidths; ++wi) {
            auto key = std::to_string(kRtnWidths[wi]);
            rtn_nmse_acc[wi] += w_full * db_to_nmse(o.rtn[wi].sqnr);
            awq_nmse_acc[wi] += w_full * db_to_nmse(o.rtn[wi].channel_scaled);
            out.rtn_index_h0_bpw[key] += o.rtn[wi].entropy * static_cast<double>(o.elems);
            out.rtn_fse_index_bpw[key] += 8.0 * static_cast<double>(o.rtn[wi].fse_bytes);
        }
        nmse4_rot += w_full * db_to_nmse(o.sqnr4_rotated);
        out.rms_mean += w_full * o.rms;
        out.mu_raw_mean += w_full * o.mu_raw;
        out.mu_raw_max = std::max(out.mu_raw_max, o.mu_raw);
        out.mu_wht64_mean += w_full * o.mu_wht64;
        out.mu_wht64_max = std::max(out.mu_wht64_max, o.mu_wht64);
        out.kurtosis_raw_mean += w_full * o.kurt_raw;
        out.kurtosis_raw_max = std::max(out.kurtosis_raw_max, o.kurt_raw);
        out.kurtosis_wht64_mean += w_full * o.kurt_wht64;
        out.col_norm_cv += w_full * o.col_cv;
        out.row_norm_cv += w_full * o.row_cv;
        out.col_max_over_median = std::max(out.col_max_over_median, o.col_max_med);
        out.row_max_over_median = std::max(out.row_max_over_median, o.row_max_med);
        out.stable_rank += w_full * o.stable_rank;
        out.svd_top32_energy_pct += w_full * o.top32_pct;
        nmse2_rtn += w_full * db_to_nmse(o.sqnr2_rtn);
        nmse2_awq += w_full * db_to_nmse(o.sqnr2_awq);
        nmse2_gsq += w_full * db_to_nmse(o.sqnr2_gsq);
        nmse2_stq += w_full * db_to_nmse(o.sqnr2_stq);
        nmse2_svd32 += w_full * db_to_nmse(o.sqnr2_svd32);
        nmse3_rtn += w_full * db_to_nmse(o.sqnr3_rtn);
        nmse3_gsq += w_full * db_to_nmse(o.sqnr3_gsq);
        nmse3_stq += w_full * db_to_nmse(o.sqnr3_stq);
        nmse4_rtn += w_full * db_to_nmse(o.sqnr4_rtn);
        nmse4_gsq += w_full * db_to_nmse(o.sqnr4_gsq);
    }

    if (signal_full_weight > 0.0 && signal_sampled_elems > 0.0) {
        double inv_w = 1.0 / signal_full_weight;
        for (size_t wi = 0; wi < kNumRtnWidths; ++wi) {
            auto key = std::to_string(kRtnWidths[wi]);
            out.rtn_sqnr_db[key] = nmse_to_db(rtn_nmse_acc[wi] * inv_w);
            out.channel_scaled_sqnr_db[key] = nmse_to_db(awq_nmse_acc[wi] * inv_w);
            out.rtn_index_h0_bpw[key] /= signal_sampled_elems;
            out.rtn_fse_index_bpw[key] /= signal_sampled_elems;
        }
        out.sqnr4_rotated_db = nmse_to_db(nmse4_rot * inv_w);
        out.rms_mean *= inv_w;
        out.mu_raw_mean *= inv_w;
        out.mu_wht64_mean *= inv_w;
        out.kurtosis_raw_mean *= inv_w;
        out.kurtosis_wht64_mean *= inv_w;
        out.col_norm_cv *= inv_w;
        out.row_norm_cv *= inv_w;
        out.stable_rank *= inv_w;
        out.svd_top32_energy_pct *= inv_w;
        out.sqnr2_rtn_db = nmse_to_db(nmse2_rtn * inv_w);
        out.sqnr2_awq_db = nmse_to_db(nmse2_awq * inv_w);
        out.sqnr2_gsq_db = nmse_to_db(nmse2_gsq * inv_w);
        out.sqnr2_stq_db = nmse_to_db(nmse2_stq * inv_w);
        out.sqnr2_svd32_db = nmse_to_db(nmse2_svd32 * inv_w);
        out.sqnr3_rtn_db = nmse_to_db(nmse3_rtn * inv_w);
        out.sqnr3_gsq_db = nmse_to_db(nmse3_gsq * inv_w);
        out.sqnr3_stq_db = nmse_to_db(nmse3_stq * inv_w);
        out.sqnr4_rtn_db = nmse_to_db(nmse4_rtn * inv_w);
        out.sqnr4_gsq_db = nmse_to_db(nmse4_gsq * inv_w);
        out.hadamard_incoherence_gain =
            (out.mu_wht64_mean > 1e-6) ? (out.mu_raw_mean / out.mu_wht64_mean) : 1.0;
    } else {
        // Every sampled tensor in the group was identically zero
        out.sqnr2_rtn_db = out.sqnr2_awq_db = out.sqnr2_gsq_db = out.sqnr2_stq_db = out.sqnr2_svd32_db = 99.0;
        out.sqnr3_rtn_db = out.sqnr3_gsq_db = out.sqnr3_stq_db = 99.0;
        out.sqnr4_rtn_db = out.sqnr4_gsq_db = out.sqnr4_rotated_db = 99.0;
        out.recommended_method = "Verify zeros before using RLE";
        out.rationale = "All sampled weights are zero.";
        return out;
    }

    double wht_gain_2b = out.sqnr2_stq_db - out.sqnr2_gsq_db;
    double svd_gain_2b = out.sqnr2_svd32_db - out.sqnr2_gsq_db;
    double awq_gain_2b = out.sqnr2_awq_db - out.sqnr2_rtn_db;

    if (out.kurtosis_raw_max >= 4.5 || out.mu_raw_max >= 20.0 || wht_gain_2b >= 0.45) {
        if (svd_gain_2b > wht_gain_2b + 0.5 && out.svd_top32_energy_pct >= 25.0) {
            out.recommended_method = "SVDQuant (rank-32 BF16 + GSQ/Q4)";
            out.rationale = "Heavy outliers + strong spectral concentration; rank-32 BF16 branch absorbs dominant singular directions.";
        } else {
            out.recommended_method = "STQ / Hadamard + Trellis (or RCO >=4b)";
            out.rationale = "Heavy-tailed / coherent outliers (high mu/kurtosis); Hadamard rotation collapses outliers where plain RTN/Q4 clips.";
        }
    } else if (out.svd_top32_energy_pct >= 25.0 && svd_gain_2b >= 0.75) {
        out.recommended_method = "SVDQuant (rank-32 BF16 + GSQ)";
        out.rationale = "Low stable rank bottleneck; rank-32 BF16 adapter removes dominant singular energy cleanly.";
    } else if (awq_gain_2b >= 0.40 || out.col_max_over_median >= 2.2) {
        out.recommended_method = "AWQ / GPTQ-actorder + GSQ";
        out.rationale = "Strong input-column norm asymmetry; per-channel AWQ scaling or GPTQ column reordering prevents channel clipping.";
    } else {
        out.recommended_method = "GSQ Non-Uniform Scalar (or STQ <=2.2b)";
        out.rationale = "Already incoherent/Gaussian (kurtosis ~3.1-3.4, flat channels); scalar non-uniform GSQ matches Hadamard without runtime WHT cost.";
    }

    return out;
}

}  // namespace wxray
