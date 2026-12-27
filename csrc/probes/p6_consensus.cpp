#include "probes/probes.hpp"
#include "core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace wxray {

namespace {

template <typename T>
T quantile_val(std::vector<T> vals, double q) {
    if (vals.empty()) return T{};
    size_t idx = static_cast<size_t>(std::llround(q * static_cast<double>(vals.size() - 1)));
    idx = std::min(idx, vals.size() - 1);
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

double entropy_256_arr(const uint64_t counts[256], uint64_t total) {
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

uint64_t top_k_escapes_256(const uint64_t counts[256], uint64_t total, size_t k) {
    uint64_t top[4] = {0, 0, 0, 0};
    for (size_t b = 0; b < 256; ++b) {
        uint64_t c = counts[b];
        if (c > top[3]) {
            top[3] = c;
            for (int j = 3; j > 0 && top[j] > top[j - 1]; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    uint64_t cov = 0;
    for (size_t i = 0; i < std::min<size_t>(k, 4); ++i) cov += top[i];
    return total >= cov ? (total - cov) : 0;
}

std::string tensor_component_suffix(const std::string& name) {
    auto pos = name.rfind('.');
    if (pos != std::string::npos) return name.substr(pos + 1);
    auto upos = name.rfind('_');
    if (upos != std::string::npos) return name.substr(upos + 1);
    return "";
}

void extract_u8_symbols(
    const TensorDescriptor& td,
    std::vector<uint8_t>& out,
    double& out_tail_h0_bits,
    bool evict_pages) {
    out_tail_h0_bits = 0.0;
    uint32_t W = logical_bit_width(td.dtype);
    size_t max_read = (W == 2) ? 131072
                               : ((W == 4) ? 262144
                                           : ((W == 8) ? 524288
                                                       : ((W == 16) ? 1048576
                                                                    : ((W == 32) ? 2097152 : 4194304))));
    size_t read_len = std::min<size_t>(td.byte_length, max_read);
    size_t align = std::max<size_t>(1, W / 8);
    TensorSample view(td, read_len, align);
    const uint8_t* ptr = view.data();
    size_t blen = view.size();
    if (W == 8) {
        out.assign(ptr, ptr + blen);
    } else if (W == 2) {
        size_t take = std::min<size_t>(blen, 131072);
        out.resize(take * 4);
        for (size_t i = 0; i < take; ++i) {
            uint8_t b = ptr[i];
            out[4 * i + 0] = b & 0x03;
            out[4 * i + 1] = (b >> 2) & 0x03;
            out[4 * i + 2] = (b >> 4) & 0x03;
            out[4 * i + 3] = (b >> 6) & 0x03;
        }
    } else if (W == 4) {
        size_t take = std::min<size_t>(blen, 262144);
        out.resize(take * 2);
        for (size_t i = 0; i < take; ++i) {
            out[2 * i] = ptr[i] & 0x0F;
            out[2 * i + 1] = (ptr[i] >> 4) & 0x0F;
        }
    } else if (W == 16) {
        size_t n = std::min<size_t>(blen / 2, 524288);
        out.resize(n);
        uint64_t lo_hist[256] = {0};
        for (size_t i = 0; i < n; ++i) {
            lo_hist[ptr[2 * i]]++;
            out[i] = ptr[2 * i + 1];  // exponent/sign high byte
        }
        out_tail_h0_bits = entropy_256_arr(lo_hist, n);
    } else if (W == 32) {
        size_t n = std::min<size_t>(blen / 4, 524288);
        out.resize(n);
        uint64_t b0[256] = {0}, b1[256] = {0}, b2[256] = {0};
        for (size_t i = 0; i < n; ++i) {
            b0[ptr[4 * i + 0]]++;
            b1[ptr[4 * i + 1]]++;
            b2[ptr[4 * i + 2]]++;
            out[i] = ptr[4 * i + 3];
        }
        out_tail_h0_bits = entropy_256_arr(b0, n) + entropy_256_arr(b1, n) + entropy_256_arr(b2, n);
    } else {
        size_t elem_bytes = std::max<size_t>(8, W / 8);
        size_t n = std::min<size_t>(blen / elem_bytes, 524288);
        out.resize(n);
        std::vector<std::array<uint64_t, 256>> plane_hists(elem_bytes - 1);
        for (auto& h : plane_hists) h.fill(0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t p = 0; p + 1 < elem_bytes; ++p) {
                plane_hists[p][ptr[elem_bytes * i + p]]++;
            }
            out[i] = ptr[elem_bytes * i + (elem_bytes - 1)];
        }
        double tail_sum = 0.0;
        for (const auto& h : plane_hists) {
            tail_sum += entropy_256_arr(h.data(), n);
        }
        out_tail_h0_bits = tail_sum;
    }
    if (evict_pages) {
        view.evict_pages();
    }
}

struct EscapeObs {
    std::string name;
    uint64_t elems = 0;
    uint64_t full_elems = 0;
    uint64_t esc_col_k4 = 0;
    uint64_t esc_col_k2 = 0;
    uint64_t esc_2d_k4 = 0;
    uint64_t esc_2d_k2 = 0;
};

LutPointStats summarize_lut_obs(
    const std::vector<EscapeObs>& obs,
    uint32_t k_entries,
    uint32_t idx_bits,
    uint32_t elem_w,
    uint32_t tail_raw_bits,
    auto getter) {
    LutPointStats pt{};
    pt.k_entries = k_entries;
    pt.index_bits = idx_bits;
    pt.in_band = false;
    if (obs.empty()) return pt;

    uint64_t tot_elems = 0;
    uint64_t tot_full_elems = 0;
    uint64_t tot_esc = 0;
    uint64_t max_esc = 0;
    std::string worst;
    std::vector<double> rates;
    rates.reserve(obs.size());

    for (const auto& o : obs) {
        uint64_t e = getter(o);
        tot_elems += o.elems;
        uint64_t fe = std::max(o.elems, o.full_elems);
        tot_full_elems += fe;
        tot_esc += e;
        double r = o.elems ? static_cast<double>(e) / static_cast<double>(o.elems) : 0.0;
        rates.push_back(r);
        uint64_t scaled_esc = (fe > o.elems && o.elems > 0)
                                  ? static_cast<uint64_t>(std::llround(r * static_cast<double>(fe)))
                                  : e;
        if (scaled_esc >= max_esc) {
            max_esc = scaled_esc;
            worst = o.name;
        }
    }
    pt.escape_rate_mean = tot_elems ? static_cast<double>(tot_esc) / static_cast<double>(tot_elems) : 0.0;
    pt.escape_rate_p50 = quantile_val(rates, 0.50);
    pt.escape_rate_p95 = quantile_val(rates, 0.95);
    pt.escape_rate_p99 = quantile_val(rates, 0.99);
    pt.max_escapes_elements = max_esc;
    pt.worst_tensor = worst;
    double avg_elems = static_cast<double>(tot_full_elems) / static_cast<double>(obs.size());
    double hdr = (k_entries * elem_w + std::ceil(avg_elems / 65536.0) * 32.0) / std::max(1.0, avg_elems);
    pt.effective_bpw =
        static_cast<double>(idx_bits + tail_raw_bits) + pt.escape_rate_mean * (16.0 + elem_w) + hdr;
    return pt;
}

}  // namespace

P6ConsensusResult run_probe_p6(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads,
    bool evict_pages) {
    P6ConsensusResult out{};
    if (tensors.empty()) return out;

    uint32_t orig_W = logical_bit_width(tensors[0].dtype);
    uint32_t sym_W = (orig_W <= 4) ? orig_W : 8;
    uint32_t tail_raw_bits = (orig_W > 8) ? (orig_W - 8) : 0;
    uint8_t sym_mask = (sym_W == 2) ? 0x03 : ((sym_W == 4) ? 0x0F : 0xFF);

    // 1. Group by layer for Layer Trajectory & by (layer, role, suffix, rows, cols) for MoE Cross-Expert Consensus
    std::map<int32_t, std::vector<const TensorDescriptor*>> by_layer;
    using GroupKey = std::tuple<int32_t, std::string, std::string, uint64_t, uint64_t>;
    std::map<GroupKey, std::vector<const TensorDescriptor*>> by_layer_role;

    for (const auto& td : tensors) {
        if (td.layer_idx >= 0) {
            by_layer[td.layer_idx].push_back(&td);
            if (td.expert_idx >= 0) {
                by_layer_role[{td.layer_idx, td.role, tensor_component_suffix(td.name), td.rows, td.cols}].push_back(&td);
            }
        }
    }

    // Layer depth trajectory (parallelized per layer across tensors)
    struct LayerSummaryObs {
        uint64_t hist[256] = {0};
        uint64_t elems = 0;
        double tail_h0_weighted = 0.0;
        uint32_t active = 0;
        double eps4 = 0.0;
    };

    std::vector<double> layer_h0s;
    std::vector<double> layer_eps_p99s;
    for (const auto& [l_idx, l_tensors] : by_layer) {
        std::vector<LayerSummaryObs> t_obs(l_tensors.size());
        parallel_for(l_tensors.size(), num_threads, [&](size_t ti, size_t) {
            std::vector<uint8_t> syms;
            double tail_h0 = 0.0;
            extract_u8_symbols(*l_tensors[ti], syms, tail_h0, evict_pages);
            auto& to = t_obs[ti];
            for (uint8_t v : syms) {
                to.hist[v]++;
            }
            to.elems = syms.size();
            to.tail_h0_weighted = tail_h0 * static_cast<double>(syms.size());
            uint32_t act = 0;
            for (uint64_t c : to.hist) {
                if (c > 0) act++;
            }
            to.active = act;
            uint64_t esc4 = top_k_escapes_256(to.hist, syms.size(), 4);
            to.eps4 = syms.empty() ? 0.0 : static_cast<double>(esc4) / static_cast<double>(syms.size());
        });

        uint64_t l_hist[256] = {0};
        uint64_t l_elems = 0;
        double l_tail_weighted = 0.0;
        std::vector<uint32_t> actives;
        std::vector<double> eps_vec;
        actives.reserve(l_tensors.size());
        eps_vec.reserve(l_tensors.size());
        for (const auto& to : t_obs) {
            for (size_t b = 0; b < 256; ++b) l_hist[b] += to.hist[b];
            l_elems += to.elems;
            l_tail_weighted += to.tail_h0_weighted;
            actives.push_back(to.active);
            eps_vec.push_back(to.eps4);
        }

        double l_tail_h0 = l_elems ? (l_tail_weighted / static_cast<double>(l_elems)) : 0.0;
        LayerTrajectoryPoint pt{};
        pt.layer_idx = l_idx;
        pt.mean_h0_bpw = entropy_256_arr(l_hist, l_elems) + l_tail_h0;
        pt.active_p99 = quantile_val(actives, 0.99);
        pt.lut2_eps_p99 = quantile_val(eps_vec, 0.99);
        layer_h0s.push_back(pt.mean_h0_bpw);
        layer_eps_p99s.push_back(pt.lut2_eps_p99);
        out.layer_trajectory.push_back(pt);
    }

    if (out.layer_trajectory.size() >= 3) {
        double med_h0 = quantile_val(layer_h0s, 0.50);
        double med_eps = quantile_val(layer_eps_p99s, 0.50);
        for (auto& pt : out.layer_trajectory) {
            bool eps_spike = (pt.lut2_eps_p99 > std::max(2.0 * med_eps, med_eps + 0.002));
            bool h0_spike = (std::abs(pt.mean_h0_bpw - med_h0) > 0.35);
            if (eps_spike || h0_spike) {
                pt.is_anomaly = true;
                out.anomaly_layers.push_back(pt.layer_idx);
            }
        }
    }

    // 2. MoE Cross-Expert Consensus (L2-tiled 4096-element strip mode across experts)
    uint64_t raw_hist[256] = {0};
    uint64_t col_res_hist[256] = {0};
    uint64_t c2d_res_hist[256] = {0};
    uint64_t moe_total_elems = 0;
    double moe_tail_h0_weighted = 0.0;
    std::vector<EscapeObs> esc_obs;

    constexpr size_t kStripSize = 4096;
    std::vector<uint16_t> strip_counters;

    for (const auto& [key, exp_tensors] : by_layer_role) {
        if (exp_tensors.size() < 2) continue;
        out.has_moe_consensus = true;

        size_t cols = std::max<size_t>(1, static_cast<size_t>(std::get<4>(key)));
        std::vector<std::vector<uint8_t>> expert_bufs(exp_tensors.size());
        std::vector<double> expert_tail_h0(exp_tensors.size(), 0.0);
        parallel_for(exp_tensors.size(), num_threads, [&](size_t e, size_t) {
            extract_u8_symbols(*exp_tensors[e], expert_bufs[e], expert_tail_h0[e], evict_pages);
        });
        size_t n_elems = SIZE_MAX;
        for (size_t e = 0; e < exp_tensors.size(); ++e) {
            n_elems = std::min(n_elems, expert_bufs[e].size());
        }
        if (n_elems == 0 || n_elems == SIZE_MAX) continue;
        cols = std::min(cols, n_elems);
        size_t rows = n_elems / cols;
        n_elems = rows * cols;
        if (n_elems == 0) continue;

        // Compute 1D col_consensus[c] across all experts and rows in this (layer, role)
        std::vector<uint8_t> col_consensus(cols, 0);
        std::vector<uint32_t> col_counts(cols * 256, 0);
        for (size_t e = 0; e < expert_bufs.size(); ++e) {
            const uint8_t* ep = expert_bufs[e].data();
            for (size_t r = 0; r < rows; ++r) {
                const uint8_t* rp = ep + r * cols;
                for (size_t c = 0; c < cols; ++c) {
                    col_counts[c * 256 + rp[c]]++;
                }
            }
        }
        for (size_t c = 0; c < cols; ++c) {
            uint32_t best_cnt = col_counts[c * 256];
            uint8_t best_v = 0;
            for (uint32_t v = 1; v < 256; ++v) {
                uint32_t cnt = col_counts[c * 256 + v];
                if (cnt > best_cnt) {
                    best_cnt = cnt;
                    best_v = static_cast<uint8_t>(v);
                }
            }
            col_consensus[c] = best_v;
        }

        // Compute 2D consensus[r, c] in 4096-element L2-resident strips (4096 * 256 * 2B = 2 MB)
        std::vector<uint8_t> consensus_2d(n_elems, 0);
        strip_counters.resize(kStripSize * 256);
        for (size_t base = 0; base < n_elems; base += kStripSize) {
            size_t slen = std::min(kStripSize, n_elems - base);
            std::memset(strip_counters.data(), 0, slen * 256 * sizeof(uint16_t));
            for (size_t e = 0; e < expert_bufs.size(); ++e) {
                const uint8_t* ep = expert_bufs[e].data() + base;
                for (size_t i = 0; i < slen; ++i) {
                    strip_counters[i * 256 + ep[i]]++;
                }
            }
            for (size_t i = 0; i < slen; ++i) {
                const uint16_t* cp = strip_counters.data() + i * 256;
                uint16_t best_cnt = cp[0];
                uint8_t best_v = 0;
                for (uint32_t v = 1; v < 256; ++v) {
                    if (cp[v] > best_cnt) {
                        best_cnt = cp[v];
                        best_v = static_cast<uint8_t>(v);
                    }
                }
                consensus_2d[base + i] = best_v;
            }
        }

        // Evaluate residuals & per-expert OOB LUT escapes after subtracting col_consensus and consensus_2d
        for (size_t e = 0; e < expert_bufs.size(); ++e) {
            const uint8_t* ep = expert_bufs[e].data();
            uint64_t h_col[256] = {0};
            uint64_t h_2d[256] = {0};
            for (size_t r = 0; r < rows; ++r) {
                size_t roff = r * cols;
                for (size_t c = 0; c < cols; ++c) {
                    uint8_t v = ep[roff + c];
                    uint8_t rc = static_cast<uint8_t>(v - col_consensus[c]) & sym_mask;
                    uint8_t r2 = static_cast<uint8_t>(v - consensus_2d[roff + c]) & sym_mask;
                    raw_hist[v]++;
                    col_res_hist[rc]++;
                    c2d_res_hist[r2]++;
                    h_col[rc]++;
                    h_2d[r2]++;
                }
            }
            moe_total_elems += n_elems;
            moe_tail_h0_weighted += expert_tail_h0[e] * static_cast<double>(n_elems);
            EscapeObs o{};
            o.name = exp_tensors[e]->name;
            o.elems = n_elems;
            o.full_elems = logical_element_count(exp_tensors[e]->byte_length, exp_tensors[e]->dtype);
            o.esc_col_k4 = top_k_escapes_256(h_col, n_elems, 4);
            o.esc_col_k2 = top_k_escapes_256(h_col, n_elems, 2);
            o.esc_2d_k4 = top_k_escapes_256(h_2d, n_elems, 4);
            o.esc_2d_k2 = top_k_escapes_256(h_2d, n_elems, 2);
            esc_obs.push_back(std::move(o));
        }
    }

    if (out.has_moe_consensus && moe_total_elems > 0) {
        double moe_tail_h0 = moe_tail_h0_weighted / static_cast<double>(moe_total_elems);
        out.raw_h0_bpw = entropy_256_arr(raw_hist, moe_total_elems) + moe_tail_h0;
        out.sub_layer_col_mode_h0_bpw = entropy_256_arr(col_res_hist, moe_total_elems) + moe_tail_h0;
        out.sub_layer_consensus_2d_h0_bpw = entropy_256_arr(c2d_res_hist, moe_total_elems) + moe_tail_h0;
        out.after_col_mode_oob_k4 = summarize_lut_obs(
            esc_obs, 4, 2, sym_W, tail_raw_bits, [](const EscapeObs& o) { return o.esc_col_k4; });
        out.after_col_mode_oob_k2 = summarize_lut_obs(
            esc_obs, 2, 1, sym_W, tail_raw_bits, [](const EscapeObs& o) { return o.esc_col_k2; });
        out.after_consensus_2d_oob_k4 = summarize_lut_obs(
            esc_obs, 4, 2, sym_W, tail_raw_bits, [](const EscapeObs& o) { return o.esc_2d_k4; });
        out.after_consensus_2d_oob_k2 = summarize_lut_obs(
            esc_obs, 2, 1, sym_W, tail_raw_bits, [](const EscapeObs& o) { return o.esc_2d_k2; });
    }

    // 3. Co-input sibling projection coupling:
    //    family 0: gate_proj vs up_proj; family 1: w1 vs w3; family 2: q_proj vs k_proj
    //    Keyed by (family, component_suffix, layer, expert) so q_proj/gate_proj and .weight/.scales never collide!
    using SibKey = std::tuple<int, std::string, int32_t, int32_t>;
    std::map<SibKey, const TensorDescriptor*> gate_map, up_map;
    for (const auto& td : tensors) {
        std::string suf = tensor_component_suffix(td.name);
        if (td.role == "gate_proj") {
            gate_map[{0, suf, td.layer_idx, td.expert_idx}] = &td;
        } else if (td.role == "up_proj") {
            up_map[{0, suf, td.layer_idx, td.expert_idx}] = &td;
        } else if (td.role == "w1") {
            gate_map[{1, suf, td.layer_idx, td.expert_idx}] = &td;
        } else if (td.role == "w3") {
            up_map[{1, suf, td.layer_idx, td.expert_idx}] = &td;
        } else if (td.role == "q_proj") {
            gate_map[{2, suf, td.layer_idx, td.expert_idx}] = &td;
        } else if (td.role == "k_proj") {
            up_map[{2, suf, td.layer_idx, td.expert_idx}] = &td;
        }
    }

    uint64_t sib_elems = 0;
    uint64_t sib_matches = 0;
    uint64_t sib_diff_hist[256] = {0};
    uint64_t sib_hist_a[256] = {0}, sib_hist_b[256] = {0};
    std::vector<uint64_t> sib_joint(65536, 0);
    size_t elem_bytes = (orig_W > 8) ? std::max<size_t>(2, orig_W / 8) : 1;
    std::vector<std::array<uint64_t, 256>> sib_tail_diff_hists(elem_bytes > 1 ? (elem_bytes - 1) : 0);
    for (auto& h : sib_tail_diff_hists) h.fill(0);
    size_t max_sib_pairs = 64;
    size_t evaluated_pairs = 0;

    for (const auto& [sk, ga] : gate_map) {
        if (evaluated_pairs >= max_sib_pairs) break;
        auto it = up_map.find(sk);
        if (it == up_map.end()) continue;
        const auto* ub = it->second;
        if (ga->byte_length != ub->byte_length) continue;

        if (orig_W <= 8) {
            std::vector<uint8_t> va, vb;
            double ta = 0.0, tb = 0.0;
            extract_u8_symbols(*ga, va, ta, evict_pages);
            extract_u8_symbols(*ub, vb, tb, evict_pages);
            size_t n = std::min(va.size(), vb.size());
            if (n == 0) continue;

            out.has_sibling_coupling = true;
            evaluated_pairs++;
            sib_elems += n;
            for (size_t i = 0; i < n; ++i) {
                uint8_t a = va[i], b = vb[i];
                if (a == b) sib_matches++;
                sib_diff_hist[static_cast<uint8_t>(a - b) & sym_mask]++;
                sib_hist_a[a]++;
                sib_hist_b[b]++;
                sib_joint[(static_cast<size_t>(a) << 8) | b]++;
            }
        } else {
            size_t max_read = std::min<size_t>(ga->byte_length, 524288 * elem_bytes);
            TensorSample view_a(*ga, max_read, elem_bytes);
            TensorSample view_b(*ub, max_read, elem_bytes);
            size_t n = std::min(view_a.size(), view_b.size()) / elem_bytes;
            if (n == 0) continue;

            out.has_sibling_coupling = true;
            evaluated_pairs++;
            sib_elems += n;
            const uint8_t* pa = view_a.data();
            const uint8_t* pb = view_b.data();
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* ea = pa + i * elem_bytes;
                const uint8_t* eb = pb + i * elem_bytes;
                if (std::memcmp(ea, eb, elem_bytes) == 0) sib_matches++;
                for (size_t p = 0; p + 1 < elem_bytes; ++p) {
                    sib_tail_diff_hists[p][static_cast<uint8_t>(ea[p] - eb[p])]++;
                }
                uint8_t a = ea[elem_bytes - 1], b = eb[elem_bytes - 1];
                sib_diff_hist[static_cast<uint8_t>(a - b)]++;
                sib_hist_a[a]++;
                sib_hist_b[b]++;
                sib_joint[(static_cast<size_t>(a) << 8) | b]++;
            }
            if (evict_pages) {
                view_a.evict_pages();
                view_b.evict_pages();
            }
        }
    }

    if (out.has_sibling_coupling && sib_elems > 0) {
        out.sibling_exact_match_rate = static_cast<double>(sib_matches) / static_cast<double>(sib_elems);
        double tail_diff_h0 = 0.0;
        for (const auto& h : sib_tail_diff_hists) {
            tail_diff_h0 += entropy_256_arr(h.data(), sib_elems);
        }
        out.sibling_diff_h0_bpw = entropy_256_arr(sib_diff_hist, sib_elems) + tail_diff_h0;
        double ha = entropy_256_arr(sib_hist_a, sib_elems);
        double hb = entropy_256_arr(sib_hist_b, sib_elems);
        double inv = 1.0 / static_cast<double>(sib_elems);
        double hab = 0.0;
        for (uint64_t c : sib_joint) {
            if (c > 0) {
                double p = static_cast<double>(c) * inv;
                hab -= p * std::log2(p);
            }
        }
        out.sibling_mutual_info_bits = std::max(0.0, ha + hb - hab);
    }

    return out;
}

}  // namespace wxray
