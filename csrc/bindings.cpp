#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "core/mmap_arena.hpp"
#include "core/sha256.hpp"
#include "core/thread_pool.hpp"
#include "harness/harness.hpp"
#include "probes/p7_codecs.hpp"
#include "probes/p8_quant_advisor.hpp"
#include "probes/probes.hpp"
#include "sim/sim_engine.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace wxray {

namespace {

uint64_t cast_nonneg_u64(const nb::dict& d, const char* key) {
    nb::handle h = d[key];
    if (nb::isinstance<nb::bool_>(h)) {
        throw std::invalid_argument(std::string("Field '") + key + "' must be an integer, not bool");
    }
    int64_t v = 0;
    if (nb::try_cast<int64_t>(h, v)) {
        if (v < 0) {
            throw std::invalid_argument(std::string("Field '") + key + "' must be >= 0");
        }
        return static_cast<uint64_t>(v);
    }
    uint64_t uv = 0;
    if (nb::try_cast<uint64_t>(h, uv)) {
        return uv;
    }
    throw std::invalid_argument(std::string("Field '") + key + "' must be an integer in [0, 2^64 - 1]");
}

uint32_t cast_nonneg_u32(const nb::dict& d, const char* key) {
    uint64_t uv = cast_nonneg_u64(d, key);
    if (uv > UINT32_MAX) {
        throw std::invalid_argument(std::string("Field '") + key + "' exceeds UINT32_MAX");
    }
    return static_cast<uint32_t>(uv);
}

TensorDescriptor dict_to_tensor_desc(const nb::dict& d) {
    TensorDescriptor td;
    td.name = nb::cast<std::string>(d["name"]);
    td.shard_path = nb::cast<std::string>(d["shard_path"]);
    td.byte_offset = cast_nonneg_u64(d, "byte_offset");
    td.byte_length = cast_nonneg_u64(d, "byte_length");
    if (d.contains("sample_cap")) td.sample_cap = cast_nonneg_u64(d, "sample_cap");
    td.rows = d.contains("rows") ? cast_nonneg_u64(d, "rows") : 1;
    td.cols = d.contains("cols") ? cast_nonneg_u64(d, "cols") : 1;
    td.dtype = parse_logical_dtype(nb::cast<std::string>(d["logical_dtype"]));
    if (d.contains("physical_bpw")) {
        td.physical_bpw = nb::cast<double>(d["physical_bpw"]);
    }
    td.layer_idx = d.contains("layer_idx") ? nb::cast<int32_t>(d["layer_idx"]) : -1;
    td.expert_idx = d.contains("expert_idx") ? nb::cast<int32_t>(d["expert_idx"]) : -1;
    td.role = d.contains("proj_role") ? nb::cast<std::string>(d["proj_role"]) : "";
    return td;
}

std::vector<TensorDescriptor> list_to_tensor_descs(const nb::list& lst) {
    std::vector<TensorDescriptor> out;
    out.reserve(lst.size());
    for (nb::handle h : lst) {
        out.push_back(dict_to_tensor_desc(nb::cast<nb::dict>(h)));
    }
    return out;
}

nb::dict lut_point_to_dict(const LutPointStats& pt) {
    nb::dict d;
    d["k_entries"] = pt.k_entries;
    d["index_bits"] = pt.index_bits;
    d["in_band"] = pt.in_band;
    d["escape_rate_mean"] = pt.escape_rate_mean;
    d["escape_rate_p50"] = pt.escape_rate_p50;
    d["escape_rate_p95"] = pt.escape_rate_p95;
    d["escape_rate_p99"] = pt.escape_rate_p99;
    d["max_escapes_elements"] = pt.max_escapes_elements;
    d["worst_tensor"] = pt.worst_tensor;
    d["effective_bpw"] = pt.effective_bpw;
    d["simd32_prob_any_escape"] = pt.simd32_prob_any_escape;
    d["simd32_effective_bpw"] = pt.simd32_effective_bpw;
    return d;
}

}  // namespace

}  // namespace wxray

NB_MODULE(_wxray_core, m) {
    m.doc() = "Native C++20/ARM64 NEON/Metal engine for weight-xray (wxray)";

    m.def("default_hardware_threads", &wxray::default_hardware_threads);
    m.def("clear_mmap_cache", []() { wxray::MmapArena::instance().clear(); });
    m.def("evict_mmap_prefix", [](const std::string& prefix) { wxray::MmapArena::instance().evict_prefix(prefix); }, "prefix"_a);

    m.def("duplicate_payloads", [](const nb::list& tensors) {
        auto tds = wxray::list_to_tensor_descs(tensors);
        nb::gil_scoped_release release;
        std::map<std::string, std::vector<size_t>> candidates;
        std::map<std::string, std::string> matches;
        for (size_t i = 0; i < tds.size(); ++i) {
            const auto& td = tds[i];
            if (!td.byte_length) continue;
            auto view = wxray::MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length, false);
            size_t n = std::min<size_t>(view.size(), 256);
            wxray::Sha256Streamer hash;
            for (size_t offset : {size_t(0), (view.size() - n) / 2, view.size() - n})
                hash.update(view.data() + offset, n);
            std::string bucket_key = std::to_string(view.size()) + ":" + hash.finish_hex();
            auto& possible = candidates[bucket_key];
            for (size_t j : possible) {
                const auto& other = tds[j];
                auto ref = wxray::MmapArena::instance().acquire(other.shard_path, other.byte_offset, other.byte_length, false);
                bool equal = view.size() == ref.size() && !std::memcmp(view.data(), ref.data(), view.size());
                ref.evict_pages();
                if (equal) {
                    matches[td.name] = other.name;
                    break;
                }
            }
            if (!matches.count(td.name)) possible.push_back(i);
            view.evict_pages();
        }
        return matches;
    });

    m.def("sha256_hex_bytes", [](nb::bytes b) {
        return wxray::sha256_hex(reinterpret_cast<const uint8_t*>(b.c_str()), b.size());
    });

    m.def(
        "test_filter_codec_roundtrip",
        [](nb::bytes data, size_t stride_cols, uint32_t elem_bits,
           const std::string& filter_name, const std::string& codec_name) {
            auto vec = wxray::test_filter_codec_roundtrip(
                reinterpret_cast<const uint8_t*>(data.c_str()), data.size(),
                stride_cols, elem_bits, filter_name, codec_name);
            return nb::bytes(reinterpret_cast<const char*>(vec.data()), vec.size());
        },
        "data"_a, "stride_cols"_a, "elem_bits"_a, "filter_name"_a, "codec_name"_a);

    m.def(
        "run_p1_p2_p3",
        [](const nb::list& tensors, size_t num_threads, bool evict_pages) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::P1P2P3CombinedResult res;
            {
                nb::gil_scoped_release release;
                res = wxray::run_probes_p1_p2_p3(tds, num_threads, evict_pages);
            }

            nb::dict p1;
            p1["physical_bit_width"] = res.p1.physical_bit_width;
            p1["bit_width"] = res.p1.bit_width;
            p1["plane_one_prob"] = res.p1.plane_one_prob;
            p1["plane_entropy"] = res.p1.plane_entropy;
            p1["zero_run_mean"] = res.p1.zero_run_mean;
            p1["one_run_mean"] = res.p1.one_run_mean;
            p1["mutual_info"] = res.p1.mutual_info;
            p1["top_mi_bit_a"] = res.p1.top_mi_bit_a;
            p1["top_mi_bit_b"] = res.p1.top_mi_bit_b;
            p1["top_mi_bits"] = res.p1.top_mi_bits;
            p1["constant_msb_prefix_bits"] = res.p1.constant_msb_prefix_bits;
            p1["constant_msb_coverage"] = res.p1.constant_msb_coverage;
            p1["sign_entropy_bits"] = res.p1.sign_entropy_bits;
            p1["exponent_entropy_bits"] = res.p1.exponent_entropy_bits;
            p1["mantissa_entropy_bits"] = res.p1.mantissa_entropy_bits;
            p1["evaluated_bytes"] = res.p1.evaluated_bytes;
            p1["exponent_lut_bpw"] = res.p1.exponent_lut_bpw;
            p1["byte_plane_h0_bits"] = res.p1.byte_plane_h0_bits;

            nb::dict p2;
            p2["constant_low_bytes"] = res.p2.constant_low_bytes;
            p2["symbol_space"] = res.p2.symbol_space;
            p2["global_min"] = res.p2.global_min;
            p2["global_max"] = res.p2.global_max;
            p2["active_codepoints_global"] = res.p2.active_codepoints_global;
            p2["dead_codepoints_global"] = res.p2.dead_codepoints_global;
            p2["dead_code_examples"] = res.p2.dead_code_examples;
            p2["neg_zero_count"] = res.p2.neg_zero_count;
            p2["nan_count"] = res.p2.nan_count;
            p2["subnormal_count"] = res.p2.subnormal_count;
            p2["min_exponent"] = res.p2.min_exponent;
            p2["max_exponent"] = res.p2.max_exponent;
            p2["active_exponent_count"] = res.p2.active_exponent_count;
            p2["gcd_step"] = res.p2.gcd_step;
            p2["base_offset"] = res.p2.base_offset;
            p2["active_per_tensor_p50"] = res.p2.active_per_tensor_p50;
            p2["active_per_tensor_p95"] = res.p2.active_per_tensor_p95;
            p2["active_per_tensor_p99"] = res.p2.active_per_tensor_p99;
            p2["active_per_tensor_max"] = res.p2.active_per_tensor_max;
            p2["max_active_tensor"] = res.p2.max_active_tensor;
            p2["cacheline_128b_slack_bytes"] = res.p2.cacheline_128b_slack_bytes;
            p2["page_16k_slack_bytes"] = res.p2.page_16k_slack_bytes;
            p2["unaligned_16k_offset_tensors"] = res.p2.unaligned_16k_offset_tensors;

            nb::dict p3;
            p3["global_h0_bpw"] = res.p3.global_h0_bpw;
            p3["per_tensor_h0_mean_bpw"] = res.p3.per_tensor_h0_mean_bpw;
            p3["tile128_oob_2bit_bpw"] = res.p3.tile128_oob_2bit_bpw;
            p3["tile1024_oob_2bit_bpw"] = res.p3.tile1024_oob_2bit_bpw;
            nb::list oob_l, inb_l;
            for (const auto& pt : res.p3.oob_curves) oob_l.append(wxray::lut_point_to_dict(pt));
            for (const auto& pt : res.p3.inband_curves) inb_l.append(wxray::lut_point_to_dict(pt));
            p3["oob_curves"] = oob_l;
            p3["inband_curves"] = inb_l;

            nb::dict out;
            out["p1_bitplanes"] = p1;
            out["p2_support"] = p2;
            out["p3_lut_curves"] = p3;
            return out;
        },
        "tensors"_a, "num_threads"_a = 0, "evict_pages"_a = true);

    m.def(
        "run_p4",
        [](const nb::list& tensors, size_t num_threads, bool evict_pages) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::P4SpatialResult res;
            {
                nb::gil_scoped_release release;
                res = wxray::run_probe_p4(tds, num_threads, evict_pages);
            }
            nb::dict d;
            d["raw_h0_bpw"] = res.raw_h0_bpw;
            d["sub_row_mode_h0_bpw"] = res.sub_row_mode_h0_bpw;
            d["sub_col_mode_h0_bpw"] = res.sub_col_mode_h0_bpw;
            d["sub_rank1_mode_h0_bpw"] = res.sub_rank1_mode_h0_bpw;
            d["row_delta_zigzag_h0_bpw"] = res.row_delta_zigzag_h0_bpw;
            d["col_delta_zigzag_h0_bpw"] = res.col_delta_zigzag_h0_bpw;
            d["row_zero_delta_rate"] = res.row_zero_delta_rate;
            d["col_zero_delta_rate"] = res.col_zero_delta_rate;
            d["row_xor_mean_hamming"] = res.row_xor_mean_hamming;
            d["col_xor_mean_hamming"] = res.col_xor_mean_hamming;
            nb::list tl;
            for (const auto& t : res.tiled_pfor) {
                nb::dict td;
                td["tile"] = t.tile_label;
                td["for_bpw"] = t.for_bpw;
                td["pfor_m1_bpw"] = t.pfor_m1_bpw;
                td["pfor_m2_bpw"] = t.pfor_m2_bpw;
                tl.append(td);
            }
            d["tiled_pfor"] = tl;
            return d;
        },
        "tensors"_a, "num_threads"_a = 0, "evict_pages"_a = true);

    m.def(
        "run_p5",
        [](const nb::list& weight_tensors, const nb::list& scale_tensors, uint32_t block_size,
           bool allow_permutations, size_t num_threads, bool evict_pages) {
            auto w_tds = wxray::list_to_tensor_descs(weight_tensors);
            auto s_tds = wxray::list_to_tensor_descs(scale_tensors);
            wxray::P5CouplingResult res;
            {
                nb::gil_scoped_release release;
                res = wxray::run_probe_p5(w_tds, s_tds, block_size, allow_permutations, num_threads, evict_pages);
            }
            nb::dict d;
            d["weight_dtype"] = res.weight_dtype;
            d["block_size"] = res.block_size;
            d["dead_weight_codes"] = res.dead_weight_codes;
            d["active_symbols_per_block_mean"] = res.active_symbols_per_block_mean;
            d["active_symbols_per_block_p50"] = res.active_symbols_per_block_p50;
            d["active_symbols_per_block_p95"] = res.active_symbols_per_block_p95;
            d["blocks_max_bin_le_3_pct"] = res.blocks_max_bin_le_3_pct;
            d["blocks_top_outliers_le_1_pct"] = res.blocks_top_outliers_le_1_pct;
            d["blocks_top_outliers_le_2_pct"] = res.blocks_top_outliers_le_2_pct;
            d["bimodal_effective_bpw"] = res.bimodal_effective_bpw;
            d["bimodal_est_savings_bpw"] = res.bimodal_est_savings_bpw;
            d["h_weight_given_scale_bpw"] = res.h_weight_given_scale_bpw;
            d["h_weight_given_scale_rel_col_bpw"] = res.h_weight_given_scale_rel_col_bpw;
            d["joint_2byte_h_bpw"] = res.joint_2byte_h_bpw;
            d["markov_h1_bpw"] = res.markov_h1_bpw;
            d["zero_density"] = res.zero_density;
            d["sparsity_2_4_rate"] = res.sparsity_2_4_rate;
            d["sparsity_4_8_rate"] = res.sparsity_4_8_rate;
            d["simd_16b_all_zero_rate"] = res.simd_16b_all_zero_rate;
            d["simd_32b_all_zero_rate"] = res.simd_32b_all_zero_rate;
            d["permutation_evaluated"] = res.permutation_evaluated;
            d["permuted_col_delta_savings_bpw"] = res.permuted_col_delta_savings_bpw;
            return d;
        },
        "weight_tensors"_a, "scale_tensors"_a, "block_size"_a = 32,
        "allow_permutations"_a = false, "num_threads"_a = 0, "evict_pages"_a = true);

    m.def(
        "run_p6",
        [](const nb::list& tensors, size_t num_threads, bool evict_pages) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::P6ConsensusResult res;
            {
                nb::gil_scoped_release release;
                res = wxray::run_probe_p6(tds, num_threads, evict_pages);
            }
            nb::dict d;
            d["has_moe_consensus"] = res.has_moe_consensus;
            d["raw_h0_bpw"] = res.raw_h0_bpw;
            d["sub_layer_col_mode_h0_bpw"] = res.sub_layer_col_mode_h0_bpw;
            d["sub_layer_consensus_2d_h0_bpw"] = res.sub_layer_consensus_2d_h0_bpw;
            d["after_col_mode_oob_k4"] = wxray::lut_point_to_dict(res.after_col_mode_oob_k4);
            d["after_col_mode_oob_k2"] = wxray::lut_point_to_dict(res.after_col_mode_oob_k2);
            d["after_consensus_2d_oob_k4"] = wxray::lut_point_to_dict(res.after_consensus_2d_oob_k4);
            d["after_consensus_2d_oob_k2"] = wxray::lut_point_to_dict(res.after_consensus_2d_oob_k2);
            d["has_sibling_coupling"] = res.has_sibling_coupling;
            d["sibling_exact_match_rate"] = res.sibling_exact_match_rate;
            d["sibling_diff_h0_bpw"] = res.sibling_diff_h0_bpw;
            d["sibling_mutual_info_bits"] = res.sibling_mutual_info_bits;
            d["anomaly_layers"] = res.anomaly_layers;
            nb::list traj;
            for (const auto& pt : res.layer_trajectory) {
                nb::dict td;
                td["layer_idx"] = pt.layer_idx;
                td["mean_h0_bpw"] = pt.mean_h0_bpw;
                td["active_p99"] = pt.active_p99;
                td["lut2_eps_p99"] = pt.lut2_eps_p99;
                td["is_anomaly"] = pt.is_anomaly;
                traj.append(td);
            }
            d["layer_trajectory"] = traj;
            return d;
        },
        "tensors"_a, "num_threads"_a = 0, "evict_pages"_a = true);

    m.def(
        "run_p7",
        [](const nb::list& tensors,
           const std::vector<std::string>& chunks,
           const std::vector<std::string>& filters,
           const std::vector<std::string>& codecs,
           const std::vector<std::string>& dict_modes,
           double disk_bw_gbps,
           uint32_t multi_threads,
           size_t max_eval_bytes) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::P7SweepConfig cfg;
            cfg.chunks = chunks;
            cfg.filters = filters;
            cfg.codecs = codecs;
            cfg.dict_modes = dict_modes;
            cfg.disk_bw_gbps = disk_bw_gbps;
            cfg.multi_threads = multi_threads;
            cfg.max_eval_bytes = max_eval_bytes;

            std::vector<wxray::CodecBenchmarkPoint> pts;
            {
                nb::gil_scoped_release release;
                pts = wxray::run_probe_p7(tds, cfg);
            }
            nb::list out;
            for (const auto& p : pts) {
                nb::dict d;
                d["chunk"] = p.chunk_label;
                d["chunk_bytes_avg"] = p.chunk_bytes_avg;
                d["filter"] = p.filter_name;
                d["codec"] = p.codec_name;
                d["dict"] = p.dict_mode;
                d["raw_bytes"] = p.raw_bytes;
                d["sampled_layers"] = p.sampled_layers;
                d["compressed_bytes"] = p.compressed_bytes;
                d["shared_dict_bytes"] = p.shared_dict_bytes;
                d["ratio"] = p.ratio;
                d["effective_bpw"] = p.effective_bpw;
                d["decomp_1t_gbps"] = p.decomp_1t_gbps;
                d["decomp_nt_gbps"] = p.decomp_nt_gbps;
                d["multi_threads"] = p.multi_threads;
                d["net_io_1t_gbps"] = p.net_io_1t_gbps;
                d["net_io_nt_gbps"] = p.net_io_nt_gbps;
                d["io_accelerating"] = p.io_accelerating;
                d["io_accelerating_nt"] = p.io_accelerating_nt;
                d["bit_exact_verified"] = p.bit_exact_verified;
                d["is_pareto"] = p.is_pareto;
                out.append(d);
            }
            return out;
        },
        "tensors"_a,
        "chunks"_a,
        "filters"_a,
        "codecs"_a,
        "dict_modes"_a,
        "disk_bw_gbps"_a = 7.5,
        "multi_threads"_a = 4,
        "max_eval_bytes"_a = 16ULL * 1024 * 1024);

    m.def(
        "run_p8",
        [](const nb::list& tensors, uint64_t seed, size_t num_threads, bool evict_pages) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::P8QuantAdvisorResult res;
            {
                nb::gil_scoped_release release;
                res = wxray::run_probe_p8(tds, seed, num_threads, evict_pages);
            }
            nb::dict d;
            d["is_floating_point"] = res.is_floating_point;
            d["evaluated_tensors"] = res.evaluated_tensors;
            d["evaluated_elements"] = res.evaluated_elements;
            d["non_finite_count"] = res.non_finite_count;
            d["rms_mean"] = res.rms_mean;
            d["mu_raw_mean"] = res.mu_raw_mean;
            d["mu_raw_max"] = res.mu_raw_max;
            d["mu_wht64_mean"] = res.mu_wht64_mean;
            d["mu_wht64_max"] = res.mu_wht64_max;
            d["kurtosis_raw_mean"] = res.kurtosis_raw_mean;
            d["kurtosis_raw_max"] = res.kurtosis_raw_max;
            d["kurtosis_wht64_mean"] = res.kurtosis_wht64_mean;
            d["hadamard_incoherence_gain"] = res.hadamard_incoherence_gain;
            d["col_norm_cv"] = res.col_norm_cv;
            d["row_norm_cv"] = res.row_norm_cv;
            d["col_max_over_median"] = res.col_max_over_median;
            d["row_max_over_median"] = res.row_max_over_median;
            d["stable_rank"] = res.stable_rank;
            d["svd_top32_energy_pct"] = res.svd_top32_energy_pct;
            d["sqnr2_rtn_db"] = res.sqnr2_rtn_db;
            d["sqnr2_awq_db"] = res.sqnr2_awq_db;
            d["sqnr2_gsq_db"] = res.sqnr2_gsq_db;
            d["sqnr2_stq_db"] = res.sqnr2_stq_db;
            d["sqnr2_svd32_db"] = res.sqnr2_svd32_db;
            d["sqnr3_rtn_db"] = res.sqnr3_rtn_db;
            d["sqnr3_gsq_db"] = res.sqnr3_gsq_db;
            d["sqnr3_stq_db"] = res.sqnr3_stq_db;
            d["sqnr4_rtn_db"] = res.sqnr4_rtn_db;
            d["sqnr4_gsq_db"] = res.sqnr4_gsq_db;
            d["sqnr4_rotated_db"] = res.sqnr4_rotated_db;
            d["channel_scaled_sqnr_db"] = res.channel_scaled_sqnr_db;
            d["rtn_sqnr_db"] = res.rtn_sqnr_db;
            d["rtn_index_h0_bpw"] = res.rtn_index_h0_bpw;
            d["rtn_fse_index_bpw"] = res.rtn_fse_index_bpw;
            d["recommended_method"] = res.recommended_method;
            d["rationale"] = res.rationale;
            return d;
        },
        "tensors"_a, "seed"_a = 1017, "num_threads"_a = 0, "evict_pages"_a = true);

    m.def(
        "run_sim",
        [](const nb::list& tensors, const nb::dict& spec_dict, bool evict_pages) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::SimPipelineSpec spec;
            spec.name = nb::cast<std::string>(spec_dict["name"]);
            if (spec_dict.contains("scope")) spec.scope = nb::cast<std::string>(spec_dict["scope"]);
            if (spec_dict.contains("shared_context_type"))
                spec.shared_context_type = nb::cast<std::string>(spec_dict["shared_context_type"]);
            if (spec_dict.contains("max_shared_bytes_per_layer"))
                spec.max_shared_bytes_per_layer = wxray::cast_nonneg_u64(spec_dict, "max_shared_bytes_per_layer");
            if (spec_dict.contains("max_escape_rate_p99"))
                spec.max_escape_rate_p99 = nb::cast<double>(spec_dict["max_escape_rate_p99"]);
            if (spec_dict.contains("max_static_escape_buffer_bytes"))
                spec.max_static_escape_buffer_bytes =
                    wxray::cast_nonneg_u64(spec_dict, "max_static_escape_buffer_bytes");
            if (spec_dict.contains("verify_sha256"))
                spec.verify_sha256 = nb::cast<bool>(spec_dict["verify_sha256"]);

            if (spec_dict.contains("stages")) {
                for (nb::handle sh : nb::cast<nb::list>(spec_dict["stages"])) {
                    auto sd = nb::cast<nb::dict>(sh);
                    wxray::SimStageSpec st;
                    st.op = nb::cast<std::string>(sd["op"]);
                    if (sd.contains("wrap")) st.wrap = nb::cast<std::string>(sd["wrap"]);
                    if (sd.contains("index_bits")) st.index_bits = wxray::cast_nonneg_u32(sd, "index_bits");
                    if (sd.contains("table_entries")) st.table_entries = wxray::cast_nonneg_u32(sd, "table_entries");
                    if (sd.contains("subtile_elements"))
                        st.subtile_elements = wxray::cast_nonneg_u32(sd, "subtile_elements");
                    if (sd.contains("escape_index_type"))
                        st.escape_index_type = nb::cast<std::string>(sd["escape_index_type"]);
                    if (sd.contains("escape_value_type"))
                        st.escape_value_type = nb::cast<std::string>(sd["escape_value_type"]);
                    if (sd.contains("escape_packing")) st.escape_packing = nb::cast<std::string>(sd["escape_packing"]);
                    if (sd.contains("tile_elements")) st.tile_elements = wxray::cast_nonneg_u32(sd, "tile_elements");
                    if (sd.contains("max_exceptions")) st.max_exceptions = wxray::cast_nonneg_u32(sd, "max_exceptions");
                    if (sd.contains("max_top_outliers"))
                        st.max_top_outliers = wxray::cast_nonneg_u32(sd, "max_top_outliers");
                    if (sd.contains("boundary_bytes")) st.boundary_bytes = wxray::cast_nonneg_u32(sd, "boundary_bytes");
                    spec.stages.push_back(std::move(st));
                }
            }

            wxray::SimReport rep;
            {
                nb::gil_scoped_release release;
                rep = wxray::run_pipeline_simulation(tds, spec, evict_pages);
            }
            nb::dict out;
            out["name"] = rep.name;
            out["evaluated_tensors"] = rep.evaluated_tensors;
            out["evaluated_units"] = rep.evaluated_units;
            out["raw_total_bytes"] = rep.raw_total_bytes;
            out["compressed_total_bytes"] = rep.compressed_total_bytes;
            out["primary_stream_bytes"] = rep.primary_stream_bytes;
            out["shared_context_bytes"] = rep.shared_context_bytes;
            out["metadata_header_bytes"] = rep.metadata_header_bytes;
            out["escape_sidecar_bytes"] = rep.escape_sidecar_bytes;
            out["alignment_padding_bytes"] = rep.alignment_padding_bytes;
            out["compression_ratio"] = rep.compression_ratio;
            out["effective_bpw"] = rep.effective_bpw;
            out["escape_rate_mean"] = rep.escape_rate_mean;
            out["escape_rate_p95"] = rep.escape_rate_p95;
            out["escape_rate_p99"] = rep.escape_rate_p99;
            out["max_escape_buffer_bytes_per_unit"] = rep.max_escape_buffer_bytes_per_unit;
            out["worst_unit_name"] = rep.worst_unit_name;
            out["max_actual_shared_bytes_per_layer"] = rep.max_actual_shared_bytes_per_layer;
            out["sha256_checked"] = rep.sha256_checked;
            out["sha256_parity_ok"] = rep.sha256_parity_ok;
            out["raw_sha256"] = rep.raw_sha256;
            out["decoded_sha256"] = rep.decoded_sha256;
            out["constraints_passed"] = rep.constraints_passed;
            out["constraint_failures"] = rep.constraint_failures;
            return out;
        },
        "tensors"_a, "spec_dict"_a, "evict_pages"_a = true);

    auto kernel_eval_to_dict = [](const wxray::KernelEvalResult& r) {
        nb::dict d;
        d["ok"] = r.ok;
        d["crashed"] = r.crashed;
        d["crash_signal"] = r.crash_signal;
        d["error_message"] = r.error_message;
        d["failed_tensor"] = r.failed_tensor;
        d["mismatch_index"] = r.mismatch_index;
        d["mismatch_row"] = r.mismatch_row;
        d["mismatch_col"] = r.mismatch_col;
        d["mismatch_lane32"] = r.mismatch_lane32;
        d["expected_byte"] = r.expected_byte;
        d["actual_byte"] = r.actual_byte;
        d["mismatch_is_escape"] = r.mismatch_is_escape;
        d["total_raw_bytes"] = r.total_raw_bytes;
        d["total_packed_bytes"] = r.total_packed_bytes;
        d["effective_bpw"] = r.effective_bpw;
        d["warm_unpack_gbps"] = r.warm_unpack_gbps;
        d["cold_unpack_gbps"] = r.cold_unpack_gbps;
        d["avg_unpack_us"] = r.avg_unpack_us;
        d["sha256_verified"] = r.sha256_verified;
        d["raw_sha256"] = r.raw_sha256;
        d["unpacked_sha256"] = r.unpacked_sha256;
        d["metal_gpu_available"] = r.metal_gpu_available;
        d["metal_device_name"] = r.metal_device_name;
        d["metal_simd_width"] = r.metal_simd_width;
        d["metal_max_threads_per_tg"] = r.metal_max_threads_per_tg;
        d["metal_static_tg_mem_bytes"] = r.metal_static_tg_mem_bytes;
        return d;
    };

    m.def(
        "evaluate_neon_dylib",
        [kernel_eval_to_dict](
            const std::string& dylib_path,
            const nb::list& tensors,
            bool use_shared_col_mode,
            bool run_benchmark,
            bool fork_isolate_parity) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::KernelEvalResult r;
            {
                nb::gil_scoped_release release;
                r = wxray::evaluate_neon_dylib(dylib_path, tds, use_shared_col_mode, run_benchmark, fork_isolate_parity);
            }
            return kernel_eval_to_dict(r);
        },
        "dylib_path"_a,
        "tensors"_a,
        "use_shared_col_mode"_a = true,
        "run_benchmark"_a = true,
        "fork_isolate_parity"_a = true);

    m.def(
        "evaluate_metal_kernel",
        [kernel_eval_to_dict](
            const std::string& packer_dylib_path,
            const std::string& metal_source,
            const std::string& kernel_fn_name,
            const nb::list& tensors,
            bool use_shared_col_mode,
            bool run_benchmark) {
            auto tds = wxray::list_to_tensor_descs(tensors);
            wxray::KernelEvalResult r;
            {
                nb::gil_scoped_release release;
                r = wxray::evaluate_metal_kernel(
                    packer_dylib_path, metal_source, kernel_fn_name, tds, use_shared_col_mode, run_benchmark);
            }
            return kernel_eval_to_dict(r);
        },
        "packer_dylib_path"_a,
        "metal_source"_a,
        "kernel_fn_name"_a,
        "tensors"_a,
        "use_shared_col_mode"_a = true,
        "run_benchmark"_a = true);
}
