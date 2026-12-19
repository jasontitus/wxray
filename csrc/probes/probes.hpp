#pragma once

#include "core/mmap_arena.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace wxray {

struct LutPointStats {
    uint32_t k_entries = 0;
    uint32_t index_bits = 0;
    bool in_band = false;
    double escape_rate_mean = 0.0;
    double escape_rate_p50 = 0.0;
    double escape_rate_p95 = 0.0;
    double escape_rate_p99 = 0.0;
    uint64_t max_escapes_elements = 0;
    std::string worst_tensor;
    double effective_bpw = 0.0;
    double simd32_prob_any_escape = 0.0;
    double simd32_effective_bpw = 0.0;
};

struct P1BitplaneResult {
    uint32_t physical_bit_width = 8;
    uint32_t bit_width = 8;
    std::vector<double> plane_one_prob;
    std::vector<double> plane_entropy;
    std::vector<double> zero_run_mean;
    std::vector<double> one_run_mean;
    std::vector<std::vector<double>> mutual_info;
    uint32_t top_mi_bit_a = 0;
    uint32_t top_mi_bit_b = 0;
    double top_mi_bits = 0.0;
    uint32_t constant_msb_prefix_bits = 0;
    double constant_msb_coverage = 0.0;
    double sign_entropy_bits = 0.0;
    double exponent_entropy_bits = 0.0;
    double mantissa_entropy_bits = 0.0;
    std::vector<double> byte_plane_h0_bits;
    std::vector<double> exponent_lut_bpw;  // 3 and 4 bits, including framing
    uint64_t evaluated_bytes = 0;
};

struct P2SupportResult {
    std::vector<uint32_t> constant_low_bytes;  // least significant first
    uint32_t symbol_space = 256;
    uint32_t global_min = 0;
    uint32_t global_max = 0;
    uint32_t active_codepoints_global = 0;
    uint32_t dead_codepoints_global = 0;
    std::vector<std::string> dead_code_examples;
    uint64_t neg_zero_count = 0;
    uint64_t nan_count = 0;
    uint64_t subnormal_count = 0;
    int32_t min_exponent = 0;
    int32_t max_exponent = 0;
    uint32_t active_exponent_count = 0;
    uint32_t gcd_step = 1;
    uint32_t base_offset = 0;
    uint32_t active_per_tensor_p50 = 0;
    uint32_t active_per_tensor_p95 = 0;
    uint32_t active_per_tensor_p99 = 0;
    uint32_t active_per_tensor_max = 0;
    std::string max_active_tensor;
    uint64_t cacheline_128b_slack_bytes = 0;
    uint64_t page_16k_slack_bytes = 0;
    uint64_t unaligned_16k_offset_tensors = 0;
};

struct P3LutResult {
    double global_h0_bpw = 0.0;
    double per_tensor_h0_mean_bpw = 0.0;
    double tile128_oob_2bit_bpw = 0.0;
    double tile1024_oob_2bit_bpw = 0.0;
    std::vector<LutPointStats> oob_curves;     // K in {2, 4, 8, 16, 32, 64, 128}
    std::vector<LutPointStats> inband_curves;  // K in {1, 3, 7, 15, 31, 63, 127}
};

struct P1P2P3CombinedResult {
    P1BitplaneResult p1;
    P2SupportResult p2;
    P3LutResult p3;
};

struct PforTileStats {
    std::string tile_label;
    double for_bpw = 0.0;
    double pfor_m1_bpw = 0.0;
    double pfor_m2_bpw = 0.0;
};

struct P4SpatialResult {
    double raw_h0_bpw = 0.0;
    double sub_row_mode_h0_bpw = 0.0;
    double sub_col_mode_h0_bpw = 0.0;
    double sub_rank1_mode_h0_bpw = 0.0;
    double row_delta_zigzag_h0_bpw = 0.0;
    double col_delta_zigzag_h0_bpw = 0.0;
    double row_zero_delta_rate = 0.0;
    double col_zero_delta_rate = 0.0;
    double row_xor_mean_hamming = 0.0;
    double col_xor_mean_hamming = 0.0;
    std::vector<PforTileStats> tiled_pfor;
};

struct P5CouplingResult {
    std::string weight_dtype;
    uint32_t block_size = 32;
    std::vector<std::string> dead_weight_codes;
    double active_symbols_per_block_mean = 0.0;
    uint32_t active_symbols_per_block_p50 = 0;
    uint32_t active_symbols_per_block_p95 = 0;
    double blocks_max_bin_le_3_pct = 0.0;
    double blocks_top_outliers_le_1_pct = 0.0;
    double blocks_top_outliers_le_2_pct = 0.0;
    double bimodal_effective_bpw = 4.0;
    double bimodal_est_savings_bpw = 0.0;
    double h_weight_given_scale_bpw = 0.0;
    double h_weight_given_scale_rel_col_bpw = 0.0;
    double joint_2byte_h_bpw = 0.0;
    double markov_h1_bpw = 0.0;
    double zero_density = 0.0;
    double sparsity_2_4_rate = 0.0;
    double sparsity_4_8_rate = 0.0;
    double simd_16b_all_zero_rate = 0.0;
    double simd_32b_all_zero_rate = 0.0;
    bool permutation_evaluated = false;
    double permuted_col_delta_savings_bpw = 0.0;
};

struct LayerTrajectoryPoint {
    int32_t layer_idx = 0;
    double mean_h0_bpw = 0.0;
    uint32_t active_p99 = 0;
    double lut2_eps_p99 = 0.0;
    bool is_anomaly = false;
};

struct P6ConsensusResult {
    bool has_moe_consensus = false;
    double raw_h0_bpw = 0.0;
    double sub_layer_col_mode_h0_bpw = 0.0;
    double sub_layer_consensus_2d_h0_bpw = 0.0;
    LutPointStats after_col_mode_oob_k4;
    LutPointStats after_col_mode_oob_k2;
    LutPointStats after_consensus_2d_oob_k4;
    LutPointStats after_consensus_2d_oob_k2;
    bool has_sibling_coupling = false;
    double sibling_exact_match_rate = 0.0;
    double sibling_diff_h0_bpw = 0.0;
    double sibling_mutual_info_bits = 0.0;
    std::vector<LayerTrajectoryPoint> layer_trajectory;
    std::vector<int32_t> anomaly_layers;
};

P1P2P3CombinedResult run_probes_p1_p2_p3(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads = 0,
    bool evict_pages = true);

P4SpatialResult run_probe_p4(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads = 0,
    bool evict_pages = true);

P5CouplingResult run_probe_p5(
    const std::vector<TensorDescriptor>& weight_tensors,
    const std::vector<TensorDescriptor>& scale_tensors,
    uint32_t block_size = 32,
    bool allow_permutations = false,
    size_t num_threads = 0,
    bool evict_pages = true);

P6ConsensusResult run_probe_p6(
    const std::vector<TensorDescriptor>& tensors,
    size_t num_threads = 0,
    bool evict_pages = true);

}  // namespace wxray
