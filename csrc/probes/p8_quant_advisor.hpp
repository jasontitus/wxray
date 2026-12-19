#pragma once

#include "core/mmap_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace wxray {

struct P8QuantAdvisorResult {
    bool is_floating_point = false;
    uint64_t evaluated_tensors = 0;
    uint64_t evaluated_elements = 0;
    uint64_t non_finite_count = 0;
    double rms_mean = 0.0;

    // STQ / QuIP# / SpinQuant Hadamard incoherence & tail kurtosis
    double mu_raw_mean = 0.0;
    double mu_raw_max = 0.0;
    double mu_wht64_mean = 0.0;
    double mu_wht64_max = 0.0;
    double kurtosis_raw_mean = 0.0;
    double kurtosis_raw_max = 0.0;
    double kurtosis_wht64_mean = 0.0;
    double hadamard_incoherence_gain = 1.0;

    // GPTQ --actorder / AWQ channel-axis outlier asymmetry
    double col_norm_cv = 0.0;
    double row_norm_cv = 0.0;
    double col_max_over_median = 1.0;
    double row_max_over_median = 1.0;

    // SVDQuant randomized subspace spectral concentration (up to 256x512 subblock)
    double stable_rank = 0.0;
    double svd_top32_energy_pct = 0.0;

    // Empirical quantization SQNR (dB, 10*log10(||W||^2 / ||W - W_hat||^2)) across methods & bit-widths
    double sqnr2_rtn_db = 0.0;
    double sqnr2_awq_db = 0.0;
    double sqnr2_gsq_db = 0.0;
    double sqnr2_stq_db = 0.0;
    double sqnr2_svd32_db = 0.0;

    double sqnr3_rtn_db = 0.0;
    double sqnr3_gsq_db = 0.0;
    double sqnr3_stq_db = 0.0;

    double sqnr4_rtn_db = 0.0;
    double sqnr4_gsq_db = 0.0;
    double sqnr4_rotated_db = 0.0;
    std::map<std::string, double> channel_scaled_sqnr_db;
    std::map<std::string, double> rtn_sqnr_db;
    std::map<std::string, double> rtn_index_h0_bpw;
    std::map<std::string, double> rtn_fse_index_bpw;

    std::string recommended_method;
    std::string rationale;
};

P8QuantAdvisorResult run_probe_p8(
    const std::vector<TensorDescriptor>& tensors,
    uint64_t seed = 1017,
    size_t num_threads = 0,
    bool evict_pages = true);

}  // namespace wxray
