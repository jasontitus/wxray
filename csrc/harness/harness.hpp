#pragma once

#include "core/mmap_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace wxray {

std::mutex& dl_and_fork_mutex();

struct KernelEvalResult {
    bool ok = false;
    bool crashed = false;
    int crash_signal = 0;
    std::string error_message;

    // Parity diagnostics
    std::string failed_tensor;
    int64_t mismatch_index = -1;
    uint32_t mismatch_row = 0;
    uint32_t mismatch_col = 0;
    uint32_t mismatch_lane32 = 0;
    uint8_t expected_byte = 0;
    uint8_t actual_byte = 0;
    bool mismatch_is_escape = false;

    // Compression & speed metrics
    uint64_t total_raw_bytes = 0;
    uint64_t total_packed_bytes = 0;
    double effective_bpw = 8.0;
    double warm_unpack_gbps = 0.0;
    double cold_unpack_gbps = 0.0;
    double avg_unpack_us = 0.0;
    bool sha256_verified = false;
    std::string raw_sha256;
    std::string unpacked_sha256;

    // Metal pipeline diagnostics
    bool metal_gpu_available = false;
    std::string metal_device_name;
    uint32_t metal_simd_width = 0;
    uint32_t metal_max_threads_per_tg = 0;
    uint32_t metal_static_tg_mem_bytes = 0;
};

KernelEvalResult evaluate_neon_dylib(
    const std::string& dylib_path,
    const std::vector<TensorDescriptor>& tensors,
    bool use_shared_col_mode = true,
    bool run_benchmark = true,
    bool fork_isolate_parity = true);

KernelEvalResult evaluate_metal_kernel(
    const std::string& packer_dylib_path,
    const std::string& metal_source,
    const std::string& kernel_fn_name,
    const std::vector<TensorDescriptor>& tensors,
    bool use_shared_col_mode = true,
    bool run_benchmark = true);

}  // namespace wxray
