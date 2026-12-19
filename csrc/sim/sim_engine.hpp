#pragma once

#include "core/mmap_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wxray {

// Shared sizing for the simulator and histogram-based exponent estimates.
size_t lut_header_bytes(size_t entries, size_t subtiles);
size_t lut_aligned_escape_bytes(size_t index_bytes, size_t value_bytes);
size_t exponent_lut_bytes(size_t elements, size_t element_bytes, unsigned bits, size_t escapes);

struct SimStageSpec {
    std::string op;
    std::string wrap = "uint8";
    uint32_t index_bits = 2;
    uint32_t table_entries = 4;
    uint32_t subtile_elements = 65536;
    std::string escape_index_type = "uint16";
    std::string escape_value_type = "uint8";
    std::string escape_packing = "soa_aligned_16b";
    uint32_t tile_elements = 128;
    uint32_t max_exceptions = 2;
    uint32_t max_top_outliers = 2;
    uint32_t boundary_bytes = 128;
};

struct SimPipelineSpec {
    std::string name;
    std::string scope = "per_expert";                  // per_tensor | per_expert
    std::string shared_context_type = "none";          // none | per_layer_role_col_mode | per_layer_role_consensus_2d
    uint64_t max_shared_bytes_per_layer = 0;           // 0 = unconstrained
    std::vector<SimStageSpec> stages;
    double max_escape_rate_p99 = -1.0;                 // <0 = unconstrained
    uint64_t max_static_escape_buffer_bytes = 0;       // 0 = unconstrained
    bool verify_sha256 = true;
};

struct SimReport {
    std::string name;
    uint64_t evaluated_tensors = 0;
    uint64_t evaluated_units = 0;
    uint64_t raw_total_bytes = 0;
    uint64_t compressed_total_bytes = 0;
    uint64_t primary_stream_bytes = 0;
    uint64_t shared_context_bytes = 0;
    uint64_t metadata_header_bytes = 0;
    uint64_t escape_sidecar_bytes = 0;
    uint64_t alignment_padding_bytes = 0;
    double compression_ratio = 1.0;
    double effective_bpw = 8.0;
    double escape_rate_mean = 0.0;
    double escape_rate_p95 = 0.0;
    double escape_rate_p99 = 0.0;
    uint64_t max_escape_buffer_bytes_per_unit = 0;
    std::string worst_unit_name;
    uint64_t max_actual_shared_bytes_per_layer = 0;
    bool sha256_checked = false;
    bool sha256_parity_ok = false;
    std::string raw_sha256;
    std::string decoded_sha256;
    bool constraints_passed = true;
    std::vector<std::string> constraint_failures;
};

SimReport run_pipeline_simulation(
    const std::vector<TensorDescriptor>& tensors,
    const SimPipelineSpec& spec,
    bool evict_pages = true);

}  // namespace wxray
