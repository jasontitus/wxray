#pragma once

#include "core/mmap_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wxray {

struct CodecBenchmarkPoint {
    std::string chunk_label;
    uint64_t chunk_bytes_avg = 0;
    std::string filter_name;
    std::string codec_name;
    std::string dict_mode;
    uint64_t raw_bytes = 0;
    std::vector<int32_t> sampled_layers;
    uint64_t compressed_bytes = 0;       // Includes amortized shared dict/table bytes
    uint64_t shared_dict_bytes = 0;
    double ratio = 1.0;
    double effective_bpw = 8.0;
    double decomp_1t_gbps = 0.0;
    double decomp_nt_gbps = 0.0;
    uint32_t multi_threads = 4;
    double net_io_1t_gbps = 0.0;
    double net_io_nt_gbps = 0.0;
    bool io_accelerating = false;
    bool io_accelerating_nt = false;
    bool bit_exact_verified = false;
    bool is_pareto = false;
};

struct P7SweepConfig {
    std::vector<std::string> chunks = {"16k", "expert", "layer"};
    std::vector<std::string> filters = {"raw", "field_split", "byte_shuffle", "bitshuffle", "col_xor"};
    std::vector<std::string> codecs = {"lz4", "lzbitmap", "lzfse", "huf0", "fse", "turbopfor", "zstd1", "zstd3", "zstd19"};
    std::vector<std::string> dict_modes = {"none", "layer_zdict", "consensus_prefix", "layer_shared_table"};
    double disk_bw_gbps = 7.5;
    uint32_t multi_threads = 4;
    size_t max_eval_bytes = 16ULL * 1024 * 1024;
};

std::vector<CodecBenchmarkPoint> run_probe_p7(
    const std::vector<TensorDescriptor>& tensors,
    const P7SweepConfig& cfg);

// Measure and verify independently framed 16 KiB index chunks for P8.
size_t measured_fse_bytes(const std::vector<uint8_t>& indices);

// Exposed filter & codec single-buffer roundtrip helper for deterministic unit tests.
std::vector<uint8_t> test_filter_codec_roundtrip(
    const uint8_t* data,
    size_t len,
    size_t stride_cols,
    uint32_t elem_bits,
    const std::string& filter_name,
    const std::string& codec_name);

}  // namespace wxray
