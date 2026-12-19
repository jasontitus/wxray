#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace wxray {

enum class LogicalDType : uint8_t {
    UINT8 = 0,
    INT8 = 1,
    E8M0 = 2,
    FP8_E4M3 = 3,
    FP8_E5M2 = 4,
    FP4_E2M1_PACKED_U8 = 5,   // 2 nibbles per uint8 (low nibble = elem 2i, high = 2i+1)
    INT4_PACKED_U8 = 6,
    UINT4_PACKED_U8 = 7,
    BF16 = 8,
    FP16 = 9,
    FP32 = 10,
    INT16 = 11,
    UINT16 = 12,
    INT32 = 13,
    UINT32 = 14,
    UINT2_PACKED_U8 = 15,     // 4 2-bit values per uint8 (bits [1:0], [3:2], [5:4], [7:6])
};

struct TensorDescriptor {
    std::string name;
    std::string shard_path;
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;
    uint64_t rows = 1;
    uint64_t cols = 1;
    LogicalDType dtype = LogicalDType::UINT8;
    int32_t layer_idx = -1;
    int32_t expert_idx = -1;
    std::string role;
    uint64_t sample_cap = 0;  // P1-P3 only. Keep the physical extent for independently bounded probes.
};

struct MappedFileEntry {
    std::string path;
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    ~MappedFileEntry();
};

class MappedView {
public:
    MappedView() = default;
    MappedView(std::shared_ptr<MappedFileEntry> entry, const uint8_t* ptr, size_t len, uint64_t file_offset);

    const uint8_t* data() const { return ptr_; }
    size_t size() const { return len_; }
    uint64_t file_offset() const { return file_offset_; }
    bool valid() const { return ptr_ != nullptr; }

    // Advises kernel to drop clean pages backing interior 16KB-aligned pages of this slice.
    void evict_pages() const;

private:
    std::shared_ptr<MappedFileEntry> entry_;
    const uint8_t* ptr_ = nullptr;
    size_t len_ = 0;
    uint64_t file_offset_ = 0;
};

class MmapArena {
public:
    explicit MmapArena(size_t max_cached_files = 64);
    ~MmapArena() = default;

    static MmapArena& instance();

    MappedView acquire(const std::string& path, uint64_t offset, uint64_t length, bool sequential = true);
    void clear();

private:
    size_t max_cached_;
    std::mutex mu_;
    std::list<std::string> lru_order_;
    struct CacheItem {
        std::shared_ptr<MappedFileEntry> entry;
        std::list<std::string>::iterator lru_it;
    };
    std::unordered_map<std::string, CacheItem> cache_;
};

// Gather bounded, evenly spaced runs of whole rows. Uncapped reads stay zero-copy.
// Keep the mapping to physical offsets so P5 reads the scale for the same block.
class TensorSample {
public:
    TensorSample(const TensorDescriptor& td, size_t cap, size_t alignment = 1);
    const uint8_t* data() const { return buf_.empty() ? view_.data() : buf_.data(); }
    size_t size() const { return buf_.empty() ? view_.size() : buf_.size(); }
    size_t source_offset(size_t offset) const;
    void evict_pages() const { view_.evict_pages(); }

private:
    MappedView view_;
    std::vector<uint8_t> buf_;
    size_t run_bytes_ = 0;
    size_t source_runs_ = 0;
};

uint32_t logical_bit_width(LogicalDType dt);
uint64_t logical_element_count(uint64_t byte_length, LogicalDType dt);
LogicalDType parse_logical_dtype(const std::string& s);

}  // namespace wxray
