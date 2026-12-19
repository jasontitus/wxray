#include "core/mmap_arena.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace wxray {

namespace {
constexpr size_t kApplePageSize = 16384;

void ensure_raised_nofile_limit() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        struct rlimit rl {};
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
            rlim_t target = 4096;
            if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) {
                target = rl.rlim_max;
            }
            if (rl.rlim_cur < target) {
                rl.rlim_cur = target;
                setrlimit(RLIMIT_NOFILE, &rl);
            }
        }
    });
}
}  // namespace

MappedFileEntry::~MappedFileEntry() {
    if (base && base != MAP_FAILED && file_size > 0) {
        munmap(base, file_size);
    }
    if (fd >= 0) {
        close(fd);
    }
}

MappedView::MappedView(std::shared_ptr<MappedFileEntry> entry, const uint8_t* ptr, size_t len, uint64_t file_offset)
    : entry_(std::move(entry)), ptr_(ptr), len_(len), file_offset_(file_offset) {}

void MappedView::evict_pages() const {
    if (!entry_ || !ptr_ || len_ < kApplePageSize) return;
    uintptr_t start = reinterpret_cast<uintptr_t>(ptr_);
    uintptr_t end = start + len_;
    uintptr_t aligned_start = (start + kApplePageSize - 1) & ~(kApplePageSize - 1);
    uintptr_t aligned_end = end & ~(kApplePageSize - 1);
    if (aligned_end > aligned_start) {
        posix_madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, POSIX_MADV_DONTNEED);
    }
}

MmapArena::MmapArena(size_t max_cached_files) : max_cached_(std::max<size_t>(4, max_cached_files)) {
    ensure_raised_nofile_limit();
}

MmapArena& MmapArena::instance() {
    static MmapArena arena(64);
    return arena;
}

MappedView MmapArena::acquire(const std::string& path, uint64_t offset, uint64_t length, bool sequential) {
    std::shared_ptr<MappedFileEntry> entry;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(path);
        if (it != cache_.end()) {
            lru_order_.erase(it->second.lru_it);
            lru_order_.push_front(path);
            it->second.lru_it = lru_order_.begin();
            entry = it->second.entry;
        } else {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) {
                throw std::runtime_error("Failed to open file: " + path);
            }
            struct stat st {};
            if (fstat(fd, &st) != 0) {
                ::close(fd);
                throw std::runtime_error("Failed to stat file: " + path);
            }
            size_t fsize = static_cast<size_t>(st.st_size);
            uint8_t* base = nullptr;
            if (fsize > 0) {
                void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped == MAP_FAILED) {
                    ::close(fd);
                    throw std::runtime_error("Failed to mmap file: " + path);
                }
                base = static_cast<uint8_t*>(mapped);
            }
            entry = std::make_shared<MappedFileEntry>();
            entry->path = path;
            entry->fd = fd;
            entry->base = base;
            entry->file_size = fsize;

            while (cache_.size() >= max_cached_ && !lru_order_.empty()) {
                const std::string& victim = lru_order_.back();
                cache_.erase(victim);
                lru_order_.pop_back();
            }
            lru_order_.push_front(path);
            cache_.emplace(path, CacheItem{entry, lru_order_.begin()});
        }
    }

    if (offset + length > entry->file_size) {
        throw std::out_of_range("Slice out of bounds for file: " + path);
    }
    const uint8_t* slice_ptr = entry->base + offset;
    if (sequential && length >= kApplePageSize) {
        uintptr_t start = reinterpret_cast<uintptr_t>(slice_ptr) & ~(kApplePageSize - 1);
        uintptr_t end = (reinterpret_cast<uintptr_t>(slice_ptr) + length + kApplePageSize - 1) & ~(kApplePageSize - 1);
        end = std::min<uintptr_t>(end, reinterpret_cast<uintptr_t>(entry->base) + entry->file_size);
        if (end > start) {
            posix_madvise(reinterpret_cast<void*>(start), end - start, POSIX_MADV_SEQUENTIAL);
        }
    }
    return MappedView(std::move(entry), slice_ptr, static_cast<size_t>(length), offset);
}

void MmapArena::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    cache_.clear();
    lru_order_.clear();
}

TensorSample::TensorSample(const TensorDescriptor& td, size_t cap, size_t alignment)
    : view_(MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length,
                                        !cap || td.byte_length <= cap)) {
    if (!cap || view_.size() <= cap) return;
    alignment = std::max<size_t>({alignment, logical_bit_width(td.dtype) / 8, 1});
    const size_t row = td.cols * logical_bit_width(td.dtype) / 8;
    if (row && row <= cap && row % alignment == 0) alignment = row;
    // Bound random reads, retaining local runs for spatial statistics.
    run_bytes_ = std::max<size_t>(1, cap / alignment / 256) * alignment;
    if (run_bytes_ > cap) throw std::invalid_argument("Sample budget smaller than one aligned unit");
    source_runs_ = view_.size() / run_bytes_;
    buf_.resize(cap / run_bytes_ * run_bytes_);
    for (size_t offset = 0; offset < buf_.size(); offset += run_bytes_) {
        std::memcpy(buf_.data() + offset, view_.data() + source_offset(offset), run_bytes_);
    }
}

size_t TensorSample::source_offset(size_t offset) const {
    if (buf_.empty()) return offset;
    size_t run = offset / run_bytes_;
    size_t selected = stratified_index(run, buf_.size() / run_bytes_, source_runs_);
    return selected * run_bytes_ + offset % run_bytes_;
}

uint32_t logical_bit_width(LogicalDType dt) {
    switch (dt) {
        case LogicalDType::UINT2_PACKED_U8:
            return 2;
        case LogicalDType::FP4_E2M1_PACKED_U8:
        case LogicalDType::INT4_PACKED_U8:
        case LogicalDType::UINT4_PACKED_U8:
            return 4;
        case LogicalDType::UINT8:
        case LogicalDType::INT8:
        case LogicalDType::E8M0:
        case LogicalDType::FP8_E4M3:
        case LogicalDType::FP8_E5M2:
            return 8;
        case LogicalDType::BF16:
        case LogicalDType::FP16:
        case LogicalDType::INT16:
        case LogicalDType::UINT16:
            return 16;
        case LogicalDType::FP32:
        case LogicalDType::INT32:
        case LogicalDType::UINT32:
            return 32;
    }
    return 8;
}

uint64_t logical_element_count(uint64_t byte_length, LogicalDType dt) {
    uint32_t bits = logical_bit_width(dt);
    if (bits == 2) return byte_length * 4;
    if (bits == 4) return byte_length * 2;
    return (byte_length * 8) / bits;
}

LogicalDType parse_logical_dtype(const std::string& s) {
    if (s == "uint2" || s == "u2" || s == "int2" || s == "ternary2") return LogicalDType::UINT2_PACKED_U8;
    if (s == "e8m0" || s == "e8m0_u8") return LogicalDType::E8M0;
    if (s == "fp4_e2m1" || s == "mxfp4" || s == "nvfp4") return LogicalDType::FP4_E2M1_PACKED_U8;
    if (s == "int4" || s == "q4") return LogicalDType::INT4_PACKED_U8;
    if (s == "uint4" || s == "u4") return LogicalDType::UINT4_PACKED_U8;
    if (s == "fp8_e4m3" || s == "F8_E4M3") return LogicalDType::FP8_E4M3;
    if (s == "fp8_e5m2" || s == "F8_E5M2") return LogicalDType::FP8_E5M2;
    if (s == "bf16" || s == "BF16") return LogicalDType::BF16;
    if (s == "fp16" || s == "F16") return LogicalDType::FP16;
    if (s == "fp32" || s == "F32") return LogicalDType::FP32;
    if (s == "int8" || s == "I8") return LogicalDType::INT8;
    if (s == "int16" || s == "I16") return LogicalDType::INT16;
    if (s == "uint16" || s == "U16") return LogicalDType::UINT16;
    if (s == "int32" || s == "I32") return LogicalDType::INT32;
    if (s == "uint32" || s == "U32") return LogicalDType::UINT32;
    return LogicalDType::UINT8;
}

}  // namespace wxray
