#include "core/mmap_arena.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>

namespace wxray {

namespace {

constexpr uint8_t kEmptyZeroByte = 0;

void extract_mtime(const struct stat& st, int64_t& sec, int64_t& nsec) {
#ifdef __APPLE__
    sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
}

bool stat_matches_entry(const struct stat& st, const MappedFileEntry& e) {
    if (st.st_size < 0 || static_cast<size_t>(st.st_size) != e.file_size) return false;
    if (static_cast<uint64_t>(st.st_dev) != e.st_dev || static_cast<uint64_t>(st.st_ino) != e.st_ino) return false;
    int64_t sec = 0, nsec = 0;
    extract_mtime(st, sec, nsec);
    return sec == e.mtime_sec && nsec == e.mtime_nsec;
}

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

size_t os_page_size() {
    static const size_t kPageSize = []() -> size_t {
        long ps = ::sysconf(_SC_PAGESIZE);
        if (ps > 0 && (static_cast<size_t>(ps) & (static_cast<size_t>(ps) - 1)) == 0) {
            return static_cast<size_t>(ps);
        }
        return 4096;
    }();
    return kPageSize;
}

MappedFileEntry::~MappedFileEntry() {
    if (base && base != MAP_FAILED && file_size > 0) {
        ::munmap(base, file_size);
    }
}

MappedView::MappedView(std::shared_ptr<MappedFileEntry> entry, const uint8_t* ptr, size_t len, uint64_t file_offset)
    : entry_(std::move(entry)), ptr_(ptr), len_(len), file_offset_(file_offset) {}

void MappedView::evict_pages() const {
    const size_t page = os_page_size();
    if (!entry_ || !entry_->base || !ptr_ || len_ < page) return;
    uintptr_t start = reinterpret_cast<uintptr_t>(ptr_);
    uintptr_t end = start + len_;
    uintptr_t aligned_start = (start + page - 1) & ~(page - 1);
    uintptr_t aligned_end = end & ~(page - 1);
    if (aligned_end > aligned_start) {
        ::posix_madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, POSIX_MADV_DONTNEED);
    }
}

MmapArena::MmapArena(size_t max_cached_files) : max_cached_(std::max<size_t>(4, max_cached_files)) {
    ensure_raised_nofile_limit();
}

MmapArena& MmapArena::instance() {
    static MmapArena arena(512);
    return arena;
}

MappedView MmapArena::acquire(const std::string& path, uint64_t offset, uint64_t length, bool sequential) {
    struct stat cur_st {};
    if (::stat(path.c_str(), &cur_st) != 0) {
        throw std::runtime_error("Failed to stat file: " + path);
    }
    if (cur_st.st_size < 0 || !S_ISREG(cur_st.st_mode)) {
        throw std::runtime_error("Not a regular file: " + path);
    }

    std::shared_ptr<MappedFileEntry> entry;
    std::vector<std::shared_ptr<MappedFileEntry>> evicted;

    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(path);
        if (it != cache_.end()) {
            if (stat_matches_entry(cur_st, *it->second.entry)) {
                lru_order_.erase(it->second.lru_it);
                lru_order_.push_front(path);
                it->second.lru_it = lru_order_.begin();
                entry = it->second.entry;
            } else {
                evicted.push_back(std::move(it->second.entry));
                lru_order_.erase(it->second.lru_it);
                cache_.erase(it);
            }
        }
    }

    if (!entry) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open file: " + path);
        }
        struct stat fd_st {};
        if (::fstat(fd, &fd_st) != 0 || fd_st.st_size < 0 || !S_ISREG(fd_st.st_mode)) {
            ::close(fd);
            throw std::runtime_error("Failed to fstat regular file: " + path);
        }
        size_t fsize = static_cast<size_t>(fd_st.st_size);
        uint8_t* base = nullptr;
        if (fsize > 0) {
            void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("Failed to mmap file: " + path);
            }
            base = static_cast<uint8_t*>(mapped);
        }
        // POSIX keeps the mapping valid after close(fd), avoiding FD exhaustion across 100+ shard models.
        ::close(fd);

        auto fresh = std::make_shared<MappedFileEntry>();
        fresh->path = path;
        fresh->base = base;
        fresh->file_size = fsize;
        fresh->st_dev = static_cast<uint64_t>(fd_st.st_dev);
        fresh->st_ino = static_cast<uint64_t>(fd_st.st_ino);
        extract_mtime(fd_st, fresh->mtime_sec, fresh->mtime_nsec);

        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(path);
        if (it != cache_.end() && stat_matches_entry(fd_st, *it->second.entry)) {
            lru_order_.erase(it->second.lru_it);
            lru_order_.push_front(path);
            it->second.lru_it = lru_order_.begin();
            entry = it->second.entry;
            evicted.push_back(std::move(fresh));
        } else {
            if (it != cache_.end()) {
                evicted.push_back(std::move(it->second.entry));
                lru_order_.erase(it->second.lru_it);
                cache_.erase(it);
            }
            while (cache_.size() >= max_cached_ && !lru_order_.empty()) {
                const std::string victim = lru_order_.back();
                auto vit = cache_.find(victim);
                if (vit != cache_.end()) {
                    evicted.push_back(std::move(vit->second.entry));
                    cache_.erase(vit);
                }
                lru_order_.pop_back();
            }
            lru_order_.push_front(path);
            cache_.emplace(path, CacheItem{fresh, lru_order_.begin()});
            entry = std::move(fresh);
        }
    }

    // Evicted shared_ptrs drop outside `mu_` so `munmap` TLB shootdowns never block concurrent workers.
    evicted.clear();

    if (offset > entry->file_size || length > entry->file_size - offset) {
        throw std::invalid_argument(
            "Slice out of bounds for file: " + path + " (offset=" + std::to_string(offset) +
            ", length=" + std::to_string(length) + ", file_size=" + std::to_string(entry->file_size) + ")");
    }
    if (length == 0) {
        return MappedView(std::move(entry), &kEmptyZeroByte, 0, offset);
    }

    const uint8_t* slice_ptr = entry->base + offset;
    const size_t page = os_page_size();
    if (sequential && length >= page) {
        uintptr_t start = reinterpret_cast<uintptr_t>(slice_ptr) & ~(page - 1);
        uintptr_t end = (reinterpret_cast<uintptr_t>(slice_ptr) + length + page - 1) & ~(page - 1);
        end = std::min<uintptr_t>(end, reinterpret_cast<uintptr_t>(entry->base) + entry->file_size);
        if (end > start) {
            ::posix_madvise(reinterpret_cast<void*>(start), end - start, POSIX_MADV_SEQUENTIAL);
        }
    }
    return MappedView(std::move(entry), slice_ptr, static_cast<size_t>(length), offset);
}

void MmapArena::evict_prefix(const std::string& path_prefix) {
    if (path_prefix.empty()) return;
    std::vector<std::shared_ptr<MappedFileEntry>> evicted;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = cache_.begin(); it != cache_.end();) {
            if (it->first.rfind(path_prefix, 0) == 0) {
                evicted.push_back(std::move(it->second.entry));
                lru_order_.erase(it->second.lru_it);
                it = cache_.erase(it);
            } else {
                ++it;
            }
        }
    }
    evicted.clear();
}

void MmapArena::clear() {
    std::vector<std::shared_ptr<MappedFileEntry>> evicted;
    {
        std::lock_guard<std::mutex> lock(mu_);
        evicted.reserve(cache_.size());
        for (auto& kv : cache_) {
            evicted.push_back(std::move(kv.second.entry));
        }
        cache_.clear();
        lru_order_.clear();
    }
    evicted.clear();
}

TensorSample::TensorSample(const TensorDescriptor& td, size_t cap, size_t alignment, size_t max_runs)
    : view_(MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length,
                                          !cap || td.byte_length <= cap)) {
    if (!cap || view_.size() <= cap) return;
    max_runs = std::max<size_t>(1, max_runs);
    alignment = std::max<size_t>({alignment, logical_bit_width(td.dtype) / 8, 1});
    const size_t row = static_cast<size_t>((td.cols * logical_bit_width(td.dtype)) / 8);
    if (row && row <= cap && row % alignment == 0) alignment = row;
    // Bound random reads while retaining local contiguous runs for spatial statistics.
    run_bytes_ = std::max<size_t>(1, cap / alignment / max_runs) * alignment;
    if (run_bytes_ > cap) throw std::invalid_argument("Sample budget smaller than one aligned unit");
    source_runs_ = view_.size() / run_bytes_;
    if (source_runs_ == 0) return;
    size_t target_runs = std::min(source_runs_, cap / run_bytes_);
    buf_.resize(target_runs * run_bytes_);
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
        case LogicalDType::FP64:
        case LogicalDType::INT64:
        case LogicalDType::UINT64:
            return 64;
    }
    return 8;
}

uint64_t logical_element_count(uint64_t byte_length, LogicalDType dt) {
    uint32_t bits = logical_bit_width(dt);
    if (bits == 2) return byte_length * 4;
    if (bits == 4) return byte_length * 2;
    return byte_length / (bits / 8);
}

LogicalDType parse_logical_dtype(const std::string& s) {
    std::string low;
    low.reserve(s.size());
    for (unsigned char ch : s) low.push_back(static_cast<char>(std::tolower(ch)));

    if (low == "uint2" || low == "u2" || low == "int2" || low == "ternary2" || low == "gguf_tq2_0") {
        return LogicalDType::UINT2_PACKED_U8;
    }
    if (low == "e8m0" || low == "e8m0_u8") return LogicalDType::E8M0;
    if (low == "fp4_e2m1" || low == "f4_e2m1" || low == "f4" || low == "mxfp4" || low == "nvfp4") {
        return LogicalDType::FP4_E2M1_PACKED_U8;
    }
    if (low == "int4" || low == "i4" || low == "q4") return LogicalDType::INT4_PACKED_U8;
    if (low == "uint4" || low == "u4") return LogicalDType::UINT4_PACKED_U8;
    if (low == "fp8_e4m3" || low == "f8_e4m3") return LogicalDType::FP8_E4M3;
    if (low == "fp8_e5m2" || low == "f8_e5m2") return LogicalDType::FP8_E5M2;
    if (low == "bf16" || low == "bfloat16") return LogicalDType::BF16;
    if (low == "fp16" || low == "f16" || low == "float16") return LogicalDType::FP16;
    if (low == "fp32" || low == "f32" || low == "float32") return LogicalDType::FP32;
    if (low == "fp64" || low == "f64" || low == "float64") return LogicalDType::FP64;
    if (low == "int8" || low == "i8") return LogicalDType::INT8;
    if (low == "uint8" || low == "u8" || low == "bool") return LogicalDType::UINT8;
    if (low == "int16" || low == "i16") return LogicalDType::INT16;
    if (low == "uint16" || low == "u16") return LogicalDType::UINT16;
    if (low == "int32" || low == "i32") return LogicalDType::INT32;
    if (low == "uint32" || low == "u32") return LogicalDType::UINT32;
    if (low == "int64" || low == "i64") return LogicalDType::INT64;
    if (low == "uint64" || low == "u64") return LogicalDType::UINT64;
    if (low.rfind("gguf_", 0) == 0) {
        // Interleaved on-disk GGUF blocks passed to raw byte codecs (P7)
        return LogicalDType::UINT8;
    }
    throw std::invalid_argument("Unsupported logical_dtype: " + s);
}

}  // namespace wxray
