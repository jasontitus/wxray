#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace wxray {

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);
std::string sha256_hex(const uint8_t* data, size_t len);

class Sha256Streamer {
public:
    Sha256Streamer();
    void update(const uint8_t* data, size_t len);
    std::array<uint8_t, 32> finish_bytes();
    std::string finish_hex();

private:
    void process_block(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t total_bytes_ = 0;
    size_t buf_len_ = 0;
    uint8_t buf_[64];
    bool finalized_ = false;
    std::array<uint8_t, 32> digest_{};
};

}  // namespace wxray
