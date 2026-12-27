#include "sim/sim_engine.hpp"
#include "core/sha256.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace wxray {

namespace {

inline size_t align_up(size_t val, size_t boundary) {
    if (boundary <= 1) return val;
    size_t rem = val % boundary;
    return rem == 0 ? val : (val + boundary - rem);
}

template <typename T>
T vec_quantile(std::vector<T> v, double q) {
    if (v.empty()) return T{};
    size_t idx = static_cast<size_t>(std::llround(q * static_cast<double>(v.size() - 1)));
    idx = std::min(idx, v.size() - 1);
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[idx];
}

struct EncodedTensorPacket {
    std::vector<uint8_t> primary;
    std::vector<uint8_t> header;
    std::vector<uint8_t> escape_idx_buf;
    std::vector<uint8_t> escape_val_buf;
    uint64_t num_escapes = 0;
    uint64_t escape_buffer_bytes = 0;
    uint64_t pad_bytes = 0;
    uint8_t codec_kind = 0;  // 0=raw, 1=lut_oob, 2=lut_inband, 3=bimodal_fp4, 4=pfor_tiled
};

// Bitstream writer/reader for variable/sub-byte packing
struct BitWriter {
    std::vector<uint8_t> buf;
    uint64_t bit_len = 0;

    void put_bits(uint32_t val, uint32_t nbits) {
        for (uint32_t b = 0; b < nbits; ++b) {
            size_t byte_i = static_cast<size_t>(bit_len >> 3);
            uint32_t bit_i = static_cast<uint32_t>(bit_len & 7);
            if (byte_i >= buf.size()) buf.push_back(0);
            if ((val >> b) & 1U) {
                buf[byte_i] |= static_cast<uint8_t>(1U << bit_i);
            }
            bit_len++;
        }
    }
};

struct BitReader {
    const uint8_t* data = nullptr;
    size_t byte_len = 0;
    uint64_t bit_pos = 0;

    uint32_t get_bits(uint32_t nbits) {
        uint32_t out = 0;
        for (uint32_t b = 0; b < nbits; ++b) {
            size_t byte_i = static_cast<size_t>(bit_pos >> 3);
            uint32_t bit_i = static_cast<uint32_t>(bit_pos & 7);
            if (byte_i < byte_len && ((data[byte_i] >> bit_i) & 1U)) {
                out |= (1U << b);
            }
            bit_pos++;
        }
        return out;
    }
};

EncodedTensorPacket encode_lut_oob(const std::vector<uint8_t>& syms, const SimStageSpec& st) {
    EncodedTensorPacket pkt{};
    pkt.codec_kind = 1;
    size_t N = syms.size();
    uint32_t k_bits = std::clamp<uint32_t>(st.index_bits, 1, 4);
    uint32_t K = std::min<uint32_t>(st.table_entries ? st.table_entries : (1U << k_bits), 1U << k_bits);
    uint32_t subtile = st.subtile_elements ? st.subtile_elements : 65536;

    // Histogram -> top-K symbols
    uint64_t hist[256] = {0};
    for (uint8_t v : syms) hist[v]++;
    std::vector<std::pair<uint64_t, uint8_t>> order;
    for (uint32_t v = 0; v < 256; ++v) {
        if (hist[v] > 0) order.emplace_back(hist[v], static_cast<uint8_t>(v));
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<uint8_t> lut(K, 0);
    int16_t sym_to_code[256];
    std::fill(std::begin(sym_to_code), std::end(sym_to_code), int16_t(-1));
    for (uint32_t i = 0; i < K && i < order.size(); ++i) {
        lut[i] = order[i].second;
        sym_to_code[lut[i]] = static_cast<int16_t>(i);
    }

    // Pack dense k-bit stream (supports non-power-of-two k_bits such as 3 bits across byte boundaries)
    pkt.primary.assign((N * k_bits + 7) / 8, 0);

    size_t n_subtiles = (N + subtile - 1) / subtile;
    // Header layout: [uint32 K][K bytes LUT][(n_subtiles + 1) * uint32 escape_offsets]
    pkt.header.resize(lut_header_bytes(K, n_subtiles), 0);
    std::memcpy(pkt.header.data(), &K, 4);
    std::memcpy(pkt.header.data() + 4, lut.data(), K);
    auto write_sub_offset = [&](size_t idx, uint32_t val) {
        std::memcpy(pkt.header.data() + 4 + K + idx * 4, &val, 4);
    };

    bool use_u32_idx = (st.escape_index_type == "uint32" || subtile > 65536);
    std::vector<uint16_t> esc_u16;
    std::vector<uint32_t> esc_u32;
    std::vector<uint8_t> esc_vals;

    uint32_t running_esc = 0;
    for (size_t st_i = 0; st_i < n_subtiles; ++st_i) {
        write_sub_offset(st_i, running_esc);
        size_t base = st_i * subtile;
        size_t end = std::min(N, base + subtile);
        for (size_t i = base; i < end; ++i) {
            uint8_t v = syms[i];
            int16_t code = sym_to_code[v];
            uint8_t c_bits = 0;
            if (code >= 0) {
                c_bits = static_cast<uint8_t>(code);
            } else {
                c_bits = 0;  // Placeholder overwritten during sidecar scatter
                if (use_u32_idx) esc_u32.push_back(static_cast<uint32_t>(i - base));
                else esc_u16.push_back(static_cast<uint16_t>(i - base));
                esc_vals.push_back(v);
                running_esc++;
            }
            size_t bit_pos = i * k_bits;
            size_t byte_pos = bit_pos >> 3;
            uint32_t bit_shift = static_cast<uint32_t>(bit_pos & 7);
            uint16_t cur = static_cast<uint16_t>(pkt.primary[byte_pos]) | (static_cast<uint16_t>(c_bits) << bit_shift);
            pkt.primary[byte_pos] = static_cast<uint8_t>(cur & 0xFF);
            if (bit_shift + k_bits > 8) {
                pkt.primary[byte_pos + 1] |= static_cast<uint8_t>(cur >> 8);
            }
        }
    }
    write_sub_offset(n_subtiles, running_esc);
    pkt.num_escapes = running_esc;

    if (use_u32_idx) {
        pkt.escape_idx_buf.resize(esc_u32.size() * 4);
        if (!esc_u32.empty()) std::memcpy(pkt.escape_idx_buf.data(), esc_u32.data(), esc_u32.size() * 4);
    } else {
        pkt.escape_idx_buf.resize(esc_u16.size() * 2);
        if (!esc_u16.empty()) std::memcpy(pkt.escape_idx_buf.data(), esc_u16.data(), esc_u16.size() * 2);
    }
    pkt.escape_val_buf = std::move(esc_vals);

    if (st.escape_packing == "soa_aligned_16b") {
        pkt.escape_buffer_bytes = lut_aligned_escape_bytes(pkt.escape_idx_buf.size(), pkt.escape_val_buf.size());
    } else if (st.escape_packing == "simd32_bitmask") {
        // 4-byte lane bitmask per dirty 32-lane warp + 1-bit warp header + packed values
        size_t n_warps = (N + 31) / 32;
        size_t dirty_warps = 0;
        for (size_t w = 0; w < n_warps; ++w) {
            bool any = false;
            for (size_t l = 0; l < 32 && (w * 32 + l) < N; ++l) {
                if (sym_to_code[syms[w * 32 + l]] < 0) { any = true; break; }
            }
            if (any) dirty_warps++;
        }
        pkt.escape_buffer_bytes = (n_warps + 7) / 8 + dirty_warps * 4 + pkt.escape_val_buf.size();
    } else {
        pkt.escape_buffer_bytes = pkt.escape_idx_buf.size() + pkt.escape_val_buf.size();
    }
    return pkt;
}

std::vector<uint8_t> decode_lut_oob(const EncodedTensorPacket& pkt, size_t N, const SimStageSpec& st) {
    uint32_t k_bits = std::clamp<uint32_t>(st.index_bits, 1, 4);
    uint32_t mask = (1U << k_bits) - 1U;
    uint32_t subtile = st.subtile_elements ? st.subtile_elements : 65536;
    bool use_u32_idx = (st.escape_index_type == "uint32" || subtile > 65536);

    uint32_t K = 0;
    std::memcpy(&K, pkt.header.data(), 4);
    const uint8_t* lut = pkt.header.data() + 4;
    auto read_sub_offset = [&](size_t idx) -> uint32_t {
        uint32_t val = 0;
        std::memcpy(&val, pkt.header.data() + 4 + K + idx * 4, 4);
        return val;
    };
    size_t n_subtiles = (N + subtile - 1) / subtile;

    std::vector<uint8_t> out(N, 0);
    for (size_t i = 0; i < N; ++i) {
        size_t bit_pos = i * k_bits;
        size_t byte_pos = bit_pos >> 3;
        uint32_t bit_shift = static_cast<uint32_t>(bit_pos & 7);
        uint16_t word = pkt.primary[byte_pos];
        if (bit_shift + k_bits > 8 && byte_pos + 1 < pkt.primary.size()) {
            word |= static_cast<uint16_t>(pkt.primary[byte_pos + 1]) << 8;
        }
        uint8_t code = static_cast<uint8_t>((word >> bit_shift) & mask);
        out[i] = (code < K) ? lut[code] : 0;
    }

    for (size_t st_i = 0; st_i < n_subtiles; ++st_i) {
        size_t base = st_i * subtile;
        uint32_t e_begin = read_sub_offset(st_i);
        uint32_t e_end = read_sub_offset(st_i + 1);
        for (uint32_t e = e_begin; e < e_end; ++e) {
            size_t local_idx = 0;
            if (use_u32_idx) {
                uint32_t u32 = 0;
                std::memcpy(&u32, pkt.escape_idx_buf.data() + static_cast<size_t>(e) * 4, 4);
                local_idx = u32;
            } else {
                uint16_t u16 = 0;
                std::memcpy(&u16, pkt.escape_idx_buf.data() + static_cast<size_t>(e) * 2, 2);
                local_idx = u16;
            }
            if (base + local_idx < N) {
                out[base + local_idx] = pkt.escape_val_buf[e];
            }
        }
    }
    return out;
}

EncodedTensorPacket encode_lut_inband(const std::vector<uint8_t>& syms, const SimStageSpec& st) {
    EncodedTensorPacket pkt{};
    pkt.codec_kind = 2;
    uint32_t k_bits = std::clamp<uint32_t>(st.index_bits, 1, 4);
    uint32_t sentinel = (1U << k_bits) - 1U;
    uint32_t K = st.table_entries ? std::min<uint32_t>(st.table_entries, sentinel) : sentinel;

    uint64_t hist[256] = {0};
    for (uint8_t v : syms) hist[v]++;
    std::vector<std::pair<uint64_t, uint8_t>> order;
    for (uint32_t v = 0; v < 256; ++v) {
        if (hist[v] > 0) order.emplace_back(hist[v], static_cast<uint8_t>(v));
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    pkt.header.assign(K, 0);
    int16_t sym_to_code[256];
    std::fill(std::begin(sym_to_code), std::end(sym_to_code), int16_t(-1));
    for (uint32_t i = 0; i < K && i < order.size(); ++i) {
        pkt.header[i] = order[i].second;
        sym_to_code[pkt.header[i]] = static_cast<int16_t>(i);
    }

    BitWriter bw;
    bw.buf.reserve((syms.size() * k_bits) / 8 + 64);
    for (uint8_t v : syms) {
        int16_t c = sym_to_code[v];
        if (c >= 0) {
            bw.put_bits(static_cast<uint32_t>(c), k_bits);
        } else {
            bw.put_bits(sentinel, k_bits);
            bw.put_bits(v, 8);
            pkt.num_escapes++;
        }
    }
    pkt.primary = std::move(bw.buf);
    // In-band escapes are already serialized inline inside `pkt.primary`; no separate sidecar bytes!
    pkt.escape_buffer_bytes = 0;
    return pkt;
}

std::vector<uint8_t> decode_lut_inband(const EncodedTensorPacket& pkt, size_t N, const SimStageSpec& st) {
    uint32_t k_bits = std::clamp<uint32_t>(st.index_bits, 1, 4);
    uint32_t sentinel = (1U << k_bits) - 1U;
    BitReader br{pkt.primary.data(), pkt.primary.size(), 0};
    std::vector<uint8_t> out(N, 0);
    for (size_t i = 0; i < N; ++i) {
        uint32_t code = br.get_bits(k_bits);
        if (code == sentinel || code >= pkt.header.size()) {
            out[i] = static_cast<uint8_t>(br.get_bits(8));
        } else {
            out[i] = pkt.header[code];
        }
    }
    return out;
}

EncodedTensorPacket encode_bimodal_fp4(const uint8_t* raw_packed_bytes, size_t byte_len, const SimStageSpec& st) {
    EncodedTensorPacket pkt{};
    pkt.codec_kind = 3;
    uint32_t max_top = std::min<uint32_t>(st.max_top_outliers, 3);
    uint32_t count_bits = (max_top == 0) ? 0U : ((max_top == 1) ? 1U : 2U);
    BitWriter bw;
    bw.buf.reserve(byte_len);

    size_t n_blocks = byte_len / 16;  // 16 bytes = 32 4-bit E2M1 elements
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = raw_packed_bytes + b * 16;
        uint8_t nibs[32];
        uint8_t top_lanes[32];
        uint32_t top_cnt = 0;
        for (size_t j = 0; j < 16; ++j) {
            nibs[2 * j] = bp[j] & 0x0F;
            nibs[2 * j + 1] = (bp[j] >> 4) & 0x0F;
        }
        for (uint32_t lane = 0; lane < 32; ++lane) {
            if ((nibs[lane] & 0x04) != 0) {
                top_lanes[top_cnt++] = static_cast<uint8_t>(lane);
            }
        }
        pkt.num_escapes += top_cnt;
        if (top_cnt <= max_top) {
            // Mode 1: tag=1, count_bits (0/1/2 bits), 32 * 3-bit {b3, b1, b0}, top_cnt * 5-bit lane idx
            bw.put_bits(1, 1);
            if (count_bits > 0) {
                bw.put_bits(top_cnt, count_bits);
            }
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint8_t n = nibs[lane];
                uint32_t narrowed = ((n & 0x08) >> 1) | (n & 0x03);
                bw.put_bits(narrowed, 3);
            }
            for (uint32_t k = 0; k < top_cnt; ++k) {
                bw.put_bits(top_lanes[k], 5);
            }
        } else {
            // Mode 0: tag=0 + raw 128 bits
            bw.put_bits(0, 1);
            for (size_t j = 0; j < 16; ++j) {
                bw.put_bits(bp[j], 8);
            }
        }
    }
    for (size_t rem = n_blocks * 16; rem < byte_len; ++rem) {
        bw.put_bits(raw_packed_bytes[rem], 8);
    }
    pkt.primary = std::move(bw.buf);
    return pkt;
}

std::vector<uint8_t> decode_bimodal_fp4(const EncodedTensorPacket& pkt, size_t byte_len, const SimStageSpec& st) {
    uint32_t max_top = std::min<uint32_t>(st.max_top_outliers, 3);
    uint32_t count_bits = (max_top == 0) ? 0U : ((max_top == 1) ? 1U : 2U);
    BitReader br{pkt.primary.data(), pkt.primary.size(), 0};
    std::vector<uint8_t> out(byte_len, 0);
    size_t n_blocks = byte_len / 16;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint32_t tag = br.get_bits(1);
        if (tag == 1) {
            uint32_t top_cnt = (count_bits > 0) ? br.get_bits(count_bits) : 0U;
            uint8_t nibs[32];
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t nar = br.get_bits(3);
                nibs[lane] = static_cast<uint8_t>(((nar & 0x04) << 1) | (nar & 0x03));
            }
            for (uint32_t k = 0; k < top_cnt; ++k) {
                uint32_t lane = br.get_bits(5);
                if (lane < 32) nibs[lane] |= 0x04;
            }
            for (size_t j = 0; j < 16; ++j) {
                out[b * 16 + j] = static_cast<uint8_t>(nibs[2 * j] | (nibs[2 * j + 1] << 4));
            }
        } else {
            for (size_t j = 0; j < 16; ++j) {
                out[b * 16 + j] = static_cast<uint8_t>(br.get_bits(8));
            }
        }
    }
    for (size_t rem = n_blocks * 16; rem < byte_len; ++rem) {
        out[rem] = static_cast<uint8_t>(br.get_bits(8));
    }
    return out;
}

EncodedTensorPacket encode_pfor_tiled(const std::vector<uint8_t>& syms, const SimStageSpec& st) {
    EncodedTensorPacket pkt{};
    pkt.codec_kind = 4;
    uint32_t T = std::clamp<uint32_t>(st.tile_elements ? st.tile_elements : 128, 16, 1024);
    uint32_t max_m = std::min<uint32_t>(st.max_exceptions, 8);
    size_t N = syms.size();

    BitWriter bw;
    bw.buf.reserve(N);
    std::vector<uint16_t> exc_idx;
    std::vector<uint8_t> exc_val;

    for (size_t base = 0; base < N; base += T) {
        size_t chunk = std::min<size_t>(T, N - base);
        std::vector<uint8_t> sorted(syms.begin() + base, syms.begin() + base + chunk);
        std::sort(sorted.begin(), sorted.end());

        uint8_t best_min = sorted[0];
        uint32_t best_bits = 8;
        size_t best_cost_bits = 16 + chunk * 8;
        for (size_t m = 0; m <= std::min<size_t>(max_m, chunk - 1); ++m) {
            for (size_t lo = 0; lo <= m; ++lo) {
                size_t hi = m - lo;
                uint8_t bmin = sorted[lo];
                uint8_t bmax = sorted[chunk - 1 - hi];
                uint32_t span = static_cast<uint32_t>(bmax - bmin);
                uint32_t bits = (span == 0) ? 0 : (32U - static_cast<uint32_t>(std::countl_zero(span)));
                uint32_t cap = (bits == 8) ? 255U : ((1U << bits) - 1U);
                size_t exc = 0;
                for (size_t i = 0; i < chunk; ++i) {
                    uint8_t v = syms[base + i];
                    if (v < bmin || static_cast<uint32_t>(v - bmin) > cap) exc++;
                }
                if (exc > max_m) continue;
                size_t cost_bits = 16 + chunk * bits + exc * 24;
                if (cost_bits < best_cost_bits) {
                    best_cost_bits = cost_bits;
                    best_min = bmin;
                    best_bits = bits;
                }
            }
        }

        uint32_t cap = (best_bits == 8) ? 255U : ((1U << best_bits) - 1U);
        std::vector<std::pair<uint16_t, uint8_t>> local_exc;
        for (size_t i = 0; i < chunk; ++i) {
            uint8_t v = syms[base + i];
            if (v < best_min || static_cast<uint32_t>(v - best_min) > cap) {
                local_exc.emplace_back(static_cast<uint16_t>(i), v);
            }
        }

        bw.put_bits(best_min, 8);
        bw.put_bits(best_bits, 4);
        bw.put_bits(static_cast<uint32_t>(local_exc.size()), 4);
        for (size_t i = 0; i < chunk; ++i) {
            uint8_t v = syms[base + i];
            uint32_t delta = (v < best_min || static_cast<uint32_t>(v - best_min) > cap)
                                 ? 0U
                                 : static_cast<uint32_t>(v - best_min);
            if (best_bits > 0) bw.put_bits(delta, best_bits);
        }
        for (const auto& [li, lv] : local_exc) {
            exc_idx.push_back(li);
            exc_val.push_back(lv);
        }
    }

    pkt.primary = std::move(bw.buf);
    pkt.num_escapes = exc_val.size();
    pkt.escape_idx_buf.resize(exc_idx.size() * 2);
    if (!exc_idx.empty()) std::memcpy(pkt.escape_idx_buf.data(), exc_idx.data(), exc_idx.size() * 2);
    pkt.escape_val_buf = std::move(exc_val);
    pkt.escape_buffer_bytes = lut_aligned_escape_bytes(pkt.escape_idx_buf.size(), pkt.escape_val_buf.size());
    return pkt;
}

std::vector<uint8_t> decode_pfor_tiled(const EncodedTensorPacket& pkt, size_t N, const SimStageSpec& st) {
    uint32_t T = std::clamp<uint32_t>(st.tile_elements ? st.tile_elements : 128, 16, 1024);
    BitReader br{pkt.primary.data(), pkt.primary.size(), 0};
    size_t exc_cursor = 0;
    std::vector<uint8_t> out(N, 0);

    for (size_t base = 0; base < N; base += T) {
        size_t chunk = std::min<size_t>(T, N - base);
        uint8_t bmin = static_cast<uint8_t>(br.get_bits(8));
        uint32_t bits = br.get_bits(4);
        uint32_t n_exc = br.get_bits(4);
        for (size_t i = 0; i < chunk; ++i) {
            uint32_t d = (bits > 0) ? br.get_bits(bits) : 0U;
            out[base + i] = static_cast<uint8_t>(bmin + d);
        }
        for (uint32_t e = 0; e < n_exc; ++e) {
            uint16_t li = 0;
            std::memcpy(&li, pkt.escape_idx_buf.data() + exc_cursor * 2, 2);
            if (base + li < N) {
                out[base + li] = pkt.escape_val_buf[exc_cursor];
            }
            exc_cursor++;
        }
    }
    return out;
}

EncodedTensorPacket encode_trit_pack5(const uint8_t* src, size_t len) {
    EncodedTensorPacket pkt{};
    pkt.codec_kind = 5;
    if (len == 0) return pkt;
    if (len < 20) {
        pkt.header = {0};
        pkt.primary.assign(src, src + len);
        return pkt;
    }

    uint32_t mask4 = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = src[i];
        mask4 |= (1U << (b & 3U)) | (1U << ((b >> 2) & 3U)) | (1U << ((b >> 4) & 3U)) | (1U << ((b >> 6) & 3U));
        if (mask4 == 0x0FU) break;
    }
    if (std::popcount(mask4) > 3) {
        pkt.header = {0};
        pkt.primary.assign(src, src + len);
        return pkt;
    }

    size_t n_grp5 = len / 5;
    size_t rem = len - n_grp5 * 5;
    if (4 + n_grp5 * 4 + rem >= len) {
        pkt.header = {0};
        pkt.primary.assign(src, src + len);
        return pkt;
    }

    uint8_t sym_lut[3] = {0, 0, 0};
    uint8_t code_to_trit[4] = {0, 0, 0, 0};
    uint8_t n_act = 0;
    for (uint8_t c = 0; c < 4; ++c) {
        if ((mask4 >> c) & 1U) {
            sym_lut[n_act] = c;
            code_to_trit[c] = n_act;
            n_act++;
        }
    }

    pkt.header = {1, sym_lut[0], sym_lut[1], sym_lut[2]};
    pkt.primary.resize(n_grp5 * 4 + rem);
    for (size_t g = 0; g < n_grp5; ++g) {
        const uint8_t* sp = src + g * 5;
        uint64_t raw40 = static_cast<uint64_t>(sp[0]) |
                         (static_cast<uint64_t>(sp[1]) << 8) |
                         (static_cast<uint64_t>(sp[2]) << 16) |
                         (static_cast<uint64_t>(sp[3]) << 24) |
                         (static_cast<uint64_t>(sp[4]) << 32);
        uint8_t* dp = pkt.primary.data() + g * 4;
        for (size_t k = 0; k < 4; ++k) {
            uint64_t sub10 = (raw40 >> (10 * k)) & 0x3FFULL;
            uint8_t t0 = code_to_trit[sub10 & 3U];
            uint8_t t1 = code_to_trit[(sub10 >> 2) & 3U];
            uint8_t t2 = code_to_trit[(sub10 >> 4) & 3U];
            uint8_t t3 = code_to_trit[(sub10 >> 6) & 3U];
            uint8_t t4 = code_to_trit[(sub10 >> 8) & 3U];
            dp[k] = static_cast<uint8_t>(t0 + 3U * t1 + 9U * t2 + 27U * t3 + 81U * t4);
        }
    }
    if (rem > 0) {
        std::memcpy(pkt.primary.data() + n_grp5 * 4, src + n_grp5 * 5, rem);
    }
    return pkt;
}

std::vector<uint8_t> decode_trit_pack5(const EncodedTensorPacket& pkt, size_t byte_len) {
    if (pkt.header.empty() || pkt.header[0] == 0) {
        return pkt.primary;
    }
    size_t n_grp5 = byte_len / 5;
    size_t rem = byte_len - n_grp5 * 5;
    if (pkt.header.size() < 4 || pkt.primary.size() < n_grp5 * 4 + rem) {
        return std::vector<uint8_t>(byte_len, 0);
    }
    uint16_t syms[3] = {
        static_cast<uint16_t>(pkt.header[1] & 3U),
        static_cast<uint16_t>(pkt.header[2] & 3U),
        static_cast<uint16_t>(pkt.header[3] & 3U),
    };
    uint16_t lut10[256] = {0};
    for (uint32_t c = 0; c < 243; ++c) {
        uint32_t t0 = c % 3U;
        uint32_t t1 = (c / 3U) % 3U;
        uint32_t t2 = (c / 9U) % 3U;
        uint32_t t3 = (c / 27U) % 3U;
        uint32_t t4 = (c / 81U) % 3U;
        lut10[c] = static_cast<uint16_t>(
            syms[t0] | (syms[t1] << 2) | (syms[t2] << 4) | (syms[t3] << 6) | (syms[t4] << 8));
    }

    std::vector<uint8_t> out(byte_len, 0);
    for (size_t g = 0; g < n_grp5; ++g) {
        const uint8_t* sp = pkt.primary.data() + g * 4;
        uint64_t out40 = static_cast<uint64_t>(lut10[sp[0]]) |
                         (static_cast<uint64_t>(lut10[sp[1]]) << 10) |
                         (static_cast<uint64_t>(lut10[sp[2]]) << 20) |
                         (static_cast<uint64_t>(lut10[sp[3]]) << 30);
        uint32_t lo32 = static_cast<uint32_t>(out40 & 0xFFFFFFFFULL);
        std::memcpy(out.data() + g * 5, &lo32, 4);
        out[g * 5 + 4] = static_cast<uint8_t>(out40 >> 32);
    }
    if (rem > 0) {
        std::memcpy(out.data() + n_grp5 * 5, pkt.primary.data() + n_grp5 * 4, rem);
    }
    return out;
}

}  // namespace

size_t lut_header_bytes(size_t entries, size_t subtiles) {
    return 4 + entries + (subtiles + 1) * 4;
}

size_t lut_aligned_escape_bytes(size_t index_bytes, size_t value_bytes) {
    return align_up(index_bytes, 16) + align_up(value_bytes, 16);
}

size_t exponent_lut_bytes(size_t elements, size_t element_bytes, unsigned bits, size_t escapes) {
    size_t primary = (elements * bits + 7) / 8 + elements * (element_bytes - 1);
    return align_up(primary + lut_header_bytes(1U << bits, (elements + 65535) / 65536)
                    + lut_aligned_escape_bytes(escapes * 2, escapes), 128);
}

SimReport run_pipeline_simulation(
    const std::vector<TensorDescriptor>& tensors,
    const SimPipelineSpec& spec,
    bool evict_pages) {
    if (spec.scope != "per_tensor" && spec.scope != "per_expert") {
        throw std::invalid_argument("Unsupported sim scope: " + spec.scope);
    }
    if (spec.shared_context_type != "none" &&
        spec.shared_context_type != "per_layer_role_col_mode" &&
        spec.shared_context_type != "per_layer_role_consensus_2d") {
        throw std::invalid_argument("Unsupported shared_context_type: " + spec.shared_context_type);
    }

    // Validate all pipeline stages up front
    const SimStageSpec* terminal_stage = nullptr;
    uint32_t align_boundary = 1;
    std::vector<const SimStageSpec*> pre_stages;
    bool pipe_bf16_split = false;
    bool pipe_fp32_split = false;

    for (const auto& st : spec.stages) {
        if (st.op == "lut_oob" || st.op == "lut_inband" || st.op == "bimodal_fp4_block32" ||
            st.op == "pfor_tiled" || st.op == "trit_pack5") {
            if (terminal_stage != nullptr) {
                throw std::invalid_argument("Sim pipeline permits at most one terminal encoding stage");
            }
            terminal_stage = &st;
        } else if (st.op == "align_pad") {
            align_boundary = std::max<uint32_t>(1, st.boundary_bytes);
        } else if (st.op == "bf16_exponent_split") {
            pipe_bf16_split = true;
            pre_stages.push_back(&st);
        } else if (st.op == "fp32_exponent_split") {
            pipe_fp32_split = true;
            pre_stages.push_back(&st);
        } else if (st.op == "sub_shared_col_mode" || st.op == "xor_shared_col_mode") {
            if (spec.shared_context_type != "per_layer_role_col_mode") {
                throw std::invalid_argument("Stage '" + st.op + "' requires shared_context_type='per_layer_role_col_mode'");
            }
            pre_stages.push_back(&st);
        } else if (st.op == "sub_shared_consensus_2d") {
            if (spec.shared_context_type != "per_layer_role_consensus_2d") {
                throw std::invalid_argument("Stage 'sub_shared_consensus_2d' requires shared_context_type='per_layer_role_consensus_2d'");
            }
            pre_stages.push_back(&st);
        } else if (st.op == "row_delta" || st.op == "col_delta") {
            pre_stages.push_back(&st);
        } else {
            throw std::invalid_argument("Unknown sim stage op: " + st.op);
        }
    }
    if (pipe_bf16_split && pipe_fp32_split) {
        throw std::invalid_argument("Cannot combine bf16_exponent_split and fp32_exponent_split in the same pipeline");
    }

    SimReport rep{};
    rep.name = spec.name;
    if (tensors.empty()) return rep;

    for (const auto& td : tensors) {
        uint32_t w = logical_bit_width(td.dtype);
        if (pipe_bf16_split && w != 16) {
            throw std::invalid_argument("bf16_exponent_split requires 16-bit tensors (got " + std::to_string(w) + "-bit on " + td.name + ")");
        }
        if (pipe_fp32_split && w != 32) {
            throw std::invalid_argument("fp32_exponent_split requires 32-bit tensors (got " + std::to_string(w) + "-bit on " + td.name + ")");
        }
    }

    rep.evaluated_tensors = tensors.size();
    uint32_t elem_W = logical_bit_width(tensors[0].dtype);

    // 1. Precompute SharedScopeContext per (layer_idx, role, rows, cols)
    using CtxKey = std::tuple<int32_t, std::string, uint64_t, uint64_t>;
    std::map<CtxKey, std::vector<uint8_t>> shared_contexts;
    std::map<int32_t, uint64_t> shared_bytes_per_layer;

    if (spec.shared_context_type != "none") {
        std::map<CtxKey, std::vector<const TensorDescriptor*>> groups;
        for (const auto& td : tensors) {
            groups[{td.layer_idx, td.role, td.rows, td.cols}].push_back(&td);
        }

        for (const auto& [k, grp] : groups) {
            int32_t l_idx = std::get<0>(k);
            size_t cols = std::max<size_t>(1, static_cast<size_t>(std::get<3>(k)));
            uint32_t grp_W = logical_bit_width(grp[0]->dtype);
            size_t min_blen = grp[0]->byte_length;
            for (const auto* tdp : grp) min_blen = std::min<size_t>(min_blen, tdp->byte_length);
            size_t stream_len = pipe_bf16_split ? (min_blen / 2) : (pipe_fp32_split ? (min_blen / 4) : min_blen);
            if (!pipe_bf16_split && !pipe_fp32_split) {
                if (grp_W == 2) cols = std::max<size_t>(1, cols / 4);
                else if (grp_W == 4) cols = std::max<size_t>(1, cols / 2);
                else if (grp_W > 8) cols = std::max<size_t>(1, (cols * grp_W) / 8);
            }

            if (spec.shared_context_type == "per_layer_role_col_mode" && stream_len > 0) {
                cols = std::min(cols, stream_len);
                std::vector<uint32_t> cnts(cols * 256, 0);
                for (const auto* tdp : grp) {
                    auto v = MmapArena::instance().acquire(tdp->shard_path, tdp->byte_offset, tdp->byte_length, true);
                    size_t td_slen = pipe_bf16_split ? (v.size() / 2) : (pipe_fp32_split ? (v.size() / 4) : v.size());
                    size_t rows = td_slen / cols;
                    const uint8_t* p = v.data();
                    for (size_t r = 0; r < rows; ++r) {
                        for (size_t c = 0; c < cols; ++c) {
                            size_t idx = r * cols + c;
                            uint8_t sym = 0;
                            if (pipe_bf16_split) {
                                uint16_t w = static_cast<uint16_t>(p[2 * idx]) | (static_cast<uint16_t>(p[2 * idx + 1]) << 8);
                                sym = static_cast<uint8_t>((w >> 7) & 0xFF);
                            } else if (pipe_fp32_split) {
                                uint32_t w;
                                std::memcpy(&w, p + 4 * idx, 4);
                                sym = static_cast<uint8_t>((w >> 23) & 0xFF);
                            } else {
                                sym = p[idx];
                            }
                            cnts[c * 256 + sym]++;
                        }
                    }
                    if (evict_pages) v.evict_pages();
                }
                std::vector<uint8_t> cmode(cols, 0);
                for (size_t c = 0; c < cols; ++c) {
                    uint32_t best_c = cnts[c * 256];
                    uint8_t best_v = 0;
                    for (uint32_t val = 1; val < 256; ++val) {
                        if (cnts[c * 256 + val] > best_c) {
                            best_c = cnts[c * 256 + val];
                            best_v = static_cast<uint8_t>(val);
                        }
                    }
                    cmode[c] = best_v;
                }
                shared_bytes_per_layer[l_idx] += cmode.size();
                shared_contexts[k] = std::move(cmode);
            } else if (spec.shared_context_type == "per_layer_role_consensus_2d" && stream_len > 0) {
                std::vector<uint8_t> c2d(stream_len, 0);
                constexpr size_t kStrip = 4096;
                std::vector<uint16_t> strip(kStrip * 256);
                std::vector<MappedView> views;
                views.reserve(grp.size());
                for (const auto* tdp : grp) {
                    views.push_back(
                        MmapArena::instance().acquire(tdp->shard_path, tdp->byte_offset, tdp->byte_length, true));
                }
                for (size_t base = 0; base < stream_len; base += kStrip) {
                    size_t slen = std::min(kStrip, stream_len - base);
                    std::memset(strip.data(), 0, slen * 256 * sizeof(uint16_t));
                    for (const auto& vw : views) {
                        size_t vw_slen = pipe_bf16_split ? (vw.size() / 2) : (pipe_fp32_split ? (vw.size() / 4) : vw.size());
                        const uint8_t* p = vw.data();
                        size_t lim = (base < vw_slen) ? std::min(slen, vw_slen - base) : 0;
                        for (size_t i = 0; i < lim; ++i) {
                            size_t idx = base + i;
                            uint8_t sym = 0;
                            if (pipe_bf16_split) {
                                uint16_t w = static_cast<uint16_t>(p[2 * idx]) | (static_cast<uint16_t>(p[2 * idx + 1]) << 8);
                                sym = static_cast<uint8_t>((w >> 7) & 0xFF);
                            } else if (pipe_fp32_split) {
                                uint32_t w;
                                std::memcpy(&w, p + 4 * idx, 4);
                                sym = static_cast<uint8_t>((w >> 23) & 0xFF);
                            } else {
                                sym = p[idx];
                            }
                            strip[i * 256 + sym]++;
                        }
                    }
                    for (size_t i = 0; i < slen; ++i) {
                        const uint16_t* cp = strip.data() + i * 256;
                        uint16_t bc = cp[0];
                        uint8_t bv = 0;
                        for (uint32_t val = 1; val < 256; ++val) {
                            if (cp[val] > bc) {
                                bc = cp[val];
                                bv = static_cast<uint8_t>(val);
                            }
                        }
                        c2d[base + i] = bv;
                    }
                }
                if (evict_pages) {
                    for (const auto& vw : views) vw.evict_pages();
                }
                shared_bytes_per_layer[l_idx] += c2d.size();
                shared_contexts[k] = std::move(c2d);
            }
        }
    }

    for (const auto& [l_idx, l_bytes] : shared_bytes_per_layer) {
        rep.shared_context_bytes += l_bytes;
        rep.max_actual_shared_bytes_per_layer = std::max(rep.max_actual_shared_bytes_per_layer, l_bytes);
    }

    // 2. Group evaluation units according to spec.scope ("per_expert" vs "per_tensor")
    std::vector<std::pair<std::string, std::vector<const TensorDescriptor*>>> units;
    if (spec.scope == "per_expert") {
        std::map<std::pair<int32_t, int32_t>, std::vector<const TensorDescriptor*>> by_exp;
        for (const auto& td : tensors) {
            if (td.expert_idx >= 0) {
                by_exp[{td.layer_idx, td.expert_idx}].push_back(&td);
            } else {
                units.push_back({td.name, {&td}});
            }
        }
        for (auto& [le, grp] : by_exp) {
            std::string u_name = "L" + std::to_string(le.first) + ".E" + std::to_string(le.second);
            units.push_back({u_name, std::move(grp)});
        }
    } else {
        for (const auto& td : tensors) {
            units.push_back({td.name, {&td}});
        }
    }
    rep.evaluated_units = units.size();

    Sha256Streamer raw_hasher;
    Sha256Streamer dec_hasher;
    bool all_tensors_exact = true;

    std::vector<double> unit_escape_rates;
    unit_escape_rates.reserve(units.size());
    uint64_t total_logical_elems = 0;
    double weighted_phys_bits = 0.0;
    uint64_t total_escapes = 0;

    for (const auto& [unit_name, u_tensors] : units) {
        uint64_t unit_esc_buf_bytes = 0;
        uint64_t unit_escapes = 0;
        double unit_eff_elems = 0.0;

        for (const auto* tdp : u_tensors) {
            auto view = MmapArena::instance().acquire(tdp->shard_path, tdp->byte_offset, tdp->byte_length, true);
            const uint8_t* raw_ptr = view.data();
            size_t blen = view.size();
            rep.raw_total_bytes += blen;
            uint32_t td_W = logical_bit_width(tdp->dtype);
            uint64_t t_elems = logical_element_count(blen, tdp->dtype);
            double t_eff_elems = (tdp->physical_bpw > 0.0)
                                     ? (static_cast<double>(blen) * 8.0 / tdp->physical_bpw)
                                     : static_cast<double>(t_elems);
            weighted_phys_bits += t_eff_elems;
            total_logical_elems += t_elems;
            unit_eff_elems += t_eff_elems;

            if (spec.verify_sha256) {
                raw_hasher.update(raw_ptr, blen);
            }

            CtxKey ckey{tdp->layer_idx, tdp->role, tdp->rows, tdp->cols};
            const std::vector<uint8_t>* ctx_vec = nullptr;
            auto cit = shared_contexts.find(ckey);
            if (cit != shared_contexts.end()) ctx_vec = &cit->second;

            size_t stride = (td_W == 2) ? std::max<size_t>(1, static_cast<size_t>(tdp->cols / 4))
                          : (td_W == 4) ? std::max<size_t>(1, static_cast<size_t>(tdp->cols / 2))
                                        : std::max<size_t>(1, static_cast<size_t>((tdp->cols * td_W) / 8));
            stride = std::min(stride, std::max<size_t>(1, blen));

            // Forward pre-conditioning transforms
            // Optional BF16/FP32 field split: extracts 8-bit exponent stream into `work` while keeping
            // incompressible sign+mantissa bytes verbatim in `raw_mantissa_side_stream`.
            std::vector<uint8_t> work;
            std::vector<uint8_t> raw_mantissa_side_stream;
            bool used_bf16_exp_split = false;
            bool used_fp32_exp_split = false;

            for (const auto* pst : pre_stages) {
                if (pst->op == "bf16_exponent_split" && blen >= 2 && (blen % 2 == 0)) {
                    used_bf16_exp_split = true;
                    size_t n16 = blen / 2;
                    work.resize(n16);
                    raw_mantissa_side_stream.resize(n16);
                    for (size_t i = 0; i < n16; ++i) {
                        uint16_t w = static_cast<uint16_t>(raw_ptr[2 * i]) |
                                     (static_cast<uint16_t>(raw_ptr[2 * i + 1]) << 8);
                        work[i] = static_cast<uint8_t>((w >> 7) & 0xFF);
                        raw_mantissa_side_stream[i] = static_cast<uint8_t>(((w >> 8) & 0x80) | (w & 0x7F));
                    }
                    stride = std::max<size_t>(1, static_cast<size_t>(tdp->cols));
                    stride = std::min(stride, n16);
                } else if (pst->op == "fp32_exponent_split" && blen >= 4 && (blen % 4 == 0)) {
                    used_fp32_exp_split = true;
                    size_t n32 = blen / 4;
                    work.resize(n32);
                    raw_mantissa_side_stream.resize(n32 * 3);
                    for (size_t i = 0; i < n32; ++i) {
                        uint32_t w;
                        std::memcpy(&w, raw_ptr + 4 * i, 4);
                        work[i] = static_cast<uint8_t>((w >> 23) & 0xFF);
                        raw_mantissa_side_stream[3 * i + 0] =
                            static_cast<uint8_t>(((w >> 24) & 0x80) | ((w >> 16) & 0x7F));
                        raw_mantissa_side_stream[3 * i + 1] = static_cast<uint8_t>((w >> 8) & 0xFF);
                        raw_mantissa_side_stream[3 * i + 2] = static_cast<uint8_t>(w & 0xFF);
                    }
                    stride = std::max<size_t>(1, static_cast<size_t>(tdp->cols));
                    stride = std::min(stride, n32);
                }
            }
            if (!used_bf16_exp_split && !used_fp32_exp_split) {
                work.assign(raw_ptr, raw_ptr + blen);
            }
            size_t work_len = work.size();

            for (const auto* pst : pre_stages) {
                if (pst->op == "bf16_exponent_split" || pst->op == "fp32_exponent_split") {
                    continue;
                }
                if (pst->op == "sub_shared_col_mode" && ctx_vec && !ctx_vec->empty()) {
                    size_t csz = ctx_vec->size();
                    for (size_t i = 0; i < work_len; ++i) {
                        work[i] = static_cast<uint8_t>(work[i] - (*ctx_vec)[i % csz]);
                    }
                } else if (pst->op == "xor_shared_col_mode" && ctx_vec && !ctx_vec->empty()) {
                    size_t csz = ctx_vec->size();
                    for (size_t i = 0; i < work_len; ++i) {
                        work[i] = static_cast<uint8_t>(work[i] ^ (*ctx_vec)[i % csz]);
                    }
                } else if (pst->op == "sub_shared_consensus_2d" && ctx_vec && ctx_vec->size() == work_len) {
                    for (size_t i = 0; i < work_len; ++i) {
                        work[i] = static_cast<uint8_t>(work[i] - (*ctx_vec)[i]);
                    }
                } else if (pst->op == "row_delta") {
                    for (size_t r = 0; r * stride < work_len; ++r) {
                        size_t rbase = r * stride;
                        size_t rend = std::min(work_len, rbase + stride);
                        for (size_t i = rend - 1; i > rbase; --i) {
                            work[i] = static_cast<uint8_t>(work[i] - work[i - 1]);
                        }
                    }
                } else if (pst->op == "col_delta") {
                    for (size_t i = work_len; i > stride; --i) {
                        work[i - 1] = static_cast<uint8_t>(work[i - 1] - work[i - 1 - stride]);
                    }
                }
            }

            // Terminal encoding stage
            EncodedTensorPacket pkt{};
            if (!terminal_stage) {
                pkt.codec_kind = 0;
                pkt.primary = work;
            } else if (terminal_stage->op == "lut_oob") {
                pkt = encode_lut_oob(work, *terminal_stage);
            } else if (terminal_stage->op == "lut_inband") {
                pkt = encode_lut_inband(work, *terminal_stage);
            } else if (terminal_stage->op == "bimodal_fp4_block32") {
                pkt = encode_bimodal_fp4(work.data(), work.size(), *terminal_stage);
            } else if (terminal_stage->op == "pfor_tiled") {
                pkt = encode_pfor_tiled(work, *terminal_stage);
            } else if (terminal_stage->op == "trit_pack5") {
                pkt = encode_trit_pack5(work.data(), work.size());
            } else {
                throw std::invalid_argument("Unsupported terminal sim op: " + terminal_stage->op);
            }

            size_t primary_plus_mant = pkt.primary.size() + raw_mantissa_side_stream.size();
            size_t unpadded = primary_plus_mant + pkt.header.size() + pkt.escape_buffer_bytes;
            size_t padded = align_up(unpadded, align_boundary);
            pkt.pad_bytes = padded - unpadded;

            rep.primary_stream_bytes += primary_plus_mant;
            rep.metadata_header_bytes += pkt.header.size();
            rep.escape_sidecar_bytes += pkt.escape_buffer_bytes;
            rep.alignment_padding_bytes += pkt.pad_bytes;

            unit_esc_buf_bytes += pkt.escape_buffer_bytes;
            unit_escapes += pkt.num_escapes;
            total_escapes += pkt.num_escapes;

            // Round-trip decode + inverse pre-stages + SHA-256 parity verification
            if (spec.verify_sha256) {
                std::vector<uint8_t> dec;
                if (pkt.codec_kind == 0) {
                    dec = pkt.primary;
                } else if (pkt.codec_kind == 1) {
                    dec = decode_lut_oob(pkt, work_len, *terminal_stage);
                } else if (pkt.codec_kind == 2) {
                    dec = decode_lut_inband(pkt, work_len, *terminal_stage);
                } else if (pkt.codec_kind == 3) {
                    dec = decode_bimodal_fp4(pkt, work_len, *terminal_stage);
                } else if (pkt.codec_kind == 4) {
                    dec = decode_pfor_tiled(pkt, work_len, *terminal_stage);
                } else if (pkt.codec_kind == 5) {
                    dec = decode_trit_pack5(pkt, work_len);
                }

                // Invert pre-conditioning stages in reverse order
                for (auto it = pre_stages.rbegin(); it != pre_stages.rend(); ++it) {
                    const auto* pst = *it;
                    if (pst->op == "bf16_exponent_split" || pst->op == "fp32_exponent_split") {
                        continue;
                    }
                    if (pst->op == "sub_shared_col_mode" && ctx_vec && !ctx_vec->empty()) {
                        size_t csz = ctx_vec->size();
                        for (size_t i = 0; i < work_len; ++i) {
                            dec[i] = static_cast<uint8_t>(dec[i] + (*ctx_vec)[i % csz]);
                        }
                    } else if (pst->op == "xor_shared_col_mode" && ctx_vec && !ctx_vec->empty()) {
                        size_t csz = ctx_vec->size();
                        for (size_t i = 0; i < work_len; ++i) {
                            dec[i] = static_cast<uint8_t>(dec[i] ^ (*ctx_vec)[i % csz]);
                        }
                    } else if (pst->op == "sub_shared_consensus_2d" && ctx_vec && ctx_vec->size() == work_len) {
                        for (size_t i = 0; i < work_len; ++i) {
                            dec[i] = static_cast<uint8_t>(dec[i] + (*ctx_vec)[i]);
                        }
                    } else if (pst->op == "row_delta") {
                        for (size_t r = 0; r * stride < work_len; ++r) {
                            size_t rbase = r * stride;
                            size_t rend = std::min(work_len, rbase + stride);
                            for (size_t i = rbase + 1; i < rend; ++i) {
                                dec[i] = static_cast<uint8_t>(dec[i] + dec[i - 1]);
                            }
                        }
                    } else if (pst->op == "col_delta") {
                        for (size_t i = stride; i < work_len; ++i) {
                            dec[i] = static_cast<uint8_t>(dec[i] + dec[i - stride]);
                        }
                    }
                }

                std::vector<uint8_t> full_dec;
                if (used_bf16_exp_split) {
                    full_dec.resize(blen);
                    for (size_t i = 0; i < work_len; ++i) {
                        uint16_t e = dec[i];
                        uint16_t sm = raw_mantissa_side_stream[i];
                        uint16_t w = static_cast<uint16_t>(((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F));
                        full_dec[2 * i] = static_cast<uint8_t>(w & 0xFF);
                        full_dec[2 * i + 1] = static_cast<uint8_t>(w >> 8);
                    }
                } else if (used_fp32_exp_split) {
                    full_dec.resize(blen);
                    for (size_t i = 0; i < work_len; ++i) {
                        uint32_t e = dec[i];
                        uint32_t sm0 = raw_mantissa_side_stream[3 * i + 0];
                        uint32_t sm1 = raw_mantissa_side_stream[3 * i + 1];
                        uint32_t sm2 = raw_mantissa_side_stream[3 * i + 2];
                        uint32_t w = ((sm0 & 0x80U) << 24) | (e << 23) | ((sm0 & 0x7FU) << 16) | (sm1 << 8) | sm2;
                        std::memcpy(full_dec.data() + 4 * i, &w, 4);
                    }
                } else {
                    full_dec = std::move(dec);
                }

                dec_hasher.update(full_dec.data(), full_dec.size());
                if (full_dec.size() != blen || std::memcmp(full_dec.data(), raw_ptr, blen) != 0) {
                    all_tensors_exact = false;
                }
            }

            if (evict_pages) {
                view.evict_pages();
            }
        }

        double u_rate = (unit_eff_elems > 0.0) ? static_cast<double>(unit_escapes) / unit_eff_elems : 0.0;
        unit_escape_rates.push_back(u_rate);
        if (unit_esc_buf_bytes >= rep.max_escape_buffer_bytes_per_unit) {
            rep.max_escape_buffer_bytes_per_unit = unit_esc_buf_bytes;
            rep.worst_unit_name = unit_name;
        }
    }

    rep.compressed_total_bytes = rep.primary_stream_bytes + rep.shared_context_bytes +
                                 rep.metadata_header_bytes + rep.escape_sidecar_bytes +
                                 rep.alignment_padding_bytes;

    rep.compression_ratio = rep.compressed_total_bytes
                                ? static_cast<double>(rep.raw_total_bytes) / static_cast<double>(rep.compressed_total_bytes)
                                : 1.0;
    double eff_elem_denom = (weighted_phys_bits > 0.0) ? weighted_phys_bits : static_cast<double>(total_logical_elems);
    rep.effective_bpw = (eff_elem_denom > 0.0)
                            ? (static_cast<double>(rep.compressed_total_bytes) * 8.0) / eff_elem_denom
                            : static_cast<double>(elem_W);

    rep.escape_rate_mean = (eff_elem_denom > 0.0)
                               ? static_cast<double>(total_escapes) / eff_elem_denom
                               : 0.0;
    rep.escape_rate_p95 = vec_quantile(unit_escape_rates, 0.95);
    rep.escape_rate_p99 = vec_quantile(unit_escape_rates, 0.99);

    if (spec.verify_sha256) {
        rep.sha256_checked = true;
        rep.raw_sha256 = raw_hasher.finish_hex();
        rep.decoded_sha256 = dec_hasher.finish_hex();
        rep.sha256_parity_ok = all_tensors_exact && (rep.raw_sha256 == rep.decoded_sha256);
        if (!rep.sha256_parity_ok) {
            rep.constraints_passed = false;
            rep.constraint_failures.push_back("SHA-256 round-trip parity mismatch");
        }
    }

    if (spec.max_shared_bytes_per_layer > 0 &&
        rep.max_actual_shared_bytes_per_layer > spec.max_shared_bytes_per_layer) {
        rep.constraints_passed = false;
        rep.constraint_failures.push_back(
            "shared_scope_context bytes/layer (" + std::to_string(rep.max_actual_shared_bytes_per_layer) +
            ") exceeds max_bytes_per_layer (" + std::to_string(spec.max_shared_bytes_per_layer) + ")");
    }
    if (spec.max_escape_rate_p99 >= 0.0 && rep.escape_rate_p99 > spec.max_escape_rate_p99) {
        rep.constraints_passed = false;
        rep.constraint_failures.push_back(
            "escape_rate_p99 (" + std::to_string(rep.escape_rate_p99) +
            ") exceeds max_escape_rate_p99 (" + std::to_string(spec.max_escape_rate_p99) + ")");
    }
    if (spec.max_static_escape_buffer_bytes > 0 &&
        rep.max_escape_buffer_bytes_per_unit > spec.max_static_escape_buffer_bytes) {
        rep.constraints_passed = false;
        rep.constraint_failures.push_back(
            "max_escape_buffer_bytes_per_unit (" + std::to_string(rep.max_escape_buffer_bytes_per_unit) +
            " on " + rep.worst_unit_name + ") exceeds limit (" +
            std::to_string(spec.max_static_escape_buffer_bytes) + ")");
    }

    return rep;
}

}  // namespace wxray
