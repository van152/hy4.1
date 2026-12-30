#pragma once

#include <cstdint>

namespace hy4 {

// Compact GGUF expert block formats supported by the native path.
// The JSON manifest carries names; these are internal dispatch codes.
enum class GQuant : uint8_t {
    none = 0,
    Q2_K = 1,
    Q3_K = 2,
    IQ4_XS = 3,
    Q4_K = 4,
};

constexpr int gq_block = 256;
constexpr int gq_rows = 1536;
constexpr int gq_cols = 1536;
constexpr int gq_blocks_per_row = gq_cols / gq_block;

constexpr int gq_block_bytes(GQuant t) {
    switch (t) {
        case GQuant::Q2_K:   return 84;
        case GQuant::Q3_K:   return 110;
        case GQuant::IQ4_XS: return 136;
        case GQuant::Q4_K:   return 144;
        default: return 0;
    }
}

constexpr int gq_row_bytes(GQuant t) {
    return gq_blocks_per_row * gq_block_bytes(t);
}

constexpr int gq_tensor_bytes(GQuant t) {
    return gq_rows * gq_row_bytes(t);
}

constexpr int gq_expert_bytes(GQuant t) {
    return 3 * gq_tensor_bytes(t);
}

inline bool gq_valid(GQuant t) {
    return gq_block_bytes(t) != 0;
}

} // namespace hy4
