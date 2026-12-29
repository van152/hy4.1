#pragma once
#include <cstdint>

namespace hy4 {
// Per 128 values: 64 B low plane, 32 B high plane, four exponent bytes.
// Scales remain the original BF16 128x128 checkpoint tiles.
constexpr int fp6_bytes = 100;
struct FP6Linear {
    const uint8_t* data;
    const uint16_t* scale;
    int rows, cols;
};
} // namespace hy4
