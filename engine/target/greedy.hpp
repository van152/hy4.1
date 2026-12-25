#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace hy4::target {

// Positive integer order is the float order (fold signed zero); the low
// word breaks exact ties towards the first column, like std::max_element.
// Invalid dominates every finite key, even when it is not the winning logit.
using GreedyKey = uint64_t;
constexpr int greedy_tiles = 128;
#ifdef __HIPCC__
__host__ __device__
#endif
inline GreedyKey greedy_key(uint32_t bits, int id) {
    const unsigned magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return ~GreedyKey(0);
    const unsigned ordered = bits >> 31 ? 0x80000000u-magnitude : 0x80000000u+magnitude;
    return (GreedyKey(ordered)<<32) | ~unsigned(id);
}

inline int greedy_id(GreedyKey key, int columns) {
    if (key == ~GreedyKey(0)) throw std::runtime_error("nonfinite target");
    unsigned id = ~unsigned(key);
    if (id >= unsigned(columns)) throw std::runtime_error("invalid target packet");
    return int(id);
}

// Independent reference for the full-logit / parity path.
inline int host_best(const float* row, int columns) {
    if (!std::all_of(row,row+columns,[](float x){ return std::isfinite(x); }))
        throw std::runtime_error("nonfinite target");
    return int(std::max_element(row,row+columns)-row);
}

} // namespace hy4::target
