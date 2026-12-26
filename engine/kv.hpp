#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>

#if defined(__HIP__)
#define HY4_KV_HD __host__ __device__
#else
#define HY4_KV_HD
#endif

namespace hy4 {
// Supported end-to-end context (prompt + generation), not the RoPE limit.
constexpr int max_context = 204800;
enum class KVFormat : uint8_t { fp32, bf16, q8_0_v1 };

// One FP16 scale followed by 32 signed codes. No row padding. Only DSA
// latent channels use Q8_0; the rotated tail is always stored as BF16.
struct Q8Block {
    _Float16 d;
    int8_t q[32];
};
struct Q8Row {
    Q8Block block[16];
    uint16_t rope[64];
};
static_assert(sizeof(Q8Block) == 34 && offsetof(Q8Row,rope) == 544 && sizeof(Q8Row) == 672);

constexpr size_t kv_stride(KVFormat f) {
    return f == KVFormat::fp32 ? 2304 : f == KVFormat::bf16 ? 1152 : sizeof(Q8Row);
}
constexpr KVFormat layer_format(KVFormat f, bool sparse) {
    return !sparse && f == KVFormat::q8_0_v1 ? KVFormat::bf16 : f;
}

// length includes the current query. Pad the last causal tile with -1.
HY4_KV_HD inline int causal_slot(int length, int window, int capacity, int rank) {
    int n = length < window ? length : window;
    return rank < n ? (length-n+rank)%capacity : -1;
}

HY4_KV_HD inline uint16_t kv_bf(float x) {
    auto u = __builtin_bit_cast(uint32_t,x);
    if (!__builtin_isfinite(x)) return uint16_t((u>>16) | ((u&0x7fffff) ? 64u : 0u));
    return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);
}
HY4_KV_HD inline float kv_float(uint16_t x) {
    return __builtin_bit_cast(float,uint32_t(x)<<16);
}

// Inputs already passed through target RMSNorm. Quantize the BF16 baseline,
// not a second version of the projection. Reject unrepresentable blocks.
HY4_KV_HD inline bool pack_block(Q8Block& b, const float* src) {
    float peak = 0;
    for (int i = 0; i < 32; ++i) {
        if (!__builtin_isfinite(src[i])) return false;
        float x = __builtin_fabsf(kv_float(kv_bf(src[i])));
        if (x > peak) peak = x;
    }
    float scale = peak/127.f;
    b.d = _Float16(scale);
    if (!__builtin_isfinite(float(b.d)) || (peak && !float(b.d))) return false;
    float inv = peak ? 1.f/scale : 0.f;
    for (int i = 0; i < 32; ++i)
        b.q[i] = int8_t(__builtin_roundf(kv_float(kv_bf(src[i]))*inv));
    return true;
}

struct KVView {
    const void* data = nullptr;
    KVFormat format = KVFormat::fp32;
    int capacity = 0; // physical rows; absolute position modulo capacity for SWA
    explicit operator bool() const { return data && capacity > 0; }

    // 'slot' is physical. DSA is linear, including the five draft taps.
    HY4_KV_HD float load(int slot, int d) const {
        if (format == KVFormat::fp32) return static_cast<const float*>(data)[slot*576+d];
        if (format == KVFormat::bf16) return kv_float(static_cast<const uint16_t*>(data)[slot*576+d]);
        const auto& row = static_cast<const Q8Row*>(data)[slot];
        if (d >= 512) return kv_float(row.rope[d-512]);
        const auto& b = row.block[d/32];
        return float(b.d)*b.q[d%32];
    }
};
} // namespace hy4
#undef HY4_KV_HD
