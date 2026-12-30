#pragma once
#include "ops.hpp"

namespace hy4::runtime::ops {

// Fixed draft rows: hold the 256-way strided input until the second
// pass. For reclaimed embeddings a second load is a second PCIe read.
// Preserve the BF16 boundary of the optional FP32 target tap, the dot
// order of inv_rms(), and precise sqrt/division (not an approximate rsqrt).
template<int N>
__device__ __forceinline__ float draft_rms(const BF* x, float (&a)[N/256], const float* tap = nullptr) {
    static_assert(N > 0 && N%256 == 0);
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < N/256; ++j) {
        int i = threadIdx.x+j*256;
        a[j] = tap ? round_bf(tap[i]) : fp(x[i]);
        sum += a[j]*a[j];
    }
    return __fdiv_rn(1.f,__fsqrt_rn(reduce(sum)/N+1.e-5f));
}

template<int N>
__device__ __forceinline__ void draft_norm(const BF* x, const BF* gamma, BF* out,
                                            const float* tap = nullptr) {
    float a[N/256];
    float inv = draft_rms<N>(x,a,tap);
    #pragma unroll
    for (int j = 0; j < N/256; ++j) {
        int i = threadIdx.x+j*256;
        out[i] = bf(a[j]*inv*fp(gamma[i]));
    }
}

} // namespace hy4::runtime::ops
