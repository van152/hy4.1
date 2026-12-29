#pragma once
#include <hip/hip_runtime.h>
#include "gpu.hpp"

namespace hy4 {
__device__ inline float bf(uint16_t v) { return __uint_as_float(unsigned(v)<<16); }
__device__ inline float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// Power-of-two logical subwaves <=32 work unchanged on both Wave32 and Wave64.
template<int Width>
__device__ inline float sum(float x) {
    #pragma unroll
    for (int d = Width/2; d; d /= 2) x += __shfl_down(x, d, Width);
    return x;
}

// The RMS tree is eight 32-lane sums followed by a zero-padded wave.
__device__ inline float reduce256(float x) {
    __shared__ float part[8];
    int lane = threadIdx.x%32;
    float a = sum<32>(x);
    if (!lane) part[threadIdx.x/32] = a;
    __syncthreads();
    float total = sum<32>(lane < 8 ? part[lane] : 0.f);
    __syncthreads();
    return __shfl(total,0,32);
}

__device__ inline float max32(float x) {
    #pragma unroll
    for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_down(x,d,32));
    return __shfl(x,0,32);
}
} // namespace hy4
