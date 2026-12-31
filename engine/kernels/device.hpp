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

// Only lane zero writes a dot. Exchange the two halves, then use row
// shifts for the lower four levels of the original sum<32> reduction.
__device__ __forceinline__ float first_sum(float v) {
    v += __shfl_xor(v,16,32);
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x108,15,15,true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x102,15,15,true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x101,15,15,true));
#endif
    return v;
}

__device__ inline float max32(float x) {
    #pragma unroll
    for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_down(x,d,32));
    return __shfl(x,0,32);
}

// 256 threads: sum each 32-lane stripe, then sum the eight stripe heads.
__device__ inline float sum256(float x) {
    __shared__ float part[8];
    int lane = threadIdx.x%32;
    float a = sum<32>(x);
    if (!lane) part[threadIdx.x/32] = a;
    __syncthreads();
    float total = sum<32>(lane < 8 ? part[lane] : 0.f);
    __syncthreads();
    return __shfl(total,0,32);
}

__device__ __forceinline__ float bf_dot4(uint2 w, float4 x, float acc) {
    float a = bf(w.x), b = bf(w.x>>16), c = bf(w.y), d = bf(w.y>>16);
    return fmaf(a,x.x,fmaf(b,x.y,fmaf(c,x.z,fmaf(d,x.w,acc))));
}
} // namespace hy4
