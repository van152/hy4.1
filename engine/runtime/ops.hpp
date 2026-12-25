#pragma once

#include "weights.hpp"
#include <hip/hip_runtime.h>

namespace hy4::runtime::ops {

// gfx1201 and gfx906. All reductions accumulate in FP32, with explicit
// round-to-nearest-even where the serving graph stores BF16.
__device__ inline float fp(BF x) { return __uint_as_float(unsigned(x)<<16); }
__device__ inline BF bf(float x) {
    unsigned u = __float_as_uint(x);
    return (u + 0x7fff + ((u>>16)&1)) >> 16;
}
__device__ inline float round_bf(float x) { return fp(bf(x)); }
__device__ inline float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ inline float wave_sum(float x) {
    for (int i = 16; i; i >>= 1) x += __shfl_xor(x,i,32);
    return x;
}

template<bool Max = false>
__device__ inline float reduce(float x) {
    __shared__ float partial[32];
    int t = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor(x,i,32);
        x = Max ? fmaxf(x,other) : x+other;
    }
    if (!(t%32)) partial[t/32] = x;
    __syncthreads();
    x = t%32 < int(blockDim.x)/32 ? partial[t%32] : (Max ? -INFINITY : 0.f);
    __syncthreads();
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor(x,i,32);
        x = Max ? fmaxf(x,other) : x+other;
    }
    return x;
}

__device__ inline float inv_rms(const BF* x, int n, float eps) {
    float s = 0;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = fp(x[d]);
        s += v*v;
    }
    float mean = reduce(s)/n + eps;
    // Approximate rsqrt can flip BF16 key/query rounding and the stream gate.
    return __fdiv_rn(1.f,__fsqrt_rn(mean));
}

struct Linear {
    const void* weight;
    const BF *scales, *bias;
    int n, k;
};

inline Linear dense(Weights& w, const std::string& name, size_t n, size_t k, bool bias = false) {
    return {w.get(name+".weight",DType::BF16,{n,k}), nullptr,
            bias ? w.bf(name+".bias",n) : nullptr, int(n), int(k)};
}

// A wave owns one output row. Reuse each weight across the entire block.
template<int MaxRows>
__global__ void dense_mm(Linear a, const BF* x, BF* y, int rows, int stride) {
    int row = blockIdx.x*4 + threadIdx.x/32;
    int lane = threadIdx.x%32;
    float sum[MaxRows]{};
    auto w = static_cast<const BF*>(a.weight)+row*a.k;
    for (int j = lane; j < a.k; j += 32) {
        float v = fp(w[j]);
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m)
            if (m < rows) sum[m] += v*fp(x[m*a.k+j]);
    }
    #pragma unroll
    for (int m = 0; m < MaxRows; ++m) {
        if (m >= rows) break;
        float s = wave_sum(sum[m]);
        if (!lane) y[m*stride+row] = bf(s + (a.bias ? fp(a.bias[row]) : 0.f));
    }
}

inline void project(hipStream_t stream, Linear a, const BF* x, BF* y, int rows, int stride = 0) {
    if (!stride) stride = a.n;
    if (rows == 1) dense_mm<1><<<a.n/4,128,0,stream>>>(a,x,y,rows,stride);
    else dense_mm<block><<<a.n/4,128,0,stream>>>(a,x,y,rows,stride);
}

}  // namespace hy4::runtime::ops
