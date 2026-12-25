#pragma once
#include "quant.hpp"

namespace hy4::runtime::ops {

// The gate and up projections share the SAME token quantizer and scale.
// Each thread consumes a complete packed word, with no expanded weights.
__device__ inline float dot8(unsigned bits, float4 a, float4 b) {
    float x[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += (float((bits>>(4*i))&15)-8.f)*x[i];
    return sum;
}

template<int K>
__device__ inline float dot_group(Linear a, int row, int i, float4 x, float4 y) {
    auto w = static_cast<const unsigned*>(a.weight);
    float scale = fp(a.scales[row*(K/128)+i/16]);
    return scale*dot8(w[row*(K/8)+i],x,y);
}

__global__ void lc_gate(Linear gate, Linear up, const float4* __restrict__ x, BF* mid) {
    constexpr int k = 2*width;
    int row = blockIdx.x*4+threadIdx.x/32;
    float g = 0, u = 0;
    #pragma unroll 4
    for (int i = threadIdx.x%32; i < k/8; i += 32) {
        float4 a = x[i*2], b = x[i*2+1];
        g += dot_group<k>(gate,row,i,a,b);
        u += dot_group<k>(up,row,i,a,b);
    }
    g = round_bf(wave_sum(g));
    u = round_bf(wave_sum(u));
    if (!(threadIdx.x%32)) mid[row] = bf(g*sigmoid(g)*u);
}

__global__ void lc_down(Linear down, const float4* x, BF* low, const BF* scales, int slot) {
    int i = threadIdx.x;
    float s = 0;
    #pragma unroll
    for (int j = i; j < width/8; j += 128)
        s += dot_group<width>(down,blockIdx.x,j,x[2*j],x[2*j+1]);
    s = round_bf(reduce(s));
    if (!i) low[blockIdx.x] = bf(s*fp(scales[slot]));
}

__global__ void lc_out(Linear a, const float4* x, BF* logits, int* invalid) {
    // Four 16-byte loads per rank-128 row. Quantized input reused across vocab.
    int t = threadIdx.x, row = blockIdx.x*32+t/4;
    auto p = static_cast<const uint4*>(a.weight)[row*4+t%4];
    int j = (t%4)*8;
    float v = dot8(p.x,x[j],x[j+1])+dot8(p.y,x[j+2],x[j+3])
            + dot8(p.z,x[j+4],x[j+5])+dot8(p.w,x[j+6],x[j+7]);
    v += __shfl_xor(v,2,4);
    v += __shfl_xor(v,1,4);
    if (!(t%4)) {
        float delta = round_bf(v*fp(a.scales[row]));
        BF y = bf(fp(logits[row])+delta);
        if (!isfinite(fp(y))) atomicExch(invalid,1);
        logits[row] = y;
    }
}

// All slots except the rank-128 output have a few thousand inputs.
// One CTA retains the activation in registers across the peak reduction.
template<int K, int Threads>
__global__ void token_qdq(const BF* x, float* q) {
    float a[K/Threads], peak = 0;
    #pragma unroll
    for (int i = 0; i < K/Threads; ++i) {
        a[i] = fp(x[i*Threads+threadIdx.x]);
        peak = fmaxf(peak,fabsf(a[i]));
    }
    float scale = fmaxf(reduce<true>(peak)/448.f,0x1p-126f);
    #pragma unroll
    for (int i = 0; i < K/Threads; ++i)
        q[i*Threads+threadIdx.x] = round_fn(a[i],scale);
}

} // namespace hy4::runtime::ops
