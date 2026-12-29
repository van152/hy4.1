#pragma once

#include "ops.hpp"

namespace hy4::runtime::ops {
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(8)));

template<bool Head>
__global__ void pack_a(const BF* input, Pair* out, float* scales, const float* parts, int groups, int* invalid) {
#if !defined(__gfx1201__)
    (void)input; (void)out; (void)scales; (void)parts; (void)groups; (void)invalid;
#else
    // CTA per 128-wide group across all queries. Head has one scale per
    // query/group, decoder has one scale across the whole activation.
    int t = threadIdx.x, g = blockIdx.x, m = t/16, offset = t%16;
    int i = (min(m,6)*groups+g)*128+offset*8;
    uint4 src = *reinterpret_cast<const uint4*>(input+i);
    float x[8], peak = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = fp(reinterpret_cast<BF*>(&src)[j]);
        if (!isfinite(x[j])) atomicExch(invalid,1);
        peak = fmaxf(peak,fabsf(x[j]));
    }
    if constexpr (Head) {
        for (int d = 8; d; d /= 2) peak = fmaxf(peak,__shfl_xor(peak,d,16));
    } else {
        peak = reduce<true>(t < 7*groups/8 ? parts[t] : 0.f);
    }
    float scale = fmaxf(peak,1.e-12f)/448.f;
    if (!offset) scales[g*8+m] = scale;
    Pair packed{};
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        int lo = __builtin_amdgcn_cvt_pk_fp8_f32(x[j]/scale,x[j+1]/scale,0,false);
        packed[j/4] = __builtin_amdgcn_cvt_pk_fp8_f32(x[j+2]/scale,x[j+3]/scale,lo,true);
    }
    out[g*128+offset*8+m] = packed;
#endif
}

template<bool Head, int Waves>
__global__ void mm8(Linear a, const Pair* __restrict__ x, const float* scales, BF* y,
                    float* raw_head = nullptr, int raw_rows = 0) {
#if !defined(__gfx1201__)
    (void)a; (void)x; (void)scales; (void)y; (void)raw_head; (void)raw_rows;
#else
    // Each wave contracts 7 x 128 by 128 x 16 at a time. The first
    // half-wave owns rows 0..7 of the result. No expanded weight copy.
    int t = threadIdx.x, wave = t/32, r = t%16, half = t/16%2;
    int row = blockIdx.x*16+r, groups = a.k/128;
    Acc v{};
    for (int g = wave; g < groups; g += Waves) {
        const auto* w = static_cast<const Pair*>(a.weight)+row*(a.k/8)+16*g;
        Acc dot{};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto u = x[g*128+(j*2+half)*8+r%8];
            dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u,w[j*2+half],dot);
        }
        float s = fp(a.scales[(row/128)*groups+g]);
        #pragma unroll
        for (int m = 0; m < 7; ++m)
            v[m] += dot[m]*(Head ? s*scales[g*8+m] : s);
    }
    __shared__ float tile[Waves][7*16];
    if (!half) {
        #pragma unroll
        for (int m = 0; m < 7; ++m) tile[wave][m*16+r] = v[m];
    }
    __syncthreads();
    for (int i = t; i < 7*16; i += Waves*32) {
        float sum = 0;
        #pragma unroll
        for (int j = 0; j < Waves; ++j) sum += tile[j][i];
        int dst = (i/16)*a.n+blockIdx.x*16+i%16;
        y[dst] = bf(Head ? sum : sum*scales[0]);
        if constexpr (Head)
            if (i < raw_rows*16) raw_head[dst] = sum;
    }
#endif
}

template<int Waves>
__global__ void mm16(Linear qa, Linear kv, const BF* x, BF* q_out, BF* kv_out) {
#if !defined(__gfx1201__)
    (void)qa; (void)kv; (void)x; (void)q_out; (void)kv_out;
#else
    using Vec = short __attribute__((ext_vector_type(8)));
    int t = threadIdx.x, wave = t/32, r = t%16, half = t/16%2;
    bool is_kv = int(blockIdx.x)*16 >= qa.n;
    int base = blockIdx.x*16-(is_kv ? qa.n : 0);
    auto a = is_kv ? kv : qa;
    auto* y = is_kv ? kv_out : q_out;
    int row = base+r;
    Acc dot{};
    auto* w = static_cast<const Vec*>(a.weight)+row*(width/8);
    auto* u = reinterpret_cast<const Vec*>(x)+min(6,r)*(width/8);
    #pragma unroll 4
    for (int i = 0; i < width/16/Waves; ++i) {
        int j = wave*2+half+i*Waves*2;
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u[j],w[j],dot);
    }
    __shared__ float tile[Waves][7*16];
    if (!half) {
        #pragma unroll
        for (int m = 0; m < 7; ++m) tile[wave][m*16+r] = dot[m];
    }
    __syncthreads();
    if (t < 7*16) {
        float sum = 0;
        #pragma unroll
        for (int j = 0; j < Waves; ++j) sum += tile[j][t];
        y[(t/16)*a.n+base+t%16] = bf(sum);
    }
#endif
}

__global__ void fusion_mm(Linear a, const BF* x, BF* y) {
    int r = blockIdx.x*4+threadIdx.x/32;
    auto w = static_cast<const uint4*>(a.weight)+r*(width/4);
    auto in = reinterpret_cast<const uint4*>(x);
    float sum = 0;
    #pragma unroll 4
    for (int j = threadIdx.x%32; j < width/4; j += 32) {
        uint4 u = w[j], v = in[j];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sum += fp(reinterpret_cast<BF*>(&u)[i])*fp(reinterpret_cast<BF*>(&v)[i]);
    }
    sum = wave_sum(sum);
    if (!(threadIdx.x%32)) y[r] = bf(sum);
}

} // namespace hy4::runtime::ops
