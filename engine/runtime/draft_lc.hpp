#pragma once
#include "quant.hpp"

namespace hy4::runtime::ops {

// Interleave j and j+4 in a binary16 pair. The magic exponent maps
// an unsigned nibble to 1024..1039 exactly; subtracting 1032 centers it.
// QDQ codes fit in binary16 exactly; the FP32 token scale is applied once.
using H8 = _Float16 __attribute__((ext_vector_type(8)));
__device__ inline float dot8(unsigned bits, H8 v) {
#if defined(__HIP_DEVICE_COMPILE__)
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto h = __builtin_bit_cast(H2,0x64006400u|((bits>>(4*i))&0xf000f));
        H2 q = {v[i*2],v[i*2+1]};
        sum = __builtin_amdgcn_fdot2(h-H2{1032,1032},q,sum,false);
    }
    return sum;
#else
    (void)bits; (void)v;
    return 0;
#endif
}

template<int K, int Threads>
__device__ void pack_token(const BF* x, _Float16* q, float* scale) {
    float a[K/Threads], peak = 0;
    #pragma unroll
    for (int j = 0; j < K/Threads; ++j) {
        a[j] = fp(x[j*Threads+threadIdx.x]);
        peak = fmaxf(peak,fabsf(a[j]));
    }
    float s = fmaxf(reduce<true>(peak),1.e-12f)/448.f;
    if (!threadIdx.x) scale[0] = s;
    #pragma unroll
    for (int j = 0; j < K/Threads; ++j) {
        int i = j*Threads+threadIdx.x;
        q[i/8*8+i%4*2+i%8/4] = code_fn(a[j],s);
    }
}

template<int K, int Threads>
__global__ void pack_mid(const BF* x, _Float16* q, float* scale) {
    pack_token<K,Threads>(x,q,scale);
}

__global__ void pack_lc(const BF* h, const BF* embedding, const BF* gamma,
                        int anchor, const DraftResult* result, int slot, _Float16* q, float* scale) {
    int id = slot ? result->proposals.ids[slot-1] : anchor;
    const auto* e = embedding+id*width;
    float inv = inv_rms(e,width,1.e-5f);
    __shared__ BF input[2*width];
    #pragma unroll
    for (int j = 0; j < width; j += 256) {
        int d = j+threadIdx.x;
        input[d] = h[d];
        input[width+d] = bf(fp(e[d])*inv*fp(gamma[d]));
    }
    // pack_token reads the same stride and lane that wrote each entry.
    pack_token<2*width,256>(input,q,scale);
}

template<int K>
__device__ inline float dot_group(Linear a, int row, int i, H8 x) {
    auto w = static_cast<const unsigned*>(a.weight);
    float scale = fp(a.scales[row*(K/128)+i/16]);
    return scale*dot8(w[row*(K/8)+i],x);
}

__global__ void lc_gate(Linear gate, Linear up, const H8* x, const float* scale, BF* mid) {
    constexpr int k = 2*width;
    int row = blockIdx.x*4+threadIdx.x/32;
    float g = 0, u = 0;
    #pragma unroll 4
    for (int i = threadIdx.x%32; i < k/8; i += 32) {
        H8 v = x[i];
        g += dot_group<k>(gate,row,i,v);
        u += dot_group<k>(up,row,i,v);
    }
    g = round_bf(sum0(g)*scale[0]);
    u = round_bf(sum0(u)*scale[0]);
    if (!(threadIdx.x%32)) mid[row] = bf(g*sigmoid(g)*u);
}

__global__ void lc_down(Linear down, const H8* x, const float* scale, BF* low,
                        const BF* scales, int slot) {
    int i = threadIdx.x;
    float s = 0;
    static_assert(width % (8*128) == 0);
    #pragma unroll
    for (int j = 0; j < width/8; j += 128)
        s += dot_group<width>(down,blockIdx.x,i+j,x[i+j]);
    s = round_bf(reduce(s)*scale[0]);
    if (!i) low[blockIdx.x] = bf(s*fp(scales[slot]));
}

__global__ void lc_out(Linear a, const H8* x, const float* scale, BF* logits, unsigned* winners, int* invalid) {
    int t = threadIdx.x, row = blockIdx.x*32+t/4;
    auto p = static_cast<const uint4*>(a.weight)[row*4+t%4];
    int j = (t%4)*4;
    float v = dot8(p.x,x[j])+dot8(p.y,x[j+1])+dot8(p.z,x[j+2])+dot8(p.w,x[j+3]);
    v += __shfl_xor(v,2,4);
    v += __shfl_xor(v,1,4);
    unsigned key = 0;
    if (!(t%4)) {
        float delta = round_bf(v*(fp(a.scales[row])*scale[0]));
        BF y = bf(fp(logits[row])+delta);
        if (!isfinite(fp(y))) atomicExch(invalid,1);
        logits[row] = y;
        // Signed BF16 -> monotone unsigned, treating +/-0 identically.
        unsigned order = (y&0x8000) ? 0x8000-(y&0x7fff) : 0x8000+y;
        key = (order<<5) | (31-t/4);
    }
    __shared__ unsigned partial[4];
    for (int i = 16; i >= 4; i >>= 1) key = max(key,__shfl_xor(key,i,32));
    if (!(t%32)) partial[t/32] = key;
    __syncthreads();
    if (!t) winners[blockIdx.x] = max(max(partial[0],partial[1]),max(partial[2],partial[3]));
}

__global__ void best_id(const unsigned* winners, DraftResult* result, int slot) {
    int id = 0;
    unsigned best = 0;
    for (int i = threadIdx.x; i < vocab/32; i += 256) {
        unsigned key = winners[i];
        if ((key>>5) > best) {
            best = key>>5;
            id = i*32+31-int(key&31);
        }
    }
    float peak = reduce<true>(float(best));
    float neg = reduce<true>(peak == float(best) ? -float(id) : -float(vocab));
    if (!threadIdx.x) result->proposals.ids[slot] = int(-neg);
}

} // namespace hy4::runtime::ops
