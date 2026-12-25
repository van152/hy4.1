#pragma once

#include "ops.hpp"
#include "dfly.hpp"

namespace hy4::runtime::ops {

inline Linear fp8(Weights& w, const std::string& name, size_t n, size_t k) {
    return {w.get(name+".weight",DType::F8_E4M3,{n,k}),
            static_cast<const BF*>(w.get(name+".weight_scale",DType::BF16,{n/128,k/128})),
            nullptr,int(n),int(k)};
}
inline Linear int4_group(Weights& w, const std::string& name, size_t n, size_t k) {
    return {w.get(name+".weight_packed",DType::I32,{n,k/8}),
            static_cast<const BF*>(w.get(name+".weight_scale",DType::BF16,{n,k/128})),
            nullptr,int(n),int(k)};
}

__device__ inline float decode_fn(unsigned u) {
    unsigned mag = u & 127;
    float v = mag < 8 ? mag*(1.f/512.f) : __uint_as_float((mag<<20)+(120u<<23));
    if (mag == 127) v = NAN;
    return u & 128 ? -v : v;
}

// One scale per tensor (block FP8), per 128 inputs (private head), or
// per token (LC). Use FN subnormals and ties-to-even, not FNUZ or pow2 scales.
__global__ void qdq(const BF* input, float* out, int n) {
    int base = blockIdx.x*n;
    float peak = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        peak = fmaxf(peak,fabsf(fp(input[base+i])));
    float scale = fmaxf(reduce<true>(peak)/448.f,0x1p-126f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = fp(input[base+i]);
        float v = fminf(fabsf(x)/scale,448.f);
        int e = max(118,int(__float_as_uint(v)>>23)-3);
        float step = __uint_as_float(unsigned(e)<<23);
        out[base+i] = copysignf(rintf(v/step)*step*scale,x);
    }
}

// 32 lanes x four adjacent weights = one complete group. Accumulate all
// seven draft queries per weight load. LC runs one dependent slot at a time.
template<bool Packed, int M>
__global__ void lowbit_mm(Linear a, const BF* input, const float* q, BF* y) {
    int row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    const auto* scales = a.scales + (Packed ? row : row/128)*(a.k/128);
    float sums[M]{};
    for (int j = 4*lane; j < a.k; j += 128) {
        int offset = (row*a.k + j)/4;
        unsigned bits = Packed ? static_cast<const uint16_t*>(a.weight)[offset]
                               : static_cast<const uint32_t*>(a.weight)[offset];
        float scale = fp(scales[j/128]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w = Packed ? float(int((bits>>(4*i))&15)-8) : decode_fn(bits>>(8*i));
            w *= scale;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                int at = m*a.k+j+i;
                sums[m] += w*(q ? q[at] : fp(input[at]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = wave_sum(sums[m]);
        if (!lane) y[m*a.n+row] = bf(v);
    }
}

struct Quant {
    hipStream_t stream;
    float* buf;  // null = BF16 activation control
    void draft(Linear a, const BF* x, BF* y, bool head = false) const {
        if (buf) {
            int n = queries*a.k;
            qdq<<<head ? n/128 : 1,256,0,stream>>>(x,buf,head ? 128 : n);
        }
        lowbit_mm<false,queries><<<a.n/4,128,0,stream>>>(a,x,buf,y);
    }
    void lc(Linear a, const BF* x, BF* y) const {
        if (buf) qdq<<<1,256,0,stream>>>(x,buf,a.k);
        lowbit_mm<true,1><<<a.n/4,128,0,stream>>>(a,x,buf,y);
    }
};

}  // namespace hy4::runtime::ops
