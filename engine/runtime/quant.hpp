#pragma once

#include "ops.hpp"
#include "dfly.hpp"
#include "draft_wmma.hpp"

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

// Logical wave32 on both cards. Row-left shifts implement the same
// FP32 reduction tree as wave_sum for lane 0; other lanes are don't-care.
__device__ inline float sum0(float x) {
    x += __shfl_xor(x,16,32);
#if defined(__HIP_DEVICE_COMPILE__)
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x108,15,15,true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x104,15,15,true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x102,15,15,true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x101,15,15,true));
#endif
    return x;
}

__device__ inline float code_fn(float x, float scale) {
    float v = fminf(fabsf(x)/scale,448.f);
    int e = max(118,int(__float_as_uint(v)>>23)-3);
    float step = __uint_as_float(unsigned(e)<<23);
    return copysignf(rintf(v/step)*step,x);
}

// Block FP8 uses ONE peak for all queries, even when K=9216.
// Repeat the cheap second-level reduction per CTA, not per element.
__global__ void peaks(const BF* input, float* parts) {
    int i = 1024*blockIdx.x+threadIdx.x;
    float peak = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) peak = fmaxf(peak,fabsf(fp(input[i+j*256])));
    peak = reduce<true>(peak);
    if (!threadIdx.x) parts[blockIdx.x] = peak;
}

__global__ void quantize(const BF* input, float* out, const float* parts, int count, int* invalid) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    float x = fp(input[i]);
    if (!isfinite(x)) atomicExch(invalid,1);
    float scale = fmaxf(reduce<true>(threadIdx.x < unsigned(count) ? parts[threadIdx.x] : 0.f),
                        1.e-12f)/448.f;
    out[i] = code_fn(x,scale)*scale;
}

// A16 control: unquantized activations, using the original L3 reduction.
// 32 lanes x four adjacent weights = one complete group. Accumulate all
// seven draft queries per weight load. LC runs one dependent slot at a time.
template<bool Packed, int M>
__global__ void lowbit_mm(Linear a, const BF* input, BF* y) {
    int row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    const auto* scales = a.scales + (Packed ? row : row/128)*(a.k/128);
    float sums[M]{};
    for (int j = 4*lane; j < a.k; j += 128) {
        int offset = (row*a.k + j)/4;
        unsigned bits = Packed ? static_cast<const uint16_t*>(a.weight)[offset]
                               : static_cast<const uint32_t*>(a.weight)[offset];
        float scale = fp(scales[j/128]);
        float w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = Packed ? float(int((bits>>(4*i))&15)-8) : decode_fn(bits>>(8*i));
            w[i] = scale*v;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int at = m*a.k+j;
            auto p = *reinterpret_cast<const ushort4*>(input+at);
            auto v = make_float4(fp(p.x),fp(p.y),fp(p.z),fp(p.w));
            sums[m] += w[0]*v.x;
            sums[m] += w[1]*v.y;
            sums[m] += w[2]*v.z;
            sums[m] += w[3]*v.w;
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = wave_sum(sums[m]);
        if (!lane) y[m*a.n+row] = bf(v);
    }
}

// gfx906 has neither WMMA nor native E4M3. Share the seven float4
// activation reads across adjacent output rows, keeping FP32 accumulators.
template<int R, bool Dense, bool Split=false>
__global__ void tile_mm(Linear a, const void* __restrict__ input, BF* y, float* partial) {
    int row = (blockIdx.x*4+threadIdx.x/32)*R, lane = threadIdx.x%32;
    float sums[R][queries]{};
    __shared__ float table[256];
    if constexpr (!Dense) {
        table[threadIdx.x] = decode_fn(threadIdx.x);
        table[threadIdx.x+128] = decode_fn(threadIdx.x+128);
        __syncthreads();
    }
    int k = Dense ? width : a.k;
    int span = Split ? k/gridDim.y : k;
    int first = Split ? span*blockIdx.y : 0;
    for (int j = first+4*lane; j < first+span; j += 128) {
        float4 w[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int i = ((row+r)*k+j)/4;
            if constexpr (Dense) {
                auto p = static_cast<const ushort4*>(a.weight)[i];
                w[r] = make_float4(fp(p.x),fp(p.y),fp(p.z),fp(p.w));
            } else {
                auto b = static_cast<const unsigned*>(a.weight)[i];
                float s = fp(a.scales[(row/128)*(k/128)+j/128]);
                w[r] = make_float4(s*table[b&255],s*table[(b>>8)&255],
                                   s*table[(b>>16)&255],s*table[b>>24]);
            }
        }
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            float4 u;
            if constexpr (Dense) {
                auto p = static_cast<const ushort4*>(input)[(m*k+j)/4];
                u = make_float4(fp(p.x),fp(p.y),fp(p.z),fp(p.w));
            } else {
                u = static_cast<const float4*>(input)[(m*k+j)/4];
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                sums[r][m] += w[r].x*u.x;
                sums[r][m] += w[r].y*u.y;
                sums[r][m] += w[r].z*u.z;
                sums[r][m] += w[r].w*u.w;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            float v = sum0(sums[r][m]);
            if (!lane) {
                if constexpr (Split) partial[(blockIdx.y*queries+m)*a.n+row+r] = v;
                else y[m*a.n+row+r] = bf(v);
            }
        }
    }
}

__global__ void merge_dot(const float* partial, BF* y, int n, int split) {
    int i = blockIdx.x*256+threadIdx.x;
    float sum = 0;
    for (int j = 0; j < split; ++j) sum += partial[j*n+i];
    y[i] = bf(sum);
}

// E4M3FN has exactly representable finite values in binary16. Shifting
// the exponent/mantissa to binary16 changes the bias by 8 (including
// subnormals), so fold 256 into the block scale. Products accumulate in FP32.
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using H4 = _Float16 __attribute__((ext_vector_type(4)));
__device__ inline H2 unpack_pair(unsigned w) {
    unsigned pair = (w&255) | ((w&0xff00)<<8);
    unsigned h = ((pair&0x007f007f)<<7) | ((pair&0x00800080)<<8);
    // E4M3FN reserves both signs of 0x7f for NaN.
    unsigned nan = ((pair&0x007f007f)+0x00010001)&0x00800080;
    return __builtin_bit_cast(H2,h|((nan>>7)*0x7c00));
}

__global__ void half_input(const BF* x, _Float16* out, float* scales, int* invalid) {
    int i = blockIdx.x*128+threadIdx.x;
    float v = fp(x[i]);
    if (!isfinite(v)) atomicExch(invalid,1);
    float s = fmaxf(reduce<true>(fabsf(v)),1.e-12f)/448.f;
    if (!threadIdx.x) scales[blockIdx.x] = s*256.f;
    out[i] = code_fn(v,s);
}

template<int R>
__global__ void dot_mm(Linear a, const H4* __restrict__ x, const float* scales, BF* y) {
#if defined(__gfx906__)
    int row = (blockIdx.x*4+threadIdx.x/32)*R, lane = threadIdx.x%32;
    float sums[R][queries]{};
    constexpr int groups = width/128;
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        float s = fp(a.scales[(row/128)*groups+g]);
        H2 w[R][2];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            unsigned b = static_cast<const unsigned*>(a.weight)[((row+r)*groups+g)*32+lane];
            w[r][0] = unpack_pair(b);
            w[r][1] = unpack_pair(b>>16);
        }
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            auto u = x[(m*groups+g)*32+lane];
            float scale = s*scales[m*groups+g];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float dot = __builtin_amdgcn_fdot2(w[r][0],u.xy,0.f,false);
                dot = __builtin_amdgcn_fdot2(w[r][1],u.zw,dot,false);
                sums[r][m] += dot*scale;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            float v = sum0(sums[r][m]);
            if (!lane) y[m*a.n+row+r] = bf(v);
        }
    }
#else
    (void)a; (void)x; (void)scales; (void)y;
#endif
}

struct Quant {
    hipStream_t stream;
    float* buf;  // null = BF16 activation control
    bool native;
    float* partial;
    int* invalid;
    int raw_rows = 0;  // pre-rounding head rows retained in partial

    // Reuse is valid only for FFN up immediately after gate (same input).
    void draft(Linear a, const BF* x, BF* y, bool head = false, bool reuse = false) const {
        if (!buf) {
            lowbit_mm<false,queries><<<a.n/4,128,0,stream>>>(a,x,y);
        } else if (native) {
            auto* packed = reinterpret_cast<Pair*>(buf);
            auto* scales = buf+2*a.k;
            auto* parts = scales+a.k/16;
            int groups = a.k/128;
            if (head) {
                pack_a<true><<<groups,128,0,stream>>>(x,packed,scales,nullptr,groups,invalid);
                mm8<true,4><<<a.n/16,128,0,stream>>>(a,packed,scales,y,partial,raw_rows);
            } else {
                if (!reuse) {
                    peaks<<<queries*a.k/1024,256,0,stream>>>(x,parts);
                    pack_a<false><<<groups,128,0,stream>>>(x,packed,scales,parts,groups,invalid);
                }
                if (a.k == width) mm8<false,16><<<a.n/16,512,0,stream>>>(a,packed,scales,y);
                else mm8<false,8><<<a.n/16,256,0,stream>>>(a,packed,scales,y);
            }
        } else if (head) {
            auto* packed = reinterpret_cast<_Float16*>(buf);
            auto* scales = buf+queries*a.k/2;
            half_input<<<queries*a.k/128,128,0,stream>>>(x,packed,scales,invalid);
            dot_mm<2><<<a.n/8,128,0,stream>>>(a,reinterpret_cast<const H4*>(buf),scales,y);
        } else {
            if (!reuse) {
                int n = queries*a.k/1024;
                auto* parts = buf+queries*a.k;
                peaks<<<n,256,0,stream>>>(x,parts);
                quantize<<<8*n,128,0,stream>>>(x,buf,parts,n,invalid);
            }
            // Reuse the MLA partial arena (not live across projections).
            int split = a.k == 1024 ? 4 : 2;
            tile_mm<4,false,true><<<dim3(a.n/16,split),128,0,stream>>>(a,buf,nullptr,partial);
            merge_dot<<<queries*a.n/256,256,0,stream>>>(partial,y,queries*a.n,split);
        }
    }

    void lc_bf16(Linear a, const BF* x, BF* y) const {
        lowbit_mm<true,1><<<a.n/4,128,0,stream>>>(a,x,y);
    }
};

}  // namespace hy4::runtime::ops
