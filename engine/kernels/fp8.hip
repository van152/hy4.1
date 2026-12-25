#include "device.hpp"
#include <stdexcept>

namespace hy4 {
namespace {
// E4M3FN (bias 7), not AMD FNUZ. Rebias directly to binary32.
// Subnormals have no leading 1 and use exponent 1-bias, not 0-bias.
[[maybe_unused]] __device__ inline float decode(unsigned code) {
    unsigned mag = code & 127;
    float v = __uint_as_float((120u<<23) + (mag<<20));
    if (mag < 8) v = 2.f*v - 1.f/64.f;
    if (mag == 127) v = NAN;
    return (code & 128) ? -v : v;
}

template<int Width, int Threads>
__global__ void roundtrip(const float* x, float* y) {
    constexpr int count = Width/Threads;
    int t = threadIdx.x, i = blockIdx.x*Width+t;
    float a[count], peak = 0;
    #pragma unroll
    for (int j = 0; j < count; ++j) {
        a[j] = x[i+Threads*j];
        peak = fmaxf(peak, fabsf(a[j]));
    }
    float largest = max32(peak);
    if constexpr (Threads > 32) {
        __shared__ float peaks[Threads/32];
        if (!(t%32)) peaks[t/32] = largest;
        __syncthreads();
        largest = max32(t%32 < Threads/32 ? peaks[t%32] : 0.f);
    }
    float scale = largest > 0.f ? largest/448.f : 1.f;
    #pragma unroll
    for (int j = 0; j < count; ++j) {
        float z = fminf(fabsf(a[j])/scale, 448.f);
        unsigned exponent = __float_as_uint(z) >> 23;
        // Round to nearest even at the local ULP, including E4M3 subnormals.
        float step = __uint_as_float((max(exponent,121u)-3u)<<23);
        y[i+Threads*j] = copysignf(nearbyintf(z/step)*step*scale, a[j]);
    }
}

template<int B>
__global__ void linear(Linear w, const float* __restrict__ x, float* y) {
    int lane = threadIdx.x % 32;
    int r = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    x += size_t(blockIdx.y)*B*w.cols;
    y += size_t(blockIdx.y)*B*w.rows;
    auto words = reinterpret_cast<const uint32_t*>(w.weight) + r*(w.cols/4);
    auto s = w.scale + (r/128)*(w.cols/128);
    float acc[B]{};
    #pragma unroll 2
    for (int g = 0; g < w.cols/128; ++g) {
        int i = g*32 + lane;
        unsigned packed = words[i];
#if defined(__gfx1201__)
        // gfx12 implements OCP E4M3 (not the older FNUZ encoding).
        auto ab = __builtin_amdgcn_cvt_pk_f32_fp8(packed,false);
        auto cd = __builtin_amdgcn_cvt_pk_f32_fp8(packed,true);
        float a = ab[0], b = ab[1], c = cd[0], d = cd[1];
#else
        float a = decode(packed), b = decode(packed>>8);
        float c = decode(packed>>16), d = decode(packed>>24);
#endif
        float scale = bf(s[g]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            auto v = reinterpret_cast<const float4*>(x + t*w.cols)[i];
            float dot = fmaf(a,v.x,fmaf(b,v.y,fmaf(c,v.z,d*v.w)));
            acc[t] = fmaf(dot, scale, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        float v = sum<32>(acc[t]);
        if (!lane) y[t*w.rows+r] = v;
    }
}
} // namespace

void fp8_roundtrip(const float* x, float* y, int groups128, hipStream_t stream) {
    roundtrip<128,32><<<groups128,32,0,stream>>>(x, y);
}

void fp8_tokens(const float* x, float* y, int tokens, hipStream_t stream) {
    roundtrip<dim,256><<<tokens,256,0,stream>>>(x,y);
}

void fp8_linear(Linear w, const float* x, float* y, int batch, hipStream_t stream) {
    if (w.rows <= 0 || w.cols <= 0 || w.rows%128 || w.cols%128)
        throw std::invalid_argument("128x128 FP8 blocks required");
    if (batch < 1 || batch > 32768) throw std::invalid_argument("FP8 batch");
    int full = batch/8*8;
    if (full) linear<8><<<dim3(w.rows/8,full/8),256,0,stream>>>(w,x,y);
    if (full == batch) return;
    x += size_t(full)*w.cols;
    y += size_t(full)*w.rows;
    batch -= full;
    // Adaptive verifier widths must share the weight read just like K=8.
    switch (batch) {
        case 1: linear<1><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 2: linear<2><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 3: linear<3><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 4: linear<4><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 5: linear<5><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 6: linear<6><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        case 7: linear<7><<<w.rows/8,256,0,stream>>>(w,x,y); break;
        default: throw std::invalid_argument("FP8 batch must be 1..8");
    }
}
} // namespace hy4
