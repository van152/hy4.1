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

// Checkpoint chunks end on 128-value boundaries, not necessarily rows.
// Each group is written directly into its final Wave32 tile.
__global__ void compress(const uint8_t* src, uint8_t* dst, int groups, int start) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int group = start+i/16, row = group/groups, g = group%groups;
    int tile = (row/16)*groups+g, r = row%16, j = i/2%8, lane = i%2*16+r;
    auto base = dst+tile*16*fp6_bytes;
    float w[8], peak = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = fabsf(decode(src[i*8+k]));
        peak = fmaxf(peak,w[k]);
    }
    #pragma unroll
    for (int d = 2; d; d /= 2) peak = fmaxf(peak,__shfl_xor(peak,d,4));
    int e = peak ? int(ceilf(log2f(peak/30.f))) : 0;
    float step = ldexpf(1.f,e);
    if (!(i%4)) base[1536+4*r+j/2] = max(0,8*(e+8));

    unsigned low = 0, high = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float a = w[k]/step;
        float unit = a <= 8.f ? .5f : a <= 16.f ? 1.f : 2.f;
        float v = nearbyintf(a/unit)*unit;
        unsigned m = v <= 8.f ? v*2 : v <= 16.f ? v+8 : v*.5f+16;
        // For e<=-8 the rounded E4M3 magnitude fits in five bits.
        if (e <= -8) {
            float x = v*step;
            m = x < 1.f/64 ? unsigned(x*512) : (__float_as_uint(x)>>20)-960;
        }
        // Put sign next to the three low bits for byte-parallel expansion.
        unsigned nibble = (m&7) | ((src[i*8+k]&128)>>4);
        low |= nibble << ((k%4)*8+(k/4)*4);
        high |= (m>>3) << ((k%4)*8+(k/4)*2);
    }
    reinterpret_cast<unsigned*>(base)[(j/4*32+lane)*4+j%4] = low;
    high |= __shfl_xor(high,2,16)<<4;
    if (!(j%2)) reinterpret_cast<unsigned*>(base+1024)[lane*4+j/2] = high;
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

// Adjacent rows share both the 128-row scale block and every float4
// activation. Keep single-token GEMV fully parallel for small projections.
template<int B> constexpr int panel = B >= 4 ? 2 : 1;

template<int B>
__global__ void linear(Linear w, const float* __restrict__ x, float* y) {
    constexpr int rows = panel<B>;
    int lane = threadIdx.x % 32;
    int r = (blockIdx.x*blockDim.x+threadIdx.x)/32*rows;
    x += size_t(blockIdx.y)*B*w.cols;
    y += size_t(blockIdx.y)*B*w.rows;
    auto words = reinterpret_cast<const uint32_t*>(w.weight) + r*(w.cols/4);
    auto s = w.scale + (r/128)*(w.cols/128);
    float acc[rows][B]{};
    #pragma clang loop unroll_count(rows == 1 ? 2 : 1)
    for (int g = 0; g < w.cols/128; ++g) {
        int i = g*32 + lane;
        // Keeping weights live instead of B input vectors saves 12 VGPRs
        // at K=8 on Wave64 while still loading each activation once.
        float4 weights[rows];
        float scale = bf(s[g]);
        #pragma unroll
        for (int j = 0; j < rows; ++j) {
            unsigned packed = words[j*(w.cols/4)+i];
#if defined(__gfx1201__)
            // gfx12 implements OCP E4M3 (not the older FNUZ encoding).
            auto ab = __builtin_amdgcn_cvt_pk_f32_fp8(packed,false);
            auto cd = __builtin_amdgcn_cvt_pk_f32_fp8(packed,true);
            float a = ab[0], b = ab[1], c = cd[0], d = cd[1];
#else
            float a = decode(packed), b = decode(packed>>8);
            float c = decode(packed>>16), d = decode(packed>>24);
#endif
            weights[j] = make_float4(a,b,c,d);
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            auto v = reinterpret_cast<const float4*>(x + t*w.cols)[i];
            #pragma unroll
            for (int j = 0; j < rows; ++j) {
                auto wj = weights[j];
                float dot = fmaf(wj.x,v.x,fmaf(wj.y,v.y,fmaf(wj.z,v.z,wj.w*v.w)));
                acc[j][t] = fmaf(dot,scale,acc[j][t]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < rows; ++j) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float v = sum<32>(acc[j][t]);
            if (!lane) y[t*w.rows+r+j] = v;
        }
    }
}
template<int B>
void launch(Linear w, const float* x, float* y, hipStream_t stream, int tiles = 1) {
    dim3 grid(w.rows/(8*panel<B>),tiles);
    linear<B><<<grid,256,0,stream>>>(w,x,y);
}
} // namespace

void pack_fp6(const void* src, void* dst, int cols, int first, int count, hipStream_t s) {
    if (cols%128 || first%128 || count%1024) throw std::invalid_argument("invalid FP6 chunk");
    compress<<<count/1024,128,0,s>>>(static_cast<const uint8_t*>(src),
                                    static_cast<uint8_t*>(dst),cols/128,first/128);
}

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
    if (full) launch<8>(w,x,y,stream,full/8);
    if (full == batch) return;
    x += size_t(full)*w.cols;
    y += size_t(full)*w.rows;
    batch -= full;
    // Adaptive verifier widths must share the weight read just like K=8.
    switch (batch) {
        case 1: launch<1>(w,x,y,stream); break;
        case 2: launch<2>(w,x,y,stream); break;
        case 3: launch<3>(w,x,y,stream); break;
        case 4: launch<4>(w,x,y,stream); break;
        case 5: launch<5>(w,x,y,stream); break;
        case 6: launch<6>(w,x,y,stream); break;
        case 7: launch<7>(w,x,y,stream); break;
        default: throw std::invalid_argument("FP8 batch must be 1..8");
    }
}
} // namespace hy4
