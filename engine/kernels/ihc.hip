#include "device.hpp"

namespace hy4 {
namespace {
constexpr int hidden = 3072;
constexpr int chunks = 32;

// Split 12288-wide projections to expose enough parallelism for a single token.
// The last row computes the sum of squares (row 4 for the head, else 8).
__global__ void partial(HC p) {
    int token = blockIdx.y, row = blockIdx.x / chunks, part = blockIdx.x % chunks;
    auto x = p.x+token*4*hidden;
    auto w = row >= (p.post ? 8 : 4) ? x : p.fn+row*4*hidden;
    float a = 0;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        int d = part*384+i*32+threadIdx.x;
        a = fmaf(x[d],w[d],a);
    }
    a = sum<32>(a);
    if (!threadIdx.x) p.scratch[token*9*chunks+blockIdx.x] = a;
}

// As in sum256(), add the eight 32-lane totals in 4/2/1 order.
// Only lane zero needs the complete DPP result before the broadcast.
__device__ __forceinline__ float hc_sum256(float x) {
    __shared__ float tmp[8];
    const int t = threadIdx.x;
    float v = first_sum(x);
    if (!(t%32)) tmp[t/32] = v;
    __syncthreads();
    float r = tmp[t%8];
#if defined(__HIP_DEVICE_COMPILE__)
    r += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(r),0x104,15,15,true));
    r += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(r),0x102,15,15,true));
    r += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(r),0x101,15,15,true));
#endif
    return __shfl(r,0,32);
}

template<bool Norm, bool Bridged = false>
__global__ void mix(HC p, const uint16_t* gamma) {
    __shared__ float coeff[9];
    int t = threadIdx.x, b = blockIdx.x;
    int rows = p.post ? 8 : 4;
    // Start the two small table reads before the coefficient reduction.
    float base = Bridged ? p.base[t%8] : 0.f;
    float scale = Bridged ? p.scale[t%8/4] : 0.f;
    for (int i = t; i < (rows+1)*32; i += (Norm ? 256 : 384)) {
        float value = p.scratch[b*9*chunks+i];
        float s = Bridged ? first_sum(value) : sum<32>(value);
        if (!(i%32)) coeff[i/32] = s;
    }
    __syncthreads();
    if (t < rows) {
        float z = coeff[t]*rsqrtf(coeff[rows]/(4*hidden)+1.e-5f);
        float v = sigmoid(fmaf(z,Bridged ? scale : p.scale[t/4],Bridged ? base : p.base[t]));
        if (t < 4) coeff[t] = v+1.e-6f;
        else p.post[b*4+t-4] = 2.f*v+1.e-6f;
    }
    __syncthreads();
    auto collapse = [&](int i) {
        float y = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) y = fmaf(coeff[j],p.x[(b*4+j)*hidden+i],y);
        return y;
    };
    if constexpr (Norm) {
        // The ordinary mix uses 384 threads. Produce the same four-way
        // FMA chains with the 256-thread partition expected by RMSNorm.
        float v[hidden/256], ss = 0;
        #pragma unroll
        for (int j = 0; j < hidden/256; ++j) {
            v[j] = collapse(j*256+t);
            ss = fmaf(v[j],v[j],ss);
        }
        float inv = rsqrtf((Bridged ? hc_sum256(ss) : sum256(ss))/hidden+1.e-5f);
        #pragma unroll
        for (int j = 0; j < hidden/256; ++j) {
            int i = j*256+t;
            p.mixed[b*hidden+i] = (v[j]*inv)*bf(gamma[i]);
        }
    } else {
        for (int i = t; i < hidden; i += blockDim.x) p.mixed[b*hidden+i] = collapse(i);
    }
}

__global__ void residual(HC p, const float* branch, float* y) {
    int b = blockIdx.y, d = blockIdx.x*256+threadIdx.x;
    float v = branch[b*hidden+d];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = (b*4+j)*hidden+d;
        y[i] = fmaf(v,p.post[b*4+j],p.x[i]);
    }
}
// One CTA per residual stream. Repeating this small RMS computation is
// faster than making a single CTA write all four streams serially.
__global__ void normalized_residual(HC p, const float* branch, const float* residual,
                                    const uint16_t* gamma, float* streams) {
    int t = threadIdx.x, b = blockIdx.y, channel = b*4+blockIdx.x;
    float v[hidden/256], ss = 0;
    #pragma unroll
    for (int j = 0; j < hidden/256; ++j) {
        int i = b*hidden+256*j+t;
        v[j] = branch[i];
        if (residual) v[j] += residual[i];
        ss = fmaf(v[j],v[j],ss);
    }
    float inv = rsqrtf(sum256(ss)/hidden+1.e-5f);
    #pragma unroll
    for (int j = 0; j < hidden/256; ++j) {
        int d = 256*j+t, i = channel*hidden+d;
        float z = (v[j]*inv)*bf(gamma[d]);
        streams[i] = fmaf(z,p.post[channel],p.x[i]);
    }
}

// One CTA updates two adjacent 384-column partials of a single stream.
// Its 256 threads repeat the original full branch RMS in the original
// order. Four blocks per stream write disjoint 768-float slices, so
// aliasing p.x and streams is safe. No data crosses CTAs before mix().
template<bool Shared>
__global__ void residual_partials(HC p, const float* branch, const float* residual,
                                  const uint16_t* gamma, float* streams, const float* fn) {
    __shared__ float tmp[768];
    const int t = threadIdx.x, wave = t/32, lane = t%32;
    const int b = blockIdx.y, seg = blockIdx.x*2;
    static_assert(hidden == 4*768 && chunks == 32);
    const int channel = b*4+seg/8, sub = (seg%8)/2;
    const int start = sub*768, base = channel*hidden+start;
    // The reduction sees all twelve stripes in their original order.
    float v[12], ss = 0;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int i = b*hidden+256*j+t;
        v[j] = branch[i];
        if constexpr (Shared) v[j] += residual[i];
        ss = fmaf(v[j],v[j],ss);
    }
    float x[3], g[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        x[j] = p.x[base+256*j+t];
        g[j] = bf(gamma[start+256*j+t]);
    }
    float factor = p.post[channel];
    float inv = rsqrtf(hc_sum256(ss)/hidden+1.e-5f);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int d = 256*j+t;
        float value = fmaf((v[sub*3+j]*inv)*g[j],factor,x[j]);
        tmp[d] = value;
        streams[base+d] = value;
    }
    __syncthreads();
    // Eight waves own one projection row each. The first two also
    // produce the two square-sum partials in row 8.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float a = 0;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            int d = j*384+i*32+lane;
            float f = fn[wave*4*hidden+seg*384+d];
            a = fmaf(tmp[d],f,a);
        }
        a = first_sum(a);
        if (!lane) p.scratch[(b*9+wave)*32+seg+j] = a;
    }
    if (wave < 2) {
        float a = 0;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            float f = tmp[wave*384+i*32+lane];
            a = fmaf(f,f,a);
        }
        a = first_sum(a);
        if (!lane) p.scratch[(b*9+8)*32+seg+wave] = a;
    }
}
} // namespace

void hc_bridge(HC p, const float* branch, const float* residual, const uint16_t* gamma,
               float* streams, const float* next_fn, int batch, hipStream_t stream) {
    if (!p.x || !branch || !streams || !p.post || !gamma || !next_fn || !p.scratch || batch < 1 || batch > max_batch)
        throw std::invalid_argument("invalid HC transition");
    dim3 grid(chunks/2,batch);
    if (residual) residual_partials<true><<<grid,256,0,stream>>>(p,branch,residual,gamma,streams,next_fn);
    else residual_partials<false><<<grid,256,0,stream>>>(p,branch,nullptr,gamma,streams,next_fn);
}

void hc_finish_norm(HC p, const uint16_t* gamma, int batch, hipStream_t stream) {
    if (!p.post || !gamma || !p.scratch || batch < 1 || batch > max_batch)
        throw std::invalid_argument("invalid HC partials");
    mix<true,true><<<batch,256,0,stream>>>(p,gamma);
}

void hc_pre(HC p, int batch, hipStream_t stream) {
    partial<<<dim3((p.post ? 9 : 5)*chunks,batch),32,0,stream>>>(p);
    mix<false><<<batch,384,0,stream>>>(p,nullptr);
}

void hc_post(HC p, const float* branch, float* y, int batch, hipStream_t stream) {
    residual<<<dim3(hidden/256,batch),256,0,stream>>>(p,branch,y);
}

void hc_pre_norm(HC p, const uint16_t* gamma, int batch, hipStream_t stream) {
    if (!p.post || !gamma) throw std::invalid_argument("normalized HC requires a post vector");
    partial<<<dim3(9*chunks,batch),32,0,stream>>>(p);
    mix<true><<<batch,256,0,stream>>>(p,gamma);
}

void hc_post_norm(HC p, const float* branch, const float* residual, const uint16_t* gamma,
                  float* streams, int batch, hipStream_t stream) {
    normalized_residual<<<dim3(4,batch),256,0,stream>>>(p,branch,residual,gamma,streams);
}
} // namespace hy4
