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

__device__ inline void coefficients(HC p, float* coeff, int rows) {
    int t = threadIdx.x, b = blockIdx.x;
    __syncthreads();
    if (t < rows) {
        float z = coeff[t]*rsqrtf(coeff[rows]/(4*hidden)+1.e-5f);
        float v = sigmoid(fmaf(z,p.scale[t/4],p.base[t]));
        if (t < 4) coeff[t] = v+1.e-6f;
        else p.post[b*4+t-4] = 2.f*v+1.e-6f;
    }
    __syncthreads();
}

__device__ inline float mix_channel(const float* coeff, const float* x) {
    float v = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) v = fmaf(coeff[s],x[s*hidden],v);
    return v;
}

__global__ void mix(HC p) {
    __shared__ float coeff[9];
    int t = threadIdx.x, b = blockIdx.x, row = t/32;
    int rows = p.post ? 8 : 4;
    if (t < (rows+1)*32) {
        float s = sum<32>(p.scratch[b*9*chunks+t]);
        if (!(t%32)) coeff[row] = s;
    }
    coefficients(p,coeff,rows);
    for (int i = t; i < hidden; i += blockDim.x)
        p.mixed[b*hidden+i] = mix_channel(coeff,p.x+b*4*hidden+i);
}

// Every CTA owns one channel strip across all four streams. No CTA
// modifies the branch: all eight strips must see the same RMS inputs.
template<bool Shared>
__global__ void edge_norm_partial(HC p, const float* branch, const float* residual,
                                  const uint16_t* norm, float* streams) {
    int q = blockIdx.x, b = blockIdx.y, t = threadIdx.x, row = t/32, lane = t%32;
    branch += b*hidden;
    float ss = 0;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int d = t+256*j;
        float v = branch[d];
        if constexpr (Shared) v += residual[b*hidden+d];
        ss = fmaf(v,v,ss);
    }
    float inv = rsqrtf(reduce256(ss)/hidden+1.e-5f);
    __shared__ float tile[4][384];
    for (int i = t; i < 384; i += 256) {
        int d = q*384+i;
        float v = branch[d];
        if constexpr (Shared) v += residual[b*hidden+d];
        float value = (v*inv)*bf(norm[d]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int ix = (b*4+s)*hidden+d;
            streams[ix] = tile[s][i] = fmaf(value,p.post[b*4+s],streams[ix]);
        }
    }
    __syncthreads();
    // Each wave computes one projection, with one accumulator per
    // stream. Stream-major parts 8*s+q retain the original sum32 tree.
    float a[4]{}, sq = 0;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int i = j*32+lane;
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            a[s] = fmaf(tile[s][i],p.fn[(row*4+s)*hidden+384*q+i],a[s]);
        if (row < 4) sq = fmaf(tile[row][i],tile[row][i],sq);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = sum<32>(a[s]);
        if (!lane) p.scratch[(b*9+row)*chunks+8*s+q] = v;
    }
    if (row < 4) {
        sq = sum<32>(sq);
        if (!lane) p.scratch[(b*9+8)*chunks+8*row+q] = sq;
    }
}

__global__ void edge_mix(HC p, const uint16_t* norm) {
    int t = threadIdx.x, b = blockIdx.x, row = t/32;
    __shared__ float coeff[9];
    float a = sum<32>(p.scratch[b*9*chunks+t]);
    if (!(t%32)) coeff[row] = a;
    if (!row) {
        float sq = sum<32>(p.scratch[(b*9+8)*chunks+t]);
        if (!t) coeff[8] = sq;
    }
    coefficients(p,coeff,8);
    float mixed[12], ss = 0;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int d = t+256*j;
        float v = mix_channel(coeff,p.x+b*4*hidden+d);
        mixed[j] = v;
        ss = fmaf(v,v,ss);
    }
    float inv = rsqrtf(reduce256(ss)/hidden+1.e-5f);
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int d = t+256*j;
        p.mixed[b*hidden+d] = (mixed[j]*inv)*bf(norm[d]);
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
} // namespace

void hc_pre(HC p, int batch, hipStream_t stream) {
    partial<<<dim3((p.post ? 9 : 5)*chunks,batch),32,0,stream>>>(p);
    mix<<<batch,384,0,stream>>>(p);
}

void hc_edge(HC next, const float* branch, const float* residual, float* streams,
             const uint16_t* first, const uint16_t* last, int batch, hipStream_t stream) {
    dim3 grid(8,batch);
    if (residual)
        edge_norm_partial<true><<<grid,256,0,stream>>>(next,branch,residual,first,streams);
    else
        edge_norm_partial<false><<<grid,256,0,stream>>>(next,branch,nullptr,first,streams);
    edge_mix<<<batch,256,0,stream>>>(next,last);
}

void hc_post(HC p, const float* branch, float* y, int batch, hipStream_t stream) {
    residual<<<dim3(hidden/256,batch),256,0,stream>>>(p,branch,y);
}
} // namespace hy4
