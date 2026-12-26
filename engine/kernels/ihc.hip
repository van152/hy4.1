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

__global__ void mix(HC p) {
    __shared__ float coeff[9];
    int t = threadIdx.x, b = blockIdx.x, row = t/32;
    int rows = p.post ? 8 : 4;
    if (t < (rows+1)*32) {
        float s = sum<32>(p.scratch[b*9*chunks+t]);
        if (!(t%32)) coeff[row] = s;
    }
    __syncthreads();
    if (t < rows) {
        float z = coeff[t]*rsqrtf(coeff[rows]/(4*hidden)+1.e-5f);
        float v = sigmoid(fmaf(z,p.scale[t/4],p.base[t]));
        if (t < 4) coeff[t] = v+1.e-6f;
        else p.post[b*4+t-4] = 2.f*v+1.e-6f;
    }
    __syncthreads();
    for (int i = t; i < hidden; i += blockDim.x) {
        float y = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) y = fmaf(coeff[j],p.x[(b*4+j)*hidden+i],y);
        p.mixed[b*hidden+i] = y;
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

void hc_post(HC p, const float* branch, float* y, int batch, hipStream_t stream) {
    residual<<<dim3(hidden/256,batch),256,0,stream>>>(p,branch,y);
}
} // namespace hy4
