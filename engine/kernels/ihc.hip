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

template<bool Norm>
__global__ void mix(HC p, const uint16_t* gamma) {
    __shared__ float coeff[9];
    int t = threadIdx.x, b = blockIdx.x;
    int rows = p.post ? 8 : 4;
    for (int i = t; i < (rows+1)*32; i += (Norm ? 256 : 384)) {
        float s = sum<32>(p.scratch[b*9*chunks+i]);
        if (!(i%32)) coeff[i/32] = s;
    }
    __syncthreads();
    if (t < rows) {
        float z = coeff[t]*rsqrtf(coeff[rows]/(4*hidden)+1.e-5f);
        float v = sigmoid(fmaf(z,p.scale[t/4],p.base[t]));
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
        float inv = rsqrtf(sum256(ss)/hidden+1.e-5f);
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
} // namespace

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
