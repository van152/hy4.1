#pragma once

#include "quant.hpp"

namespace hy4::runtime::mla {
using namespace ops;
constexpr int nh = 32, head = 256, latent = 512, nope = 192;
constexpr int proj = nh*head, stride = topk+queries;

__global__ void rotate(BF* q, BF* kv, int position) {
    int i = threadIdx.x, m = blockIdx.x/(nh+1), h = blockIdx.x%(nh+1);
    auto p = h == nh ? kv+m*kv_dim+latent : q+(m*nh+h)*head+nope;
    float angle = (position+m)*(1.f/powf(1.e7f,i/32.f));
    float s, c;
    sincosf(angle,&s,&c);
    float x = fp(p[2*i]), y = fp(p[2*i+1]);
    p[2*i] = bf(c*x-s*y);
    p[2*i+1] = bf(s*x+c*y);
}

// K and V weights are interleaved by head [32,192+256,512].
// (q_nope W_K) c avoids expanding every selected target row.
__global__ void absorb(const BF* q, const BF* w, float* out) {
    int h = blockIdx.y, d = blockIdx.x*128+threadIdx.x;
    float sum[queries]{};
    for (int j = 0; j < nope; ++j) {
        float k = fp(w[(h*(nope+head)+j)*latent+d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) sum[m] += fp(q[(m*nh+h)*head+j])*k;
    }
    for (int m = 0; m < queries; ++m) out[(m*nh+h)*latent+d] = sum[m];
}

// The target selection may contain -1 holes. Preserve order and append
// causal draft slots AFTER the valid history (not inside the 2048 cap).
struct History {
    const BF* kv;
    const float* kv_f32;
    const int* selected;
    int end;
};

struct Selection {
    int ids[topk], n;
};
__global__ void compact(const int* ids, int end, Selection* out, int* error) {
    __shared__ int scan[256];
    int t = threadIdx.x, count = 0;
    int local[8];
    for (int i = 0; i < 8; ++i) {
        int j = ids ? ids[8*t+i] : (8*t+i < end ? 8*t+i : -1);
        if (j >= end || j < -1) atomicExch(error,1);
        if (j >= 0 && j < end) local[count++] = j;
    }
    scan[t] = count;
    __syncthreads();
    for (int i = 1; i < 256; i *= 2) {
        int a = t >= i ? scan[t-i] : 0;
        __syncthreads();
        scan[t] += a;
        __syncthreads();
    }
    int offset = scan[t]-count;
    for (int i = 0; i < count; ++i) out->ids[offset+i] = local[i];
    if (!t) out->n = scan[255];
}

// Gather once per layer, rather than following a dependent sparse index
// inside each of 7 queries x 32 heads x two attention passes.
__global__ void gather(History history, const BF* temp, const Selection* sel, BF* rows) {
    int i = blockIdx.x, d = threadIdx.x;
    if (i >= sel->n+queries || d >= kv_dim/8) return;
    if (i < sel->n && history.kv_f32) {
        // The target keeps adjacent RoPE pairs and FP32 accumulators. Round
        // only recalled keys, never overwrite or mirror speculative history.
        auto src = history.kv_f32 + sel->ids[i]*kv_dim + d*8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) rows[i*kv_dim+d*8+j] = bf(src[j]);
        return;
    }
    const BF* src = i < sel->n ? history.kv+sel->ids[i]*kv_dim : temp+(i-sel->n)*kv_dim;
    reinterpret_cast<uint4*>(rows+i*kv_dim)[d] = reinterpret_cast<const uint4*>(src)[d];
}

__global__ void scores(const BF* rows, const Selection* sel, const BF* q,
                       const float* latent_q, float* prob) {
    int h = blockIdx.y, lane = threadIdx.x%32;
    int i = blockIdx.x*8+threadIdx.x/32;
    if (i >= sel->n+queries) return;
    const auto k = rows+i*kv_dim;
    float x[queries]{};
    for (int d = lane; d < latent; d += 32) {
        float v = fp(k[d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) x[m] += latent_q[(m*nh+h)*latent+d]*v;
    }
    for (int d = lane; d < 64; d += 32) {
        float v = fp(k[latent+d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) x[m] += fp(q[(m*nh+h)*head+nope+d])*v;
    }
    #pragma unroll
    for (int m = 0; m < queries; ++m) {
        float score = wave_sum(x[m]);
        if (!lane && i <= sel->n+m) prob[(m*nh+h)*stride+i] = score*(1.f/16);
    }
}

__global__ void softmax(float* prob, const BF* sink, const Selection* sel) {
    int task = blockIdx.x, n = sel->n+task/nh+1;
    float* p = prob + task*stride;
    float zero = fp(sink[task%nh]), peak = zero;
    for (int i = threadIdx.x; i < n; i += blockDim.x) peak = fmaxf(peak,p[i]);
    peak = reduce<true>(peak);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        p[i] = expf(p[i]-peak);
        sum += p[i];
    }
    float denom = reduce(sum)+expf(zero-peak);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] /= denom;
}

__global__ void mix(const BF* rows, const Selection* sel, const float* prob, float* out) {
    int h = blockIdx.y, d = blockIdx.x*128+threadIdx.x;
    float y[queries]{};
    // Do not split the reduction: preserve the original FP32 summation order.
    for (int i = 0; i < sel->n; ++i) {
        float v = fp(rows[i*kv_dim+d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) y[m] += prob[(m*nh+h)*stride+i]*v;
    }
    #pragma unroll
    for (int m = 0; m < queries; ++m) {
        int task = m*nh+h;
        for (int i = sel->n; i <= sel->n+m; ++i)
            y[m] += prob[task*stride+i]*fp(rows[i*kv_dim+d]);
        out[task*latent+d] = y[m];
    }
}

__global__ void values(const float* mixed, const BF* w, BF* gate) {
    int row = blockIdx.x*4+threadIdx.x/32, h = row/head, lane = threadIdx.x%32;
    auto v = w + (h*(nope+head)+nope+row%head)*latent;
    float sum[queries]{};
    for (int d = lane; d < latent; d += 32) {
        float x = fp(v[d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) sum[m] += x*mixed[(m*nh+h)*latent+d];
    }
    for (int m = 0; m < queries; ++m) {
        int i = m*proj+row;
        float y = wave_sum(sum[m]);
        if (!lane) gate[i] = bf(round_bf(y)*sigmoid(fp(gate[i])));
    }
}

struct Scratch {
    DeviceBuffer<Selection> sel{1};
    DeviceBuffer<BF> rows{stride*kv_dim};
    DeviceBuffer<float> latent_state{queries*nh*latent}, prob{queries*nh*stride};
    void attend(hipStream_t s, History history, int pos, BF* q, BF* kv,
                const BF* w, const BF* sink, BF* gate, int* error) {
        auto* x = latent_state.ptr;
        compact<<<1,256,0,s>>>(history.selected,history.end,sel.ptr,error);
        rotate<<<queries*(nh+1),32,0,s>>>(q,kv,pos);
        absorb<<<dim3(latent/128,nh),128,0,s>>>(q,w,x);
        gather<<<stride,128,0,s>>>(history,kv,sel.ptr,rows.ptr);
        scores<<<dim3((stride+7)/8,nh),256,0,s>>>(rows.ptr,sel.ptr,q,x,prob.ptr);
        softmax<<<queries*nh,256,0,s>>>(prob.ptr,sink,sel.ptr);
        mix<<<dim3(latent/128,nh),128,0,s>>>(rows.ptr,sel.ptr,prob.ptr,x);
        values<<<proj/4,128,0,s>>>(x,w,gate);
    }
};

}  // namespace hy4::runtime::mla
