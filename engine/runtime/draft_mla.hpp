#pragma once

#include "quant.hpp"

namespace hy4::runtime::mla {
using namespace ops;
constexpr int nh = 32, head = 256, latent = 512, nope = 192;
constexpr int proj = nh*head, stride = topk+8;

__global__ void rotate(BF* q, BF* kv, int position, const int* current = nullptr) {
    if (current) position = *current;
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
// Four successive terms in each logical lane's dot are adjacent.
__device__ inline int interleave(int d) {
    return (d & ~127) + (d%32)*4 + d%128/32;
}

__global__ void absorb(const BF* q, const BF* w, float* out) {
    int h = blockIdx.y, d = blockIdx.x*128+threadIdx.x;
    float sum[queries]{};
    #pragma unroll 8
    for (int j = 0; j < nope; ++j) {
        float k = fp(w[(h*(nope+head)+j)*latent+d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m) sum[m] += fp(q[(m*nh+h)*head+j])*k;
    }
    for (int m = 0; m < queries; ++m) out[(m*nh+h)*latent+interleave(d)] = sum[m];
}

// The target selection may contain -1 holes. Preserve order and append
// causal draft slots AFTER the valid history (not inside the 2048 cap).
struct History {
    KVView kv;
    const int* selected;
    int end;
};
struct Selection {
    int ids[topk], n;
};
__global__ void compact(const int* ids, int end, Selection* out, int* error,
                        const History* live = nullptr) {
    if (live) { ids = live->selected; end = live->end; }
    __shared__ int scan[8];
    int t = threadIdx.x, lane = t%32, count = 0;
    int local[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = ids ? ids[8*t+i] : (8*t+i < end ? 8*t+i : -1);
        if (j >= end || j < -1) atomicExch(error,1);
        local[i] = j >= 0 && j < end ? j : -1;
        count += local[i] >= 0;
    }
    int prefix = count;
    for (int i = 1; i < 32; i *= 2) {
        int v = __shfl_up(prefix,i,32);
        if (lane >= i) prefix += v;
    }
    if (lane == 31) scan[t/32] = prefix;
    __syncthreads();
    int offset = prefix-count;
    #pragma unroll
    for (int i = 0; i < 7; ++i) if (i < t/32) offset += scan[i];
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (local[i] >= 0) out->ids[offset++] = local[i];
    if (t == 255) out->n = offset;
}

// Gather once per layer, rather than following a dependent sparse index
// inside each of 7 queries x 32 heads x two attention passes.
__global__ void gather(History history, const BF* temp, const Selection* sel, BF* rows) {
    int i = blockIdx.x, d = threadIdx.x;
    // The score kernel fetches four keys at a time, masking tail stores.
    if (i >= (sel->n+queries+3)/4*4 || d >= kv_dim/8) return;
    if (i < sel->n && history.kv.format != KVFormat::bf16) {
        // Both sides use adjacent RoPE pairs. Round only recalled rows.
        int slot = sel->ids[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) rows[i*kv_dim+d*8+j] = bf(history.kv.load(slot,d*8+j));
        return;
    }
    const BF* src = i < sel->n ? static_cast<const BF*>(history.kv.data)+sel->ids[i]*kv_dim
                               : temp+min(i-sel->n,queries-1)*kv_dim;
    reinterpret_cast<uint4*>(rows+i*kv_dim)[d] = reinterpret_cast<const uint4*>(src)[d];
}

// Permute the 512 latent coordinates to match absorb() once, instead
// of gathering four separate BF16 lanes in each head. Keep the RoPE
// tail row-major. Only the temporary draft rows change, never target KV.
__global__ void gather_lanes(History history, const BF* temp, const Selection* sel, BF* rows,
                             const History* live = nullptr) {
    if (live) history = *live;
    int i = blockIdx.x, t = threadIdx.x;
    if (i >= (sel->n+queries+3)/4*4) return;
    bool real = i < sel->n;
    int slot = real ? sel->ids[i] : min(i-sel->n,queries-1);
    auto load = [&](int d) -> BF {
        if (!real) return temp[slot*kv_dim+d];
        if (history.kv.format == KVFormat::bf16)
            return static_cast<const BF*>(history.kv.data)[slot*kv_dim+d];
        return bf(history.kv.load(slot,d));
    };
    int d = t/32*128+t%32;
    ushort4 v{load(d),load(d+32),load(d+64),load(d+96)};
    *reinterpret_cast<ushort4*>(rows+i*kv_dim+4*t) = v;
    if (t < 64) rows[i*kv_dim+latent+t] = load(latent+t);
}

// One logical wave reuses each query fragment across several keys (or
// value-projection rows). Preserve the 32-lane FP32 dot reduction order.
template<bool Value, int R, bool Lanes = false>
__global__ void attend_dot(const BF* w, const float* x, const BF* q,
                           const Selection* sel, float* prob, BF* gate) {
    int h = blockIdx.y, lane = threadIdx.x%32;
    static_assert(!Lanes || (!Value && R == 4));
    int i = (blockIdx.x*(Lanes ? 2 : 4)+threadIdx.x/32)*R;
    int n = Value ? head : sel->n+queries;
    if (i >= n) return;
    constexpr int k = Value ? latent : kv_dim;
    if constexpr (Value) w += (h*(nope+head)+nope)*latent;
    float sums[R][queries]{};
    #pragma clang loop unroll_count(Lanes ? 2 : 1)
    for (int base = 0; base < latent; base += 128) {
        float v[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (Lanes) {
                auto p = *reinterpret_cast<const ushort4*>(w+(i+r)*k+base+lane*4);
                v[r][0] = fp(p.x); v[r][1] = fp(p.y);
                v[r][2] = fp(p.z); v[r][3] = fp(p.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) v[r][j] = fp(w[(i+r)*k+base+lane+j*32]);
            }
        }
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            auto z = *reinterpret_cast<const float4*>(x+(m*nh+h)*latent+base+lane*4);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                sums[r][m] += v[r][0]*z.x;
                sums[r][m] += v[r][1]*z.y;
                sums[r][m] += v[r][2]*z.z;
                sums[r][m] += v[r][3]*z.w;
            }
        }
    }
    if constexpr (!Value) {
        #pragma unroll
        for (int d = lane; d < 64; d += 32) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float v = fp(w[(i+r)*k+latent+d]);
                #pragma unroll
                for (int m = 0; m < queries; ++m)
                    sums[r][m] += v*fp(q[(m*nh+h)*head+nope+d]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < queries; ++m) {
            float y = sum0(sums[r][m]);
            if constexpr (Value) {
                int j = (m*nh+h)*head+i+r;
                if (!lane) gate[j] = bf(round_bf(y)*sigmoid(fp(gate[j])));
            } else if (!lane && i+r <= sel->n+m)
                prob[(m*nh+h)*stride+i+r] = y*(1.f/16);
        }
    }
}

__global__ void softmax(float* prob, const BF* sink, const Selection* sel, int* error) {
    int task = blockIdx.x, n = sel->n+task/nh+1;
    float* p = prob + task*stride;
    float zero = fp(sink[task%nh]), peak = zero;
    if (!threadIdx.x && !isfinite(zero)) atomicExch(error,1);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (!isfinite(p[i])) atomicExch(error,1);
        peak = fmaxf(peak,p[i]);
    }
    peak = reduce<true>(peak);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        p[i] = expf(p[i]-peak);
        sum += p[i];
    }
    float denom = reduce(sum)+expf(zero-peak);
    for (int i = threadIdx.x; i < sel->n+queries; i += blockDim.x)
        p[i] = i < n ? p[i]/denom : 0.f;
}

// Produce one FP32 partial per 64 selected rows. The grid is fixed even
// with holes or repeated indices; the count stays entirely on the device.
constexpr int chunk = 64, splits = (stride+chunk-1)/chunk, states = queries*nh*latent;
__global__ void mix(const BF* rows, const Selection* sel, const float* prob, float* partial) {
    int h = blockIdx.y, d = blockIdx.x*128+threadIdx.x;
    int start = blockIdx.z*chunk, n = sel->n+queries-start;
    if (sel->n <= chunk && start) return;
    if (sel->n > chunk) n = min(n,chunk);
    if (n <= 0) return;
    float y[queries]{};
    #pragma unroll 4
    for (int i = 0; i < n; ++i) {
        float v = fp(rows[(start+i)*kv_dim+d]);
        #pragma unroll
        for (int m = 0; m < queries; ++m)
            if (start+i <= sel->n+m) y[m] += prob[(m*nh+h)*stride+start+i]*v;
    }
    #pragma unroll
    for (int m = 0; m < queries; ++m)
        partial[blockIdx.z*states+(m*nh+h)*latent+d] = y[m];
}

__global__ void merge(const Selection* sel, const float* partial, float* out) {
    int i = blockIdx.x*256+threadIdx.x;
    float v = 0;
    #pragma unroll 4
    for (int j = 0; j < (sel->n <= chunk ? 1 : sel->n+queries); j += chunk)
        v += partial[(j/chunk)*states+i];
    out[interleave(i)] = v;
}

// Broadcast seven probabilities per key through LDS. All complete chunks
// share a branch-free FP32 dot; mask only the tile containing the tail.
template<int Channels>
__global__ __launch_bounds__(128) void fast_mix(const BF* rows, const Selection* sel,
                                                const float* prob, float* partial) {
    static_assert(Channels == 2 || Channels == 4);
    static_assert(latent%(128*Channels) == 0);
    using Input = unsigned short __attribute__((ext_vector_type(Channels)));
    using Acc = float __attribute__((ext_vector_type(Channels)));
    int h = blockIdx.y, t = threadIdx.x, d = (blockIdx.x*128+t)*Channels;
    int count = sel->n;
    int parts = count <= chunk ? 1 : (count+queries+chunk-1)/chunk;
    __shared__ float p[queries][chunk];
    // Repeated IDs may give more chunks than predicted by history.end.
    for (int part = blockIdx.z; part < parts; part += gridDim.z) {
        int start = part*chunk;
        int n = min(chunk,max(count-start,0));
        if (part != int(blockIdx.z)) __syncthreads();
        #pragma unroll
        for (int i = t; i < queries*chunk; i += 128) {
            int m = i/chunk, j = i%chunk;
            if (j < n) p[m][j] = prob[(m*nh+h)*stride+start+j];
        }
        __syncthreads();
        Acc y[queries]{};
        #pragma unroll 4
        for (int j = 0; j < n; ++j) {
            auto v = *reinterpret_cast<const Input*>(rows+(start+j)*kv_dim+d);
            #pragma unroll
            for (int m = 0; m < queries; ++m) {
                #pragma unroll
                for (int c = 0; c < Channels; ++c) y[m][c] += p[m][j]*fp(v[c]);
            }
        }
        int end = min(count+queries,parts == 1 ? chunk+queries : start+chunk);
        for (int i = start+n; i < end; ++i) {
            auto v = *reinterpret_cast<const Input*>(rows+i*kv_dim+d);
            #pragma unroll
            for (int m = 0; m < queries; ++m)
                if (i <= count+m) {
                    float w = prob[(m*nh+h)*stride+i];
                    #pragma unroll
                    for (int c = 0; c < Channels; ++c) y[m][c] += w*fp(v[c]);
                }
        }
        #pragma unroll
        for (int m = 0; m < queries; ++m)
            *reinterpret_cast<Acc*>(partial+part*states+(m*nh+h)*latent+d) = y[m];
    }
}

// Each partial already follows interleave(). Add chunks in the original
// order; the value projection can consume the resulting float4 directly.
__global__ void merge_lanes(const Selection* sel, const float* partial, float* out) {
    using Vec = float __attribute__((ext_vector_type(4)));
    static_assert(states%(4*128) == 0);
    int i = blockIdx.x*128+threadIdx.x;
    Vec v{};
    #pragma unroll 4
    for (int j = 0; j < (sel->n <= chunk ? 1 : sel->n+queries); j += chunk)
        v += reinterpret_cast<const Vec*>(partial)[(j/chunk)*(states/4)+i];
    reinterpret_cast<Vec*>(out)[i] = v;
}

struct Scratch {
    DeviceBuffer<Selection> sel{1};
    DeviceBuffer<BF> rows{stride*kv_dim};
    DeviceBuffer<float> latent_state{states}, prob{queries*nh*stride}, partial{splits*states};
    void attend(hipStream_t s, History history, int pos, BF* q, BF* kv,
                const BF* w, const BF* sink, BF* gate, int* error, DFly::Marker mark) {
        auto* x = latent_state.ptr;
        compact<<<1,256,0,s>>>(history.selected,history.end,sel.ptr,error);
        rotate<<<queries*(nh+1),32,0,s>>>(q,kv,pos);
        absorb<<<dim3(latent/128,nh),128,0,s>>>(q,w,x);
        gather<<<stride,128,0,s>>>(history,kv,sel.ptr,rows.ptr);
        if (mark) mark("absorb",s);
        attend_dot<false,4><<<dim3((stride+15)/16,nh),128,0,s>>>(
            rows.ptr,x,q,sel.ptr,prob.ptr,nullptr);
        softmax<<<queries*nh,256,0,s>>>(prob.ptr,sink,sel.ptr,error);
        if (mark) mark("score",s);
        mix<<<dim3(latent/128,nh,splits),128,0,s>>>(rows.ptr,sel.ptr,prob.ptr,partial.ptr);
        merge<<<states/256,256,0,s>>>(sel.ptr,partial.ptr,x);
        if (mark) mark("mix",s);
        attend_dot<true,2><<<dim3(head/8,nh),128,0,s>>>(
            w,x,nullptr,nullptr,nullptr,gate);
    }
};

}  // namespace hy4::runtime::mla
