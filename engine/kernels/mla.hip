#include "device.hpp"
#include <stdexcept>

namespace hy4 {
namespace {
constexpr int tile = 64;

__device__ inline float2 pair(const uint16_t* p, int i) {
    auto w = reinterpret_cast<const uint32_t*>(p)[i];
    return make_float2(bf(w & 65535), __uint_as_float(w & 0xffff0000u));
}

__device__ inline float2 cached(MLA p, int id, int i) {
    if (p.cache_f32) return reinterpret_cast<const float2*>(p.cache_f32 + id*576)[i];
    return pair(p.cache + id*576, i);
}

// (q_nope W_K, q_rot). Leave the cache compressed throughout decode.
__global__ void absorb(MLA p) {
    int h = blockIdx.y, lane = threadIdx.x, col = blockIdx.x*64+lane;
    auto q = p.query+h*256;
    auto w = p.kv_b+h*448*512;
    float a = 0;
    #pragma unroll 8
    for (int i = 0; i < 192; ++i) a = fmaf(bf(w[i*512+col]), q[i], a);
    p.absorbed[h*576+col] = a;
    if (!blockIdx.x) p.absorbed[h*576+512+lane] = q[192+lane];
}

template<bool Sparse>
__global__ void splits(MLA p, int count) {
    __shared__ int slot[tile];
    __shared__ float prob[tile];
    int h = blockIdx.y, rank = blockIdx.x, t = threadIdx.x, lane = t%32;
    auto out = p.parts + (h*gridDim.x+rank)*514;
    if (t < tile) {
        int i = rank*tile+t;
        if constexpr (Sparse) {
            int id = p.ids[i];
            slot[t] = id >= 0 && id < p.length ? id : -1;
        } else {
            int length = p.position ? *p.position+1 : p.length;
            if (p.position) count = min(length,p.window);
            slot[t] = i < count ? (length-count+i)%p.capacity : -1;
        }
    }
    __syncthreads();
    auto q = reinterpret_cast<const float2*>(p.absorbed+h*576);
    for (int i = t/32; i < tile; i += 8) {
        int id = slot[i];
        float s = 0;
        if (id >= 0) {
            #pragma unroll
            for (int j = lane; j < 288; j += 32) {
                auto k = cached(p,id,j);
                s = fmaf(k.x,q[j].x,fmaf(k.y,q[j].y,s));
            }
        }
        s = sum<32>(s);
        if (lane == 0) prob[i] = id >= 0 ? s*(1.f/16.f) : -INFINITY;
    }
    __syncthreads();
    if (t < 32) {
        float a = prob[t], b = prob[t+32], peak = max32(fmaxf(a,b));
        // A sparse split can be entirely masked.
        float origin = isfinite(peak) ? peak : 0.f;
        prob[t] = a = expf(a-origin);
        prob[t+32] = b = expf(b-origin);
        float denom = sum<32>(a+b);
        if (!t) { out[512] = peak; out[513] = denom; }
    }
    __syncthreads();
    float a = 0, b = 0;
    #pragma unroll 4
    for (int i = 0; i < tile; ++i) {
        if (slot[i] >= 0) {
            auto v = cached(p,slot[i],t);
            a = fmaf(prob[i],v.x,a);
            b = fmaf(prob[i],v.y,b);
        }
    }
    reinterpret_cast<float2*>(out)[t] = make_float2(a,b);
}

// A single extra logit, with zero value, in the global denominator only.
__global__ void merge(MLA p, int n) {
    __shared__ float factor[32];
    int h = blockIdx.x, t = threadIdx.x;
    auto parts = p.parts + h*n*514;
    if (t < 32) {
        float sink = p.sink[h];
        float origin = t < n ? parts[t*514+512] : -INFINITY;
        float peak = max32(fmaxf(sink,origin));
        float z = expf(origin-peak);
        float total = sum<32>(t < n ? parts[t*514+513]*z : 0.f);
        factor[t] = z / (__shfl(total,0,32)+expf(sink-peak));
    }
    __syncthreads();
    float a = 0, b = 0;
    for (int i = 0; i < n; ++i) {
        auto v = reinterpret_cast<const float2*>(parts+i*514)[t];
        a = fmaf(factor[i],v.x,a);
        b = fmaf(factor[i],v.y,b);
    }
    reinterpret_cast<float2*>(p.context+h*512)[t] = make_float2(a,b);
}

__global__ void expand_value(MLA p) {
    int lane = threadIdx.x%32, row = blockIdx.x*8+threadIdx.x/32;
    int h = row/256;
    auto w = p.kv_b + (h*448+192+row%256)*512;
    auto x = reinterpret_cast<const float2*>(p.context+h*512);
    float s = 0;
    #pragma unroll
    for (int j = lane; j < 256; j += 32) {
        auto v = pair(w,j);
        s = fmaf(v.x,x[j].x,fmaf(v.y,x[j].y,s));
    }
    s = sum<32>(s);
    if (!lane) p.output[row] = s*sigmoid(p.gate[row]);
}
} // namespace

void mla(MLA p, hipStream_t stream) {
    if (p.window <= 0 || p.window > 2048) throw std::invalid_argument("MLA window");
    int count = p.ids ? 2048 : std::min(p.length,p.window);
    if (p.length <= 0 || p.capacity < (p.ids ? p.length : count))
        throw std::invalid_argument("MLA cache capacity");
    int n = (count+tile-1)/tile;
    absorb<<<dim3(8,p.heads),64,0,stream>>>(p);
    if (p.ids) splits<true><<<dim3(n,p.heads),256,0,stream>>>(p,count);
    else splits<false><<<dim3(n,p.heads),256,0,stream>>>(p,count);
    merge<<<p.heads,256,0,stream>>>(p,n);
    expand_value<<<p.heads*32,256,0,stream>>>(p);
}
} // namespace hy4
