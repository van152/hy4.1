#include "device.hpp"
#include <stdexcept>

namespace hy4 {
namespace {
// One subwave per output channel; gated softmax across the four slots in FP32.
__global__ void project_pool(Pool p) {
    int group = blockIdx.x/16, t = threadIdx.x, row = (blockIdx.x%16)*8+t/32;
    int lane = t%32;
    float v[4]{}, g[4]{};
    #pragma unroll
    for (int d = lane; d < 128; d += 32) {
        float a = p.value[row*128+d], b = p.gate[row*128+d];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x = p.keys[(group*4+i)*128+d];
            v[i] = fmaf(a,x,v[i]);
            g[i] = fmaf(b,x,g[i]);
        }
    }
    float peak = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = sum<32>(v[i]);
        g[i] = sum<32>(g[i])+p.ape[i*128+row];
        peak = fmaxf(peak,g[i]);
    }
    if (!lane) {
        float weight = 0, numerator = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float z = expf(g[i]-peak);
            weight += z;
            numerator = fmaf(z,v[i],numerator);
        }
        p.pooled[group*128+row] = numerator/weight;
    }
}

__global__ void normalize(Pool p) {
    int t = threadIdx.x;
    auto out = p.pooled+blockIdx.x*128;
    auto rot = p.cos_sin+blockIdx.x*64;
    float y[4], s = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = out[t+i*32];
        s = fmaf(y[i],y[i],s);
    }
    float inv = rsqrtf(__shfl(sum<32>(s),0,32)/128.f+1.e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) y[i] *= inv*p.norm[t+i*32];
    if (p.adjacent) {
        const int lane = t/2;
        float a = __shfl(y[2],2*lane,32), b = __shfl(y[2],2*lane+1,32);
        float c = __shfl(y[3],2*lane,32), d = __shfl(y[3],2*lane+1,32);
        out[t] = y[0];
        out[t+32] = y[1];
        out[t+64] = (t&1) ? b*rot[lane]+a*rot[lane+32] : a*rot[lane]-b*rot[lane+32];
        out[t+96] = (t&1) ? d*rot[lane+16]+c*rot[lane+48] : c*rot[lane+16]-d*rot[lane+48];
        return;
    }
    out[t] = y[0];
    out[t+32] = y[1];
    out[t+64] = y[2]*rot[t]-y[3]*rot[t+32];
    out[t+96] = y[3]*rot[t]+y[2]*rot[t+32];
}

// Short histories do not expose enough groups to saturate both devices
// with one subwave per key. Parallelize over heads instead.
__global__ void short_score(const float* q, const float* heads, const float* k, float* scores) {
    q += blockIdx.y*2048;
    heads += blockIdx.y*16;
    scores += blockIdx.y*gridDim.x;
    __shared__ float partial[16];
    int t = threadIdx.x, h = t/16;
    float s = 0;
    #pragma unroll
    for (int d = t%16; d < 128; d += 16)
        s = fmaf(q[h*128+d],k[blockIdx.x*128+d],s);
    s = sum<16>(s);
    if (t%16 == 0) partial[h] = fmaxf(s,0.f)*heads[h];
    __syncthreads();
    if (t < 16) {
        float total = sum<16>(partial[t]);
        if (!t) scores[blockIdx.x] = total*rsqrtf(16.f*128.f);
    }
}

__global__ void score(const float* q, const float* heads, const float* k, float* scores, int n) {
    // A subwave retains one key for all heads. Stage q once per 16 keys.
    q += blockIdx.y*2048;
    heads += blockIdx.y*16;
    scores += blockIdx.y*n;
    __shared__ float query[16*128];
    int t = threadIdx.x, lane = t%16, group = blockIdx.x*16+t/16;
    #pragma unroll
    for (int i = t; i < 2048; i += 256) query[i] = q[i];
    __syncthreads();
    if (group >= n) return;
    float x[8], total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = k[group*128+i*16+lane];
    #pragma unroll 4
    for (int h = 0; h < 16; ++h) {
        float s = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(query[h*128+i*16+lane],x[i],s);
        total = fmaf(fmaxf(sum<16>(s),0.f),heads[h],total);
    }
    if (!lane) scores[group] = total*rsqrtf(16.f*128.f);
}

// Exclusive scan of a 256-thread block, independent of hardware wave size.
__device__ int scan(int x) {
    __shared__ int totals[8];
    int t = threadIdx.x, lane = t%32, warp = t/32;
    int s = x;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int v = __shfl_up(s,d,32);
        if (lane >= d) s += v;
    }
    if (lane == 31) totals[warp] = s;
    __syncthreads();
    int prior = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (i < warp) prior += totals[i];
    __syncthreads();
    return prior+s-x;
}

__device__ unsigned ordered(float x) {
    if (x == 0) return 0x80000000u;
    unsigned u = __float_as_uint(x);
    return u ^ (x < 0 ? 0xffffffffu : 0x80000000u);
}

// One decode query: four histogram passes find the exact cutoff. Compact
// in group order (including deterministic low-index tie breaking), not
// score order. No device-to-host synchronization or global sort workspace.
enum Stage { Direct, Chunk, Merge };
template<Stage stage, int budget = 511>
__global__ void choose(const float* scores, int tokens, int* ids, Selection* tmp,
                       int stride, int chunks = 1) {
    scores += blockIdx.y*stride;
    if constexpr (stage != Direct) tmp += blockIdx.y;
    tokens += blockIdx.y;
    ids += blockIdx.y*2048;
    __shared__ unsigned bins[256], prefix;
    __shared__ int remaining;
    int t = threadIdx.x, groups = (tokens-1)/4;
    if (stage != Chunk && t < 4) {
        int own = groups*4+t;
        ids[budget*4+t] = own < tokens ? own : -1;
    }
    if (groups <= budget) {
        for (int i = t; i < budget*4; i += 256) ids[i] = i < groups*4 ? i : -1;
        return;
    }
    // A global winner must also be a local winner in its own chunk.
    int base = 0;
    if constexpr (stage == Chunk) {
        base = groups*blockIdx.x/chunks;
        groups = groups*(blockIdx.x+1)/chunks-base;
    }
    if constexpr (stage == Merge) groups = chunks*budget;
    auto key = [&](int i) {
        if constexpr (stage == Merge) return tmp->best[i].key;
        else return ordered(scores[base+i]);
    };
    if (!t) { prefix = 0; remaining = budget; }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned hi = prefix;
        int kth = remaining;
        bins[t] = 0;
        __syncthreads();
        for (int i = t; i < groups; i += 256) {
            unsigned u = key(i);
            if ((u & mask) == hi) atomicAdd(&bins[(u>>shift)&255],1u);
        }
        __syncthreads();
        int count = bins[255-t], before = scan(count);
        if (before < kth && before+count >= kth) {
            prefix = hi | (unsigned(255-t)<<shift);
            remaining = kth-before;
        }
        mask |= 255u<<shift;
        __syncthreads();
    }
    int lo = groups*t/256, end = groups*(t+1)/256;
    int greater = 0, equal = 0;
    for (int i = lo; i < end; ++i) {
        unsigned u = key(i);
        greater += u > prefix;
        equal += u == prefix;
    }
    int prior_greater = scan(greater);
    int ties = scan(equal);
    int rank = prior_greater+min(ties,remaining);
    for (int i = lo; i < end; ++i) {
        unsigned u = key(i);
        if (u > prefix || (u == prefix && ties++ < remaining)) {
            if constexpr (stage == Chunk) {
                tmp->best[blockIdx.x*budget+rank++] = {u,base+i};
            } else {
                int id = stage == Merge ? tmp->best[i].group : i;
                int token = 4*id;
                reinterpret_cast<int4*>(ids)[rank++] = make_int4(token,token+1,token+2,token+3);
            }
        }
    }
}
} // namespace

void select_tile(const float* q, const float* heads, const float* pooled, int tokens,
                 int queries, float* scores, int* ids, hipStream_t stream, Selection* scratch) {
    if (tokens <= 2048 || queries < 1 || tokens > max_context-(queries-1))
        throw std::invalid_argument("IndexPool tile");
    // The score stride is the last query's complete history. The radix
    // selector only visits floor(position/4) strictly earlier groups per row.
    int stride = (tokens+queries-2)/4;
    if (scratch && (tokens-1)/4 > 8192) {
        // Batch only queries using the long FMA order. As in Direct,
        // each selector masks the last tile's future groups by token count.
        int chunks = (stride+8191)/8192;
        score<<<dim3((stride+15)/16,queries),256,0,stream>>>(q,heads,pooled,scores,stride);
        choose<Chunk><<<dim3(chunks,queries),256,0,stream>>>(scores,tokens,ids,scratch,stride,chunks);
        choose<Merge><<<dim3(1,queries),256,0,stream>>>(scores,tokens,ids,scratch,stride,chunks);
        return;
    }
    if (stride > 8192) {
        // Match the single-query long reduction order, including a tile
        // straddling the short/long cutoff. No host readback.
        for (int b = 0; b < queries; ++b)
            select_keys(q+b*2048,heads+b*16,pooled,tokens+b,scores+b*stride,ids+b*2048,stream,scratch);
        return;
    }
    short_score<<<dim3(stride,queries),256,0,stream>>>(q,heads,pooled,scores);
    choose<Direct><<<dim3(1,queries),256,0,stream>>>(scores,tokens,ids,nullptr,stride);
}

void select_scored(const float* scores, int tokens, int queries, int* ids, int keep, hipStream_t stream) {
    int stride = (tokens+queries-2)/4;
    dim3 grid(1,queries);
    switch (keep) {
    case 512: choose<Direct,127><<<grid,256,0,stream>>>(scores,tokens,ids,nullptr,stride); break;
    case 1024: choose<Direct,255><<<grid,256,0,stream>>>(scores,tokens,ids,nullptr,stride); break;
    case 2048: choose<Direct><<<grid,256,0,stream>>>(scores,tokens,ids,nullptr,stride); break;
    default: throw std::invalid_argument("IndexPool selection width");
    }
}

void pool_keys(Pool p, int groups, hipStream_t stream) {
    if (groups <= 0) return;
    project_pool<<<16*groups,256,0,stream>>>(p);
    normalize<<<groups,32,0,stream>>>(p);
}

void select_keys(const float* q, const float* heads, const float* pooled,
                 int tokens, float* scores, int* ids, hipStream_t stream, Selection* scratch) {
    if (tokens < 1 || tokens > 1048576) throw std::invalid_argument("sequence length");
    int groups = (tokens-1)/4;
    if (groups > 8192) score<<<(groups+15)/16,256,0,stream>>>(q,heads,pooled,scores,groups);
    else if (groups) short_score<<<groups,256,0,stream>>>(q,heads,pooled,scores);
    if (scratch && groups > 8192) {
        int chunks = (groups+8191)/8192;
        choose<Chunk><<<chunks,256,0,stream>>>(scores,tokens,ids,scratch,groups,chunks);
        choose<Merge><<<1,256,0,stream>>>(scores,tokens,ids,scratch,groups,chunks);
    } else choose<Direct><<<1,256,0,stream>>>(scores,tokens,ids,nullptr,groups);
}
} // namespace hy4
