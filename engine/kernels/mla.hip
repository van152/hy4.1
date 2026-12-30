#include "device.hpp"
#include "mla_tile.hpp"
#include "bf16_z0.hpp"
#include <stdexcept>

namespace hy4 {
namespace {
constexpr int tile = 64;

__device__ inline float2 pair(const uint16_t* p, int i) {
    auto w = reinterpret_cast<const uint32_t*>(p)[i];
    return make_float2(bf(w & 65535), __uint_as_float(w & 0xffff0000u));
}

enum class Access { indirect, contiguous_bf16, contiguous_q8, ring_bf16, selected_q8 };

template<Access A>
__device__ inline float2 cached(MLA p, int id, int i) {
    if constexpr (A == Access::contiguous_bf16 || A == Access::ring_bf16)
        return pair(static_cast<const uint16_t*>(p.cache.data)+id*576,i);
    if constexpr (A == Access::contiguous_q8 || A == Access::selected_q8) {
        auto& row = static_cast<const Q8Row*>(p.cache.data)[id];
        if (i >= 256) return pair(row.rope,i-256);
        auto& b = row.block[i/16];
        int j = 2*(i%16);
        return make_float2(float(b.d)*b.q[j],float(b.d)*b.q[j+1]);
    }
    const auto& c = p.cache;
    if (c.format == KVFormat::fp32)
        return static_cast<const float2*>(c.data)[id*288+i];
    if (c.format == KVFormat::bf16)
        return pair(static_cast<const uint16_t*>(c.data)+id*576,i);
    return make_float2(c.load(id,2*i),c.load(id,2*i+1));
}

__global__ void store_rows(void* dst, KVFormat format, int capacity, int pos, const float* rows) {
    int b = blockIdx.x, t = threadIdx.x, slot = (pos+b)%capacity;
    auto src = rows+b*576;
    if (format == KVFormat::q8_0_v1) {
        auto& row = static_cast<Q8Row*>(dst)[slot];
        // Fail the stream instead of publishing a corrupt nonzero block.
        if (t < 16 && !pack_block(row.block[t],src+t*32)) __builtin_trap();
        if (t < 64) {
            auto x = kv_bf(src[512+t]);
            if (!isfinite(src[512+t]) || !isfinite(kv_float(x))) __builtin_trap();
            row.rope[t] = x;
        }
    } else for (int d = t; d < 576; d += blockDim.x) {
        if (format == KVFormat::fp32) static_cast<float*>(dst)[slot*576+d] = src[d];
        else static_cast<uint16_t*>(dst)[slot*576+d] = kv_bf(src[d]);
    }
}

template<int B>
__global__ void absorb_z0(MLA p) {
    int h = blockIdx.y, col = blockIdx.x*64+threadIdx.x;
    float a[B]{};
    #pragma unroll 2
    for (int d = 0; d < 192; d += 16) {
        float w[16];
        z0::unpack<true>(p.kv_b,h*448+d+col/32,col%32,w);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            #pragma unroll
            for (int b = 0; b < B; ++b)
                a[b] = fmaf(w[j],p.query[(b*p.heads+h)*256+d+j],a[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        int head = b*p.heads+h;
        p.absorbed[head*576+col] = a[b];
        if (col < 64) p.absorbed[head*576+512+col] = p.query[head*256+192+col];
    }
}

template<int B, int N>
__global__ void expand_z0(MLA p) {
    int lane = threadIdx.x%32, r = (blockIdx.x*4+threadIdx.x/32)*N, h = r/256;
    float a[N][B]{};
    z0::Fragment weights[N];
    #pragma unroll
    for (int m = 0; m < N; ++m)
        weights[m] = z0::load<true>(p.kv_b,h*448+192+r%256+m,lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 w[N];
        #pragma unroll
        for (int m = 0; m < N; ++m)
            w[m] = {weights[m].value(2*j),weights[m].value(2*j+1)};
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            auto v = reinterpret_cast<const float2*>(p.context+(b*p.heads+h)*512)[32*j+lane];
            #pragma unroll
            for (int m = 0; m < N; ++m)
                a[m][b] = fmaf(w[m].x,v.x,fmaf(w[m].y,v.y,a[m][b]));
        }
    }
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float z = sum<32>(a[m][b]);
            int i = b*p.heads*256+r+m;
            if (!lane) p.output[i] = z*sigmoid(p.gate[i]);
        }
    }
}

// (q_nope W_K, q_rot). Leave the cache compressed throughout decode.
template<int B>
__global__ void absorb(MLA p) {
    int h = blockIdx.y, lane = threadIdx.x, col = blockIdx.x*64+lane;
    auto w = p.kv_b+h*448*512;
    float a[B]{};
    #pragma unroll 8
    for (int i = 0; i < 192; ++i) {
        float weight = bf(w[p.tiled ? mla_layout::key(i,col) : i*512+col]);
        #pragma unroll
        for (int b = 0; b < B; ++b)
            a[b] = fmaf(weight,p.query[(b*p.heads+h)*256+i],a[b]);
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        int head = b*p.heads+h;
        p.absorbed[head*576+col] = a[b];
        if (!blockIdx.x) p.absorbed[head*576+512+lane] = p.query[head*256+192+lane];
    }
}

// Reuse the absorbed K and V projection weights across adjacent queries.
constexpr int strip = 8;
__global__ void absorb_strip(MLA p, int queries) {
    int h = blockIdx.y, t = threadIdx.x, col = blockIdx.x*64+t;
    int base = blockIdx.z*strip;
    auto w = p.kv_b+h*448*512;
    auto q = p.query+(base*p.heads+h)*256;
    float a[strip]{};
    #pragma unroll 4
    for (int i = 0; i < 192; ++i) {
        float k = bf(w[p.tiled ? mla_layout::key(i,col) : i*512+col]);
        #pragma unroll
        for (int m = 0; m < strip; ++m)
            if (base+m < queries) a[m] = fmaf(k,q[m*p.heads*256+i],a[m]);
    }
    #pragma unroll
    for (int m = 0; m < strip; ++m) {
        if (base+m >= queries) break;
        auto y = p.absorbed+((base+m)*p.heads+h)*576;
        y[col] = a[m];
        if (!blockIdx.x) y[512+t] = q[m*p.heads*256+192+t];
    }
}

__global__ void expand_strip(MLA p, int queries) {
    int lane = threadIdx.x%32, row = blockIdx.x*8+threadIdx.x/32;
    int h = row/256, base = blockIdx.y*strip;
    auto w = p.kv_b + (h*448+192)*512;
    auto x = reinterpret_cast<const float2*>(p.context)+(base*p.heads+h)*256;
    float a[strip]{};
    #pragma unroll
    for (int j = lane; j < 256; j += 32) {
        auto v = pair(w,p.tiled ? mla_layout::value(row%256,2*j)/2 : row%256*256+j);
        #pragma unroll
        for (int m = 0; m < strip; ++m) {
            if (base+m >= queries) break;
            auto u = x[m*p.heads*256+j];
            a[m] = fmaf(v.x,u.x,fmaf(v.y,u.y,a[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < strip; ++m) {
        if (base+m >= queries) break;
        int i = (base+m)*p.heads*256+row;
        float s = sum<32>(a[m]);
        if (!lane) p.output[i] = s*sigmoid(p.gate[i]);
    }
}

template<bool Sparse, bool Single = false, Access A = Access::indirect>
__global__ void splits(MLA p) {
    __shared__ float factor;
    __shared__ int slot[tile];
    __shared__ float prob[tile];
    int h = blockIdx.z*p.heads+blockIdx.y, rank = blockIdx.x, t = threadIdx.x, lane = t%32;
    auto out = p.parts + (h*gridDim.x+rank)*514;
    int length = p.length-int(gridDim.z-1-blockIdx.z);
    if constexpr (!Sparse) {
        if (p.position) length = *p.position+1;
    }
    constexpr bool dense = A == Access::contiguous_bf16 || A == Access::contiguous_q8;
    constexpr bool full = A == Access::ring_bf16;
    int valid = min(tile,max(0,length-rank*tile));
    if constexpr (!dense) {
        if (t < tile) {
            int i = rank*tile+t;
            if constexpr (Sparse) {
                int id = p.ids[blockIdx.z*2048+i];
                slot[t] = id >= 0 && id < length ? id : -1;
            } else {
                slot[t] = causal_slot(length,p.window,p.cache.capacity,i);
            }
        }
        __syncthreads();
    }
    auto q = reinterpret_cast<const float2*>(p.absorbed+h*576);
    for (int i = t/32; i < tile; i += 8) {
        int id = dense ? (i < valid ? rank*tile+i : -1) : slot[i];
        float s = 0;
        if (id >= 0) {
            // Three-way unrolling spills on gfx906 in the bundled build.
            #pragma unroll 2
            for (int d = 0; d < 288; d += 32) {
                int j = lane+d;
                auto k = cached<A>(p,id,j);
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
        if (!t) {
            if constexpr (Single) {
                // Preserve merge's two origins and rounded partial mass.
                // Folding the sink into the local softmax changes its FP32 tree.
                float sink = p.sink[blockIdx.y], hi = fmaxf(sink,peak);
                float z = expf(peak-hi);
                factor = z / (__fmul_rn(denom,z)+expf(sink-hi));
            } else {
                out[512] = peak;
                out[513] = denom;
            }
        }
    }
    __syncthreads();
    float a = 0, b = 0;
    int count = dense ? valid : Single ? min(tile,min(length,p.window)) : tile;
    #pragma clang loop unroll_count(A == Access::indirect ? 1 : 4)
    for (int i = 0; i < count; ++i) {
        if (dense || full || Single || slot[i] >= 0) {
            auto v = cached<A>(p,dense ? rank*tile+i : slot[i],t);
            a = fmaf(prob[i],v.x,a);
            b = fmaf(prob[i],v.y,b);
        }
    }
    if constexpr (Single)
        reinterpret_cast<float2*>(p.context+h*512)[t] = make_float2(factor*a,factor*b);
    else
        reinterpret_cast<float2*>(out)[t] = make_float2(a,b);
}

// A single extra logit, with zero value, in the global denominator only.
__global__ void merge(MLA p, int n) {
    __shared__ float factor[32];
    int h = blockIdx.x, t = threadIdx.x;
    auto parts = p.parts + (blockIdx.y*p.heads+h)*n*514;
    p.context += blockIdx.y*p.heads*512;
    if (t < 32) {
        float sink = p.sink[h%p.heads];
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

template<int B> constexpr int value_rows = B >= 3 ? 2 : 1;

template<int B>
__global__ void expand_value(MLA p) {
    constexpr int rows = value_rows<B>;
    int lane = threadIdx.x%32, row = (blockIdx.x*8+threadIdx.x/32)*rows;
    int h = row/256;
    auto w = p.kv_b + (h*448+192)*512;
    float s[rows][B]{};
    // Load B context pairs once for adjacent outputs in the same head.
    // Limit unroll to avoid spilling the live accumulators on Wave64.
    #pragma clang loop unroll_count(B <= 2 ? 8 : B <= 4 ? 4 : 2)
    for (int j = lane; j < 256; j += 32) {
        float2 v[rows];
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            int col = row%256+r;
            v[r] = pair(w,p.tiled ? mla_layout::value(col,2*j)/2 : col*256+j);
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            auto x = reinterpret_cast<const float2*>(p.context+(b*p.heads+h)*512)[j];
            #pragma unroll
            for (int r = 0; r < rows; ++r)
                s[r][b] = fmaf(v[r].x,x.x,fmaf(v[r].y,x.y,s[r][b]));
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            float z = sum<32>(s[r][b]);
            int i = b*p.heads*256+row+r;
            if (!lane) p.output[i] = z*sigmoid(p.gate[i]);
        }
    }
}

void attend(MLA p, int n, int queries, hipStream_t stream) {
    dim3 grid(n,p.heads,queries);
    // Before eviction every logical index is its physical slot, including
    // short proposals. Each query still masks against its own length.
    bool dense = queries <= max_batch && !p.ids && !p.position && p.length <= p.window;
    if (dense && p.cache.format == KVFormat::bf16) {
        if (n == 1) splits<false,true,Access::contiguous_bf16><<<grid,256,0,stream>>>(p);
        else splits<false,false,Access::contiguous_bf16><<<grid,256,0,stream>>>(p);
    } else if (dense && p.cache.format == KVFormat::q8_0_v1) {
        if (n == 1) splits<false,true,Access::contiguous_q8><<<grid,256,0,stream>>>(p);
        else splits<false,false,Access::contiguous_q8><<<grid,256,0,stream>>>(p);
    } else if (p.ids && p.cache.format == KVFormat::q8_0_v1 && queries <= max_batch) {
        splits<true,false,Access::selected_q8><<<grid,256,0,stream>>>(p);
    } else if (!p.ids && !p.position && p.cache.format == KVFormat::bf16 && queries <= max_batch &&
               p.window == 512 && p.length-queries+1 >= p.window) {
        // Every row fills all eight tiles, including across a ring wrap.
        splits<false,false,Access::ring_bf16><<<grid,256,0,stream>>>(p);
    } else if (n == 1) splits<false,true><<<grid,256,0,stream>>>(p);
    else if (p.ids) splits<true><<<grid,256,0,stream>>>(p);
    else splits<false><<<grid,256,0,stream>>>(p);
    if (n > 1) merge<<<dim3(p.heads,queries),256,0,stream>>>(p,n);
}

template<int B>
void launch(MLA p, int n, hipStream_t stream) {
    if (p.packed) {
        constexpr int N = 2; // V pairs stay within each head's 256 rows.
        absorb_z0<B><<<dim3(8,p.heads),64,0,stream>>>(p);
        attend(p,n,B,stream);
        expand_z0<B,N><<<p.heads*64/N,128,0,stream>>>(p);
        return;
    }
    absorb<B><<<dim3(8,p.heads),64,0,stream>>>(p);
    attend(p,n,B,stream);
    expand_value<B><<<p.heads*32/value_rows<B>,256,0,stream>>>(p);
}
} // namespace

void store_kv(void* dst, KVFormat format, int capacity, int pos, const float* rows,
              int count, hipStream_t stream) {
    if (pos < 0 || count < 1 || count > capacity ||
        (format == KVFormat::q8_0_v1 && pos+count > capacity))
        throw std::invalid_argument("invalid cache write");
    store_rows<<<count,format == KVFormat::q8_0_v1 ? 64 : 256,0,stream>>>(
        dst,format,capacity,pos,rows);
}

void mla_tile(MLA p, int queries, hipStream_t stream) {
    if (queries == 1) return mla(p,stream);
    int end = p.length+queries-1;
    if (queries < 1 || p.length < 1 || p.window < 1 || p.window > 2048 ||
        p.cache.capacity < (p.ids ? end : std::min(end,p.window+queries-1)))
        throw std::invalid_argument("MLA tile shape");
    int n = ((p.ids ? 2048 : std::min(end,p.window))+tile-1)/tile;
    p.length = end;
    int strips = (queries+strip-1)/strip;
    absorb_strip<<<dim3(8,p.heads,strips),64,0,stream>>>(p,queries);
    attend(p,n,queries,stream);
    expand_strip<<<dim3(p.heads*32,strips),256,0,stream>>>(p,queries);
}

void mla(MLA p, hipStream_t stream, int batch) {
    if (batch > 1 && (p.position || p.length < batch ||
                      (!p.ids && p.cache.capacity < std::min(p.window+batch-1,p.length))))
        throw std::invalid_argument("incomplete batched MLA window");
    if (p.window <= 0 || p.window > 2048) throw std::invalid_argument("MLA window");
    int count = p.ids ? 2048 : std::min(p.length,p.window);
    if (p.length <= 0 || p.cache.capacity < (p.ids ? p.length : count))
        throw std::invalid_argument("MLA cache capacity");
    int n = (count+tile-1)/tile;
    switch (batch) {
        case 1: return launch<1>(p,n,stream);
        case 2: return launch<2>(p,n,stream);
        case 3: return launch<3>(p,n,stream);
        case 4: return launch<4>(p,n,stream);
        case 5: return launch<5>(p,n,stream);
        case 6: return launch<6>(p,n,stream);
        case 7: return launch<7>(p,n,stream);
        case 8: return launch<8>(p,n,stream);
        default: throw std::invalid_argument("MLA batch must be 1..8");
    }
}
} // namespace hy4
