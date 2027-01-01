#include "turbo.hpp"
#include <type_traits>
#include "../kernels/device.hpp"
#include "../kernels/mla_tile.hpp"
#include "../kernels/unpack.hpp"
#include "../kernels/bf16_z0.hpp"

namespace hy4::prefill {
namespace {
using H = _Float16 __attribute__((ext_vector_type(8)));
using F = float __attribute__((ext_vector_type(8)));
using B = short __attribute__((ext_vector_type(8)));
using I = signed char __attribute__((ext_vector_type(8)));

// gfx12 compact Wave32: lane%16 provides the A row / B column;
// lane/16 owns the low or high eight K elements and result rows.
__device__ inline F mm(H a, H b, F c) {
#if defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c);
#else
    (void)a; (void)b;
    return c; // Only dispatched on the A0 owner (gfx1201).
#endif
}

__device__ inline H half8(const float* x) {
    return __builtin_convertvector(*reinterpret_cast<const F*>(x),H);
}
__device__ inline H bf8(const uint16_t* x) {
    B v = *reinterpret_cast<const B*>(x);
    H u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = bf(v[i]);
    return u;
}

// Q W_K and context W_V^T share a 16-query tile. The rotated query
// channels bypass W_K, and the output gate follows W_V, as in mla_tile.
template<bool Value, bool Packed = false, bool Tiled = false>
__global__ void project(MLA p, int rows) {
    static_assert(!(Tiled && Packed));
    int h = blockIdx.y, l = threadIdx.x%16, part = threadIdx.x/16%2;
    constexpr int columns = 64;
    // A final empty X group per K head balances the gfx1201 dispatch.
    if (Tiled && !Value && blockIdx.x >= 512/columns) return;
    int col = blockIdx.x*columns+threadIdx.x/32*16+l;
    int base = blockIdx.z*16;
    int src = min(base+l,rows-1)*p.heads+h;
    auto w = p.kv_b+h*448*512;
    F acc{};
    #pragma clang loop unroll_count(Tiled && !Value ? 6 : 4)
    for (int k = 0; k < (Value ? 512 : 192); k += 16) {
        int i = k+part*8;
        H x, y;
        if constexpr (Value) {
            x = half8(p.absorbed+src*512+i);
            if constexpr (Tiled) y = bf8(w+192*512+mla_layout::value(col,i));
            else y = bf8(w+(192+col)*512+i);
        } else if constexpr (Tiled) {
            x = half8(p.query+src*256+i);
            y = bf8(w+mla_layout::key(i,col));
        } else if constexpr (Packed) {
            x = half8(p.query+src*256+i);
            float a[16];
            z0::unpack<true>(p.kv_b,h*448+k+col/32,col%32,a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = part ? a[8+j] : a[j];
        } else {
            x = half8(p.query+src*256+i);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = bf(w[(i+j)*512+col]);
        }
        acc = mm(x,y,acc);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int t = base+part*8+j;
        if (t >= rows) break;
        int head = t*p.heads+h;
        if constexpr (Value) {
            int dst = head*256+col;
            p.output[dst] = acc[j]*sigmoid(p.gate[dst]);
        } else {
            auto dst = reinterpret_cast<_Float16*>(p.absorbed)+t*p.heads*576;
            dst[(col/8*p.heads+h)*8+col%8] = acc[j];
            if (col < 64) dst[((512+col)/8*p.heads+h)*8+col%8] = p.query[head*256+192+col];
        }
    }
}

// One 16-column WMMA tile. Materialize the V permutation in LDS only,
// in the K order of the original matrix path (also for a partial tile).
__global__ void value_z0(MLA p, int rows) {
    __shared__ __align__(16) _Float16 tile[16][520];
    int t = threadIdx.x, h = blockIdx.y;
    int col = blockIdx.x*16;
    #pragma unroll 1
    for (int m = 0; m < 16; m += 4) {
        int r = m+t/32;
        float a[16];
        z0::unpack<true>(p.kv_b,h*448+192+col+r,t%32,a);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto v = tile[r]+j*64+t%32*2;
            v[0] = a[2*j];
            v[1] = a[2*j+1];
        }
    }
    __syncthreads();
    if (t >= 32) return;
    int l = t%16, part = t/16;
    auto x = p.absorbed+(min(l,rows-1)*p.heads+h)*512;
    F acc{};
    #pragma unroll 4
    for (int k = 0; k < 512; k += 16) {
        int i = k+part*8;
        acc = mm(half8(x+i),*reinterpret_cast<const H*>(tile[l]+i),acc);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = part*8+j;
        if (q >= rows) break;
        int dst = (q*p.heads+h)*256+col+l;
        p.output[dst] = acc[j]*sigmoid(p.gate[dst]);
    }
}

// One wave computes all 16 head scores for 16 pooled groups. Keep
// queries batched even beyond 32K; the radix pass masks future groups.
__global__ void index_scores(const float* q, const float* factors, const float* pooled,
                             int stride, float* out) {
    int t = threadIdx.x, lane = t%16, half = t/16%2;
    int token = blockIdx.y, key = blockIdx.x*64+t/32*16+lane;
    q += token*2048+lane*128;
    pooled += min(key,stride-1)*128;
    F dot{};
    #pragma unroll
    for (int d = half*8; d < 128; d += 16)
        dot = mm(half8(q+d),half8(pooled+d),dot);
    F weights = *reinterpret_cast<const F*>(factors+token*16+half*8);
    float s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        s = fmaf(fmaxf(dot[i],0.f),weights[i],s);
    s += __shfl_xor(s,16,32);
    if (!half && key < stride) out[token*stride+key] = s*rsqrtf(16.f*128.f);
}

// Unpruned queries share a packed union of their windows. Keep a
// per-query lower bound too: the window slides when the ring is full.
__device__ inline int first_key(MLA p) { return max(0,p.length-p.window); }

// Pack a causal slice once for all heads. K is [d/8,slot,8], V is
// [slot/8,d,8]. The permanent ring/DSA cache is never expanded in place.
template<bool Q8>
__global__ void gather(MLA p, int keys, H* v, int valid) {
    __shared__ _Float16 sm[16][520];
    int t = threadIdx.x, q = blockIdx.y, key = blockIdx.x*16+t/16;
    int id = p.ids ? p.ids[q*2048+key] : (first_key(p)+key)%p.cache.capacity;
    if (key >= valid) id = -1;
    auto k = reinterpret_cast<H*>(p.parts)+q*keys*72;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int g = i*16+t%16;
        H x{};
        if (id >= 0) {
            if constexpr (Q8) {
                auto& block = static_cast<const Q8Row*>(p.cache.data)[id].block[g/4];
                I bytes;
                __builtin_memcpy(&bytes,block.q+(g%4)*8,8);
                x = __builtin_convertvector(bytes,H)*block.d;
            } else x = bf8(static_cast<const uint16_t*>(p.cache.data)+id*576+g*8);
        }
        k[g*keys+key] = x;
        *reinterpret_cast<H*>(&sm[t/16][g*8]) = x;
    }
    if (t%16 < 8) {
        H x{};
        if (id >= 0) {
            auto rope = Q8 ? static_cast<const Q8Row*>(p.cache.data)[id].rope
                           : static_cast<const uint16_t*>(p.cache.data)+id*576+512;
            x = bf8(rope+t%16*8);
        }
        k[(64+t%16)*keys+key] = x;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = i*256+t;
        H x;
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sm[col/512*8+j][col%512];
        v[(q*keys/16+blockIdx.x)*1024+col] = x;
    }
}

// Exact short-history index scores. Share each query across several
// adjacent pooled keys instead of reloading it in a CTA per key. Keep
// both 16-lane reduction trees and the original per-lane FMA order.
template<int Groups, int Strips>
__global__ void score_keys(const float* q, const float* heads, const float* k,
                           float* scores, int stride) {
    const int base = blockIdx.x*Groups, row = blockIdx.y, t = threadIdx.x;
    const int lane = t%16, group = t/16;
    __shared__ float partial[Groups][16];
    q += row*2048;
    heads += row*16;
    #pragma unroll
    for (int z = 0; z < Strips; ++z) {
        int h = group+z*(16/Strips);
        float s[Groups]{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = i*16+lane;
            float a = q[h*128+d];
            #pragma unroll
            for (int j = 0; j < Groups; ++j)
                s[j] = fmaf(a,k[min(base+j,stride-1)*128+d],s[j]);
        }
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            float a = fmaxf(sum<16>(s[j]),0.f)*heads[h];
            if (!lane) partial[j][h] = a;
        }
    }
    __syncthreads();
    for (int j = group; j < Groups; j += 16/Strips) {
        float total = sum<16>(partial[j][lane]);
        if (!lane && base+j < stride) scores[row*stride+base+j] = total*rsqrtf(16.f*128.f);
    }
}

// One CTA per 16 selected keys. Stage the same Q8 lanes as gather<true>
// including a zero row for holes. Two waves score all 32 heads directly
// from LDS. Only the transposed values need to reach the next kernel.
__global__ void gather_scores(MLA p, int keys, H* v) {
    __shared__ _Float16 sm[16][584];
    int t = threadIdx.x, q = blockIdx.y, base = blockIdx.x*16;
    int row = t/16, id = p.ids[q*2048+base+row];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int g = i*16+t%16;
        H x{};
        if (id >= 0) {
            const auto& block = static_cast<const Q8Row*>(p.cache.data)[id].block[g/4];
            I bytes;
            __builtin_memcpy(&bytes,block.q+(g%4)*8,8);
            x = __builtin_convertvector(bytes,H)*block.d;
        }
        *reinterpret_cast<H*>(&sm[row][g*8]) = x;
    }
    if (t%16 < 8) {
        H x{};
        if (id >= 0) x = bf8(static_cast<const Q8Row*>(p.cache.data)[id].rope+t%16*8);
        *reinterpret_cast<H*>(&sm[row][512+t%16*8]) = x;
    }
    __syncthreads();
    if (t < 64) {
        int lane = t%16, half = t/16%2, head = t/32*16;
        auto a = reinterpret_cast<const H*>(p.absorbed)+q*32*72+head+lane;
        auto b = reinterpret_cast<const H*>(sm[lane]);
        F acc{};
        #pragma clang loop unroll_count(12)
        for (int i = 0; i < 72; i += 2) acc = mm(a[(i+half)*32],b[i+half],acc);
        bool valid = p.ids[q*2048+base+lane] >= 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            p.context[(q*32+head+8*half+i)*keys+base+lane] = valid ? acc[i]*(1.f/16.f) : -INFINITY;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = i*256+t;
        H x;
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sm[col/512*8+j][col%512];
        v[(q*keys+base)*64+col] = x;
    }
}

// With a full 512-key sliding window the causal mask depends only on the
// relative offset within this append. The first physical ring slot still
// moves after every accept or rewind: load the position inside the graph.
template<int Queries>
__global__ void window_scores(MLA p, int keys, H* values, int count) {
    static_assert(Queries == 1 || Queries == 2);
    __shared__ _Float16 sm[16][584];
    int base = blockIdx.x*16, first = blockIdx.y*Queries, t = threadIdx.x;
    int row = t/16, key = base+row;
    int slot = (*p.position+1-512+key)%p.cache.capacity;
    auto src = static_cast<const uint16_t*>(p.cache.data)+slot*576;
    #pragma unroll
    for (int g = t%16; g < 72; g += 16) {
        H x{};
        if (key < 512+count-1) x = bf8(src+g*8);
        *reinterpret_cast<H*>(sm[row]+g*8) = x;
    }
    __syncthreads();
    // One writer for the transposed V tile shared by all query rows.
    if (!first) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int col = i*256+t;
            H x;
            #pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = sm[col/512*8+j][col%512];
            values[base*64+col] = x;
        }
    }
    int q = first+t/128, lane = t%16, half = t/16%2, head = t%128/32*16;
    if (q >= count || q >= first+Queries) return;
    auto a = reinterpret_cast<const H*>(p.absorbed)+q*64*72+head+lane;
    auto b = reinterpret_cast<const H*>(sm[lane]);
    F acc{};
    #pragma unroll 6
    for (int i = 0; i < 72; i += 2) acc = mm(a[(i+half)*64],b[i+half],acc);
    bool valid = base+lane >= q && base+lane < 512+q;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        p.context[(q*64+head+8*half+i)*keys+base+lane] = valid ? acc[i]*(1.f/16.f) : -INFINITY;
}

__global__ void scores(MLA p, int keys) {
    int t = threadIdx.x, lane = t%16, part = t/16%2;
    if (int(blockIdx.x)*64 >= keys) return;
    int q = blockIdx.z, head = blockIdx.y*16;
    int key = blockIdx.x*64+t/32*16+lane;
    auto a = reinterpret_cast<const H*>(p.absorbed)+q*p.heads*72+head+lane;
    auto b = reinterpret_cast<const H*>(p.parts)+(p.ids ? q*keys*72 : 0)+key;
    F s{};
    #pragma unroll 6
    for (int i = 0; i < 72; i += 2)
        s = mm(a[(i+part)*p.heads],b[(i+part)*keys],s);
    int pos = first_key(p)+key;
    bool valid = p.ids ? p.ids[q*2048+key] >= 0
                       : pos < p.length+q && pos >= p.length+q-p.window;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        p.context[(q*p.heads+head+8*part+i)*keys+key] = valid ? s[i]*(1.f/16.f) : -INFINITY;
}

__global__ void softmax(MLA p, int keys) {
    __shared__ float tmp[8];
    int t = threadIdx.x, row = blockIdx.x;
    float* score = p.context+row*keys;
    float sink = p.sink[row%p.heads];
    float hi = sink;
    for (int i = t; i < keys; i += 256) hi = fmaxf(hi,score[i]);
    hi = max32(hi);
    if (t%32 == 0) tmp[t/32] = hi;
    __syncthreads();
    hi = max32(tmp[t%8]);
    __syncthreads();
    float mass = 0;
    for (int i = t; i < keys; i += 256) {
        float z = expf(score[i]-hi);
        score[i] = z;
        mass += z;
    }
    mass = sum<32>(mass);
    if (t%32 == 0) tmp[t/32] = mass;
    __syncthreads();
    mass = __shfl(sum<8>(tmp[t%8]),0,32)+expf(sink-hi);
    for (int i = t; i < keys; i += 256) score[i] /= mass;
}

// Fixed Agent tiles: retain the input logits and exponentials in registers.
// Keep the same lane assignment, sequential sum and two reduction trees as
// softmax(). At 576 keys the last 192 lanes have only two terms.
template<int Keys>
__global__ void tile_softmax(MLA p, int queries) {
    static_assert(Keys == 512 || Keys == 576 || Keys == 2048);
    constexpr int slots = (Keys+255)/256;
    int t = threadIdx.x, row = blockIdx.x;
    if (row >= queries*p.heads) return;
    __shared__ float maxima[8], sums[8];
    float* score = p.context+row*Keys;
    float sink = p.sink[row%p.heads], hi = sink, v[slots];
    #pragma unroll
    for (int i = 0; i < slots; ++i) {
        int j = t+256*i;
        v[i] = j < Keys ? score[j] : -INFINITY;
        hi = fmaxf(hi,v[i]);
    }
    hi = max32(hi);
    if (t%32 == 0) maxima[t/32] = hi;
    __syncthreads();
    hi = max32(maxima[t%8]);
    float mass = 0;
    #pragma unroll
    for (int i = 0; i < slots; ++i) {
        v[i] = expf(v[i]-hi);
        mass += v[i];
    }
    mass = sum<32>(mass);
    if (t%32 == 0) sums[t/32] = mass;
    __syncthreads();
    mass = __shfl(sum<8>(sums[t%8]),0,32)+expf(sink-hi);
    #pragma unroll
    for (int i = 0; i < slots; ++i)
        if (t+256*i < Keys) score[t+256*i] = v[i]/mass;
}

// V^T P^T. Narrow batches expose more independent channels instead of
// splitting the reduction over keys. One wave covers Tiles*16 channels.
template<int Tiles = 4, int Waves = 4, int Unroll = 4>
__global__ void weighted(MLA p, int keys, const H* v) {
    static_assert(32%(Tiles*Waves) == 0);
    int l = threadIdx.x%16, part = threadIdx.x/16%2;
    int q = blockIdx.z, h = blockIdx.y*16+l;
    int d = (blockIdx.x*Waves+threadIdx.x/32)*Tiles*16;
    auto prob = p.context+(q*p.heads+h)*keys;
    v += (p.ids ? q*keys*64 : 0)+d+l;
    F acc[Tiles]{};
    #pragma clang loop unroll_count(Unroll)
    for (int i = 0; i < keys; i += 16) {
        H a = half8(prob+i+part*8);
        #pragma unroll
        for (int j = 0; j < Tiles; ++j)
            acc[j] = mm(v[(i/8+part)*512+j*16],a,acc[j]);
    }
    #pragma unroll
    for (int j = 0; j < Tiles; ++j)
        *reinterpret_cast<F*>(p.absorbed+(q*p.heads+h)*512+d+j*16+part*8) = acc[j];
}
// One wave owns 16 routed tokens by 16 output rows. Adjacent 8-row
// jobs share an expert; only the last job of a pair can be empty.
__device__ inline H nibble8(unsigned w) {
    H x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = int((w>>(4*i))&15)-8;
    return x;
}

template<bool Down>
__global__ void experts16(MoE p) {
    auto pair = p.jobs+2*blockIdx.y;
    auto e = p.expert(pair->expert);
    int t = threadIdx.x, l = t%16, part = t/16%2;
    int row = blockIdx.x*64+t/32*16+l;
    auto& job = pair[l/8];
    int route = l%8 < job.count ? job.route[l%8] : pair->route[0];
    auto input = Down ? p.mid+route*dim : p.x+(route/routes)*dim;
    F gate{}, up{};
    #pragma clang loop unroll_count(1)
    for (int g = 0; g < dim/128; ++g) {
        F a{}, b{};
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            int k = g*16+i+part;
            auto x = half8(input+k*8);
            a = mm(x,nibble8(Down ? e.down[row][k] : e.gu[row][k]),a);
            if constexpr (!Down) b = mm(x,nibble8(e.gu[dim+row][k]),b);
        }
        gate += a*bf(Down ? e.down_scale[row][g] : e.gu_scale[row][g]);
        if constexpr (!Down) up += b*bf(e.gu_scale[dim+row][g]);
    }
    auto& out = pair[part];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i >= out.count) break;
        float y = gate[i];
        if constexpr (!Down) {
            y = fminf(y,10.f);
            y *= sigmoid(y)*fminf(10.f,fmaxf(-10.f,up[i]));
        }
        (Down ? p.part : p.mid)[out.route[i]*dim+row] = y;
    }
}

// Wave64 VII: quantize one 128-channel group per logical subwave.
// Keep each Q8 block in its original FP32 footprint so no new buffer is
// needed. The max reduction consumes every source lane before any store.
struct Quant {
    int2 code[16];
    float scale;
    float unused[95];
};
static_assert(sizeof(Quant) == 128*sizeof(float));

template<bool Mid>
__global__ void quantize(MoE p, float* x) {
    int row = blockIdx.x;
    if constexpr (Mid) {
        auto& j = p.jobs[row/8];
        if (row%8 >= j.count) return;
        row = j.route[row%8];
    }
    int g = threadIdx.x/16, l = threadIdx.x%16;
    x += row*dim+128*g;
    auto a = *reinterpret_cast<const F*>(x+l*8);
    float peak = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak,fabsf(a[i]));
    #pragma unroll
    for (int d = 8; d; d /= 2) peak = fmaxf(peak,__shfl_xor(peak,d,16));
    float inv = peak > 0.f ? 127.f/peak : 0.f;
    I bytes;
    #pragma unroll
    for (int i = 0; i < 8; ++i) bytes[(i%2)*4+i/2] = int(nearbyintf(a[i]*inv));
    auto dst = reinterpret_cast<Quant*>(x);
    dst->code[l] = __builtin_bit_cast(int2,bytes);
    if (!l) dst->scale = peak*(1.f/127.f);
}

__device__ inline int2 unpack(unsigned w) {
    // Byte-wise subtract 8, using the high bit to prevent borrows.
    auto cvt = [](unsigned x) { return int(((x&0x0f0f0f0f)+0x78787878)^0x80808080); };
    return make_int2(cvt(w),cvt(w>>4));
}

__device__ inline int dp8(int2 a, int2 b) {
#if defined(__gfx906__)
    int lo = __builtin_amdgcn_sdot4(a.x,b.x,0,false);
    return __builtin_amdgcn_sdot4(a.y,b.y,lo,false);
#else
    (void)a; (void)b;
    return 0; // only dispatched on VII
#endif
}

// Eight independent vectors reuse a packed W4 line and both BF16 scales.
// Each lane contributes eight products; reduce across 16 lanes at the end.
template<bool Down>
__global__ void experts8(MoE p) {
    auto& job = p.jobs[blockIdx.y];
    auto e = p.expert(job.expert);
    int row = blockIdx.x*8+threadIdx.x/16, l = threadIdx.x%16;
    int ids[8];
    float a[8]{}, b[8]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) ids[i] = job.route[i < job.count ? i : 0];
    #pragma clang loop unroll_count(1)
    for (int g = 0; g < dim/128; ++g) {
        int col = 16*g+l;
        int2 gate = unpack(Down ? e.down[row][col] : e.gu[row][col]);
        int2 up = Down ? int2{} : unpack(e.gu[dim+row][col]);
        float sa = bf(Down ? e.down_scale[row][g] : e.gu_scale[row][g]);
        float sb = Down ? 0.f : bf(e.gu_scale[dim+row][g]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto* x = Down ? p.mid+ids[i]*dim : p.x+(ids[i]/routes)*dim;
            auto& v = reinterpret_cast<const Quant*>(x)[g];
            int2 q = v.code[l];
            a[i] = fmaf(float(dp8(gate,q)),sa*v.scale,a[i]);
            if constexpr (!Down) b[i] = fmaf(float(dp8(up,q)),sb*v.scale,b[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float y = sum<16>(a[i]);
        if constexpr (!Down) {
            float u = sum<16>(b[i]);
            y = fminf(y,10.f);
            y *= sigmoid(y)*fminf(10.f,fmaxf(-10.f,u));
        }
        if (!l && i < job.count) (Down ? p.part : p.mid)[ids[i]*dim+row] = y;
    }
}
using Pair = int __attribute__((ext_vector_type(2)));

// Pack the activation once per input row and 128-column scale group.
// Transposed 8-byte fragments are contiguous across a Wave32 half.
__global__ void pack_fp8(const float* x, Pair* a, float* scales, int rows) {
#if defined(__gfx1201__)
    int t = threadIdx.x, r = blockIdx.y*16+t/16, g = blockIdx.x, l = t%16;
    F u = *reinterpret_cast<const F*>(x+(r*gridDim.x+g)*128+l*8);
    float peak = 1.e-12f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak,fabsf(u[i]));
    #pragma unroll
    for (int d = 8; d; d /= 2) peak = fmaxf(peak,__shfl_xor(peak,d,16));
    float scale = peak/448.f;
    if (!l) scales[g*rows+r] = scale;
    u *= 1.f/scale;
    Pair p;
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        int ab = __builtin_amdgcn_cvt_pk_fp8_f32(u[i],u[i+1],0,false);
        p[i/4] = __builtin_amdgcn_cvt_pk_fp8_f32(u[i+2],u[i+3],ab,true);
    }
    a[(g*16+l)*rows+r] = p;
#else
    (void)x; (void)a; (void)scales; (void)rows;
#endif
}

#if defined(__gfx1201__)
// Use the native single-component activation pack and reduction for both
// formats. Only the source of the eight weight fragments differs.
__device__ inline Pair fragment(Linear w, int n, int g, int k, int t) {
    return reinterpret_cast<const Pair*>(w.weight)[n*(w.cols/8)+g*16+2*k+t/16%2];
}

__device__ inline Pair fragment(FP6Linear w, int n, int g, int k, int t) {
    return FP6Tile(w.data,n/16*(w.cols/128)+g,t%32).get(k);
}
#endif

// A wave computes M x N tiles of 16 tokens by 16 output channels.
// Keep the group loop and WMMA chain unchanged. Four M tiles reuse
// each decoded FP6 fragment across 64 tokens, with one weight scale.
template<class Matrix, int M = 2, int N = 2, int Waves = 4, bool Flip = false>
__global__ void linear8(Matrix w, const Pair* a, const float* scales, float* y, int rows) {
#if defined(__gfx1201__)
    int t = threadIdx.x, lane = t%16, part = t/16%2;
    static_assert(8%N == 0); // a wave never crosses a 128-row scale boundary
    int m = (Flip ? blockIdx.x : blockIdx.y)*16*M;
    int n = ((Flip ? blockIdx.y : blockIdx.x)*Waves+t/32)*16*N+lane;
    int groups = w.cols/128;
    F result[M][N]{};
    for (int g = 0; g < groups; ++g) {
        F dot[M][N]{};
        #pragma unroll
        for (int k = 0; k < 16; k += 2) {
            int off = g*16+k+part;
            Pair b[N];
            #pragma unroll
            for (int j = 0; j < N; ++j) b[j] = fragment(w,n+16*j,g,k/2,t);
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                Pair u = a[off*rows+m+i*16+lane];
                #pragma unroll
                for (int j = 0; j < N; ++j)
                    dot[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u,b[j],dot[i][j]);
            }
        }
        float s = bf(w.scale[n/128*groups+g]);
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            F v = *reinterpret_cast<const F*>(scales+g*rows+m+i*16+part*8)*s;
            #pragma unroll
            for (int j = 0; j < N; ++j) result[i][j] += v*dot[i][j];
        }
    }
    #pragma unroll
    for (int i = 0; i < M; ++i)
        #pragma unroll
        for (int j = 0; j < N; ++j)
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                y[(m+i*16+part*8+k)*w.rows+n+j*16] = result[i][j][k];
#else
    (void)w; (void)a; (void)scales; (void)y; (void)rows;
#endif
}

// Sequential K iterations match the original 32x32 shape exactly.
template<int M = 2, int N = 2, int Unroll = 4, bool Flip = false>
__global__ void linear16(const uint16_t* w, const float* x, float* y, int n, int k) {
    int t = threadIdx.x, l = t%16, part = t/16%2;
    int m = (Flip ? blockIdx.x : blockIdx.y)*16*M;
    int col = ((Flip ? blockIdx.y : blockIdx.x)*4+t/32)*16*N+l;
    F acc[M][N]{};
    #pragma clang loop unroll_count(Unroll)
    for (int c = 0; c < k; c += 16) {
        int d = c+part*8;
        H right[N];
        #pragma unroll
        for (int j = 0; j < N; ++j) right[j] = bf8(w+(col+16*j)*k+d);
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            auto u = half8(x+(m+16*i+l)*k+d);
            #pragma unroll
            for (int j = 0; j < N; ++j) acc[i][j] = mm(u,right[j],acc[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < M; ++i)
        #pragma unroll
        for (int j = 0; j < N; ++j)
            #pragma unroll
            for (int z = 0; z < 8; ++z)
                y[(m+i*16+part*8+z)*n+col+j*16] = acc[i][j][z];
}
} // namespace

template<class Matrix>
static void matrix8(Matrix w, const float* x, float* y, int rows, float* scratch, hipStream_t s, bool agent) {
    auto packed = reinterpret_cast<Pair*>(scratch);
    auto scales = scratch+rows*w.cols/4;
    pack_fp8<<<dim3(w.cols/128,rows/16),256,0,s>>>(x,packed,scales,rows);
    if constexpr (std::is_same_v<Matrix,FP6Linear>) {
        if (agent && rows%64 == 0) {
            if (w.cols == 3072 && w.rows == 16384) {
                linear8<Matrix,4,2,4,true><<<dim3(rows/64,w.rows/128),128,0,s>>>(w,packed,scales,y,rows);
                return;
            }
            if (w.cols == 3072 && w.rows == 8192) {
                linear8<Matrix,4,1,4,true><<<dim3(rows/64,w.rows/64),128,0,s>>>(w,packed,scales,y,rows);
                return;
            }
            if (w.rows == 3072 && (w.cols == 8192 || w.cols == 16384)) {
                linear8<Matrix,4,1,2><<<dim3(w.rows/32,rows/64),64,0,s>>>(w,packed,scales,y,rows);
                return;
            }
        }
    }
    linear8<<<dim3(w.rows/128,rows/32),128,0,s>>>(w,packed,scales,y,rows);
}

void matrix_linear(FP6Linear w, const float* x, float* y, int rows, float* scratch, hipStream_t s, bool agent) {
    matrix8(w,x,y,rows,scratch,s,agent);
}

void matrix_linear(Linear w, const float* x, float* y, int rows, float* scratch, hipStream_t s, bool agent) {
    if (w.scale) return matrix8(w,x,y,rows,scratch,s,agent);
    auto src = reinterpret_cast<const uint16_t*>(w.weight);
    if (agent && rows == 1024 && w.rows == 3072 && w.cols == 1536) {
        linear16<4,4><<<dim3(w.rows/256,rows/64),128,0,s>>>(src,x,y,w.rows,w.cols);
    } else if (agent && rows == 1024 && w.rows == 1536 && w.cols == 3072) {
        linear16<4,2,4,true><<<dim3(rows/64,w.rows/128),128,0,s>>>(src,x,y,w.rows,w.cols);
    } else if (agent && rows == 256 && w.rows <= 3072 && w.cols <= 3072) {
        linear16<2,2,2,true><<<dim3(rows/32,w.rows/128),128,0,s>>>(src,x,y,w.rows,w.cols);
    } else linear16<><<<dim3(w.rows/128,rows/32),128,0,s>>>(src,x,y,w.rows,w.cols);
}

void owner_tiles(MoE p, int pairs, hipStream_t s) {
    if (!pairs) return;
    dim3 grid(dim/64,pairs);
    experts16<false><<<grid,128,0,s>>>(p);
    experts16<true><<<grid,128,0,s>>>(p);
}

void peer_tiles(MoE p, float* x, int batch, int count, hipStream_t s) {
    if (!count) return;
    dim3 grid(dim/8,count);
    quantize<false><<<batch,192,0,s>>>(p,x);
    experts8<false><<<grid,128,0,s>>>(p);
    quantize<true><<<count*8,192,0,s>>>(p,p.mid);
    experts8<true><<<grid,128,0,s>>>(p);
}

void matrix_index(const float* q, const float* factors, const float* pooled, int tokens,
                  int queries, float* scores, int* ids, int keep, hipStream_t s) {
    int stride = (tokens+queries-2)/4;
    index_scores<<<dim3((stride+63)/64,queries),128,0,s>>>(q,factors,pooled,stride,scores);
    select_scored(scores,tokens,queries,ids,keep,s);
}

void verify_index(const float* q, const float* heads, const float* pooled, int tokens,
                  int queries, float* scores, int* ids, hipStream_t s) {
    // Keep long histories on select_tile: they accumulate across heads
    // in a different order. Never mix the two paths in one append.
    if (queries < 1 || queries > max_batch || tokens <= 2048 || tokens > max_context-(queries-1) ||
        (tokens+queries-2)/4 > 8192)
        return select_tile(q,heads,pooled,tokens,queries,scores,ids,s);
    int stride = (tokens+queries-2)/4;
    if (queries == 1)
        score_keys<4,2><<<dim3((stride+3)/4,queries),128,0,s>>>(q,heads,pooled,scores,stride);
    else
        score_keys<6,4><<<dim3((stride+5)/6,queries),64,0,s>>>(q,heads,pooled,scores,stride);
    select_scored(scores,tokens,queries,ids,2048,s);
}

void matrix_attention(MLA p, int queries, hipStream_t s, bool fuse) {
    if (p.position && (queries < 1 || queries > max_batch || p.ids || p.heads != 64 ||
                       p.window != 512 || p.length != 512 || p.cache.format != KVFormat::bf16 ||
                       p.cache.capacity < 512+queries-1))
        throw std::invalid_argument("SWA replay shape");
    // SWA shares a single 576-key packed window across all 32 queries.
    // Sparse attention bounds per-query K/V scratch in the overlapping phase
    // arena (<=34 MiB): 16 slices at <=1024 keys, 8 slices at 2048 keys.
    const int tile = p.heads == 64 && !p.ids && p.window == 512 ? 32
                   : (p.ids && p.window > 1024 ? 8 : 16);
    for (int start = 0; start < queries; start += tile) {
        int n = std::min(tile,queries-start);
        int valid = p.ids ? p.window : std::min(p.window,p.length)+n-1;
        int keys = (valid+63)/64*64;
        int slices = p.ids ? n : 1;
        auto value = reinterpret_cast<H*>(p.parts)+slices*keys*72;
        dim3 kg(8,p.heads,(n+15)/16), vg(4,p.heads,(n+15)/16);
        if (p.packed) project<false,true><<<kg,128,0,s>>>(p,n);
        else if (p.tiled) project<false,false,true><<<dim3(9,p.heads,kg.z),128,0,s>>>(p,n);
        else project<false><<<kg,128,0,s>>>(p,n);
        dim3 grid(keys/16,slices);
        if (p.position) {
            if (n <= 5) window_scores<1><<<dim3(keys/16,n),256,0,s>>>(p,keys,value,n);
            else window_scores<2><<<dim3(keys/16,(n+1)/2),256,0,s>>>(p,keys,value,n);
        } else if (fuse && p.tiled && p.ids && p.heads == 32 && p.cache.format == KVFormat::q8_0_v1 &&
            keys == valid && (keys == 512 || keys == 1024 || keys == 2048)) {
            gather_scores<<<grid,256,0,s>>>(p,keys,value);
        } else {
            if (p.cache.format == KVFormat::q8_0_v1) gather<true><<<grid,256,0,s>>>(p,keys,value,valid);
            else gather<false><<<grid,256,0,s>>>(p,keys,value,valid);
            // On gfx1201 an otherwise full final group can stall these short
            // grids. One trailing inactive block, no extra query or KV slot.
            const bool pad = p.tiled && p.ids && n >= 8 && keys == 2048;
            scores<<<dim3(keys/64+pad,p.heads/16,n),128,0,s>>>(p,keys);
        }
        const int jobs = n*p.heads+1;
        if (p.tiled && keys == 2048) tile_softmax<2048><<<jobs,256,0,s>>>(p,n);
        else if (p.tiled && keys == 576) tile_softmax<576><<<jobs,256,0,s>>>(p,n);
        else if (p.tiled && keys == 512) tile_softmax<512><<<jobs,256,0,s>>>(p,n);
        else softmax<<<n*p.heads,256,0,s>>>(p,keys);
        if (p.tiled && p.ids && n <= 4)
            weighted<1,4,8><<<dim3(8,p.heads/16,n),128,0,s>>>(p,keys,value);
        else if (p.tiled && n <= 8)
            weighted<2,2,4><<<dim3(8,p.heads/16,n),64,0,s>>>(p,keys,value);
        else weighted<><<<dim3(2,p.heads/16,n),128,0,s>>>(p,keys,value);
        if (p.packed) value_z0<<<dim3(16,p.heads),128,0,s>>>(p,n);
        else if (p.tiled) project<true,false,true><<<vg,128,0,s>>>(p,n);
        else project<true><<<vg,128,0,s>>>(p,n);
        p.length += n;
        p.query += n*p.heads*256;
        p.gate += n*p.heads*256;
        p.output += n*p.heads*256;
        if (p.ids) p.ids += n*2048;
    }
}
} // namespace hy4::prefill
