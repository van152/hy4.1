#include "../kernels/device.hpp"
#include "../kernels/bf16_z0.hpp"
#include "../core/expert_morph.hpp"
#include "ops.hpp"
#include "decode.hpp"
#include <cfloat>
#include "../kernels/unpack.hpp"
#include <hip/hip_fp16.h>
#include <cstring>

namespace hy4::target {
namespace {
// Each 16x16 WMMA consumes eight real verifier rows and their eight
// rounding residuals. No expanded copy of the checkpoint weights.
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1201__)
// Both the generic packer and the combined grid use identical 16-lane
// groups, per-128 scales, E4M3 high bytes and rounded residuals.
__device__ __forceinline__ void codes(Acc v, Pair& hi, Pair& lo, float& s) {
    float peak = 1.e-12f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak,fabsf(v[i]));
    #pragma unroll
    for (int d = 8; d; d /= 2) peak = fmaxf(peak,__shfl_xor(peak,d,16));
    s = peak/448.f;
    hi = Pair{}; lo = Pair{};
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i]/s, c = v[i+1]/s;
        int h = __builtin_amdgcn_cvt_pk_fp8_f32(a,c,0,false);
        auto f = __builtin_amdgcn_cvt_pk_f32_fp8(h,false);
        int l = __builtin_amdgcn_cvt_pk_fp8_f32((a-f[0])*16.f,(c-f[1])*16.f,0,false);
        hi[i/4] |= unsigned(h & 65535) << ((i%4)*8);
        lo[i/4] |= unsigned(l & 65535) << ((i%4)*8);
    }
}

__device__ __forceinline__ void write_codes(Pair* data, float* scale, int g, int b, int j,
                                             Pair hi, Pair lo, float s) {
    if (!j) scale[g*8+b] = s;
    data[g*256+j*16+b] = hi;
    data[g*256+j*16+b+8] = lo;
}
#endif

template<bool Bulk = false>
__global__ void pack_verify(const float* x, Pair* data, float* scale, int k) {
#if !defined(__gfx1201__)
    (void)x; (void)data; (void)scale; (void)k;
#else
    if constexpr (Bulk) {
        int slab = blockIdx.y*gridDim.x;
        x += slab*8*128;
        data += slab*256;
        scale += slab*8;
    }
    int g = blockIdx.x, b = threadIdx.x/16, j = threadIdx.x%16;
    auto v = *reinterpret_cast<const Acc*>(x+(min(b,k-1)*gridDim.x+g)*128+j*8);
    Pair hi, lo;
    float s;
    codes(v,hi,lo,s);
    write_codes(data,scale,g,b,j,hi,lo,s);
#endif
}

#if defined(__gfx1201__)
__device__ __forceinline__ void verify_tile(Linear a, const Pair* __restrict__ x, const float* scale,
                                            float* parts, int live, int part, int stripe, float tile[][128]) {
    int t = threadIdx.x, wave = t/32, r = t%16, half = t/16%2;
    int row = part*16+r, groups = a.cols/128, g = stripe*8+wave;
    auto w = reinterpret_cast<const Pair*>(a.weight)+row*(a.cols/8)+16*g;
    Acc dot{};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto u = x[g*256+(j*2+half)*16+r];
        dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u,w[j*2+half],dot);
    }
    float s = bf(a.scale[(row/128)*groups+g])*(half ? 1.f/16.f : 1.f);
    #pragma unroll
    for (int m = 0; m < 8; ++m)
        tile[t/16][m*16+r] = dot[m]*(s*scale[g*8+m]);
    __syncthreads();
    // One owner per output. Keep the two ordered sums independent until
    // the final add, without a second pass through shared memory.
    if (t < 16*live) {
        float hi = 0, lo = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            hi += tile[2*j][t];
            lo += tile[2*j+1][t];
        }
        // Match verify_reduce starting from +0 even for a signed zero.
        parts[(stripe*8+t/16)*a.rows+row] = live == 8 ? hi+lo : 0.f+(hi+lo);
    }
}

__device__ __forceinline__ void gate_tile(FP6Linear a, const Pair* __restrict__ x, const float* scale,
                                          float* parts, int k, int part, int stripe, float partial[][128]) {
    int t = threadIdx.x, wave = t/32, r = t%16, half = t/16%2;
    // Adjacent workgroups fetch adjacent 8-stripe spans in FP6 storage.
    int row = part*16+r, groups = a.cols/128, g = stripe*8+wave;
    FP6Tile tile(a.data,part*groups+g,t%32);
    Acc dot{};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto u = x[g*256+(j*2+half)*16+r];
        dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u,tile.get(j),dot);
    }
    // Fold the residual into the lower half-wave before reducing eight
    // independent 128-column tiles. One LDS barrier per partial output.
    float s = bf(a.scale[(row/128)*groups+g]);
    auto sc = *reinterpret_cast<const Acc*>(scale+g*8);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float low = __shfl_xor(dot[m],16,32);
        float v = dot[m]+low*(1.f/16.f);
        if (!half) partial[wave][m*16+r] = v*(s*sc[m]);
    }
    __syncthreads();
    if (t < k*16) {
        float y = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) y += partial[j][t];
        parts[(stripe*k+t/16)*a.rows+row] = y;
    }
}
#endif

__global__ void verify_mm(Linear a, const Pair* __restrict__ x, const float* scale, float* parts, int live) {
#if !defined(__gfx1201__)
    (void)a; (void)x; (void)scale; (void)parts; (void)live;
#else
    __shared__ float tile[16][128];
    verify_tile(a,x,scale,parts,live,blockIdx.x,blockIdx.y,tile);
#endif
}

__global__ void fp6_mm(FP6Linear a, const Pair* __restrict__ x,
                       const float* scale, float* parts, int k) {
#if !defined(__gfx1201__)
    (void)a; (void)x; (void)scale; (void)parts; (void)k;
#else
    __shared__ float partial[8][128];
    gate_tile(a,x,scale,parts,k,blockIdx.y,blockIdx.x,partial);
#endif
}

// A tile needs 256 two-word operands plus 8 scales per input group.
// The query and gate inputs occupy disjoint parts of the dead MLA arena.
constexpr int query_groups = 1024/128, gate_groups = width/128;
constexpr int gate_start = query_groups*520;
constexpr int parts_start = (query_groups+gate_groups)*520;

__global__ void prepare_pair(VerifyPair p, int k) {
#if defined(__gfx1201__)
    int b = blockIdx.x, t = threadIdx.x;
    if (b >= 2*k) {
        // Independent gate input: two 128-wide groups per CTA.
        int g = (b-2*k)*2+t/128, m = t%128/16, j = t%16;
        auto v = *reinterpret_cast<const Acc*>(p.mix+(min(m,k-1)*gate_groups+g)*128+8*j);
        Pair hi, lo;
        float s;
        codes(v,hi,lo,s);
        auto gate = p.scratch+gate_start;
        write_codes(reinterpret_cast<Pair*>(gate),gate+gate_groups*512,g,m,j,hi,lo,s);
        return;
    }
    if (b >= k) {
        int i = (b-k)*576+t;
        float a = p.kv[i], c = p.kv[i+256];
        float ss = fmaf(c,c,fmaf(a,a,0.f));
        float inv = rsqrtf(sum256(ss)/512+1.e-5f);
        p.kv[i] = (a*inv)*bf(p.kv_norm[t]);
        p.kv[i+256] = (c*inv)*bf(p.kv_norm[t+256]);
        return;
    }
    // Normalize one query. Its FP32 copy is still needed by the indexer.
    __shared__ __align__(32) float temp[1024];
    float v[4], ss = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = p.qa[b*1024+j*256+t];
        ss = fmaf(v[j],v[j],ss);
    }
    float inv = rsqrtf(sum256(ss)/1024+1.e-5f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = j*256+t;
        float y = (v[j]*inv)*bf(p.q_norm[d]);
        p.qa[b*1024+d] = temp[d] = y;
    }
    __syncthreads();
    if (t < 128) {
        auto u = *reinterpret_cast<const Acc*>(temp+t*8);
        Pair hi, lo;
        float s;
        codes(u,hi,lo,s);
        // Only the last live row duplicates its bytes into padded slots.
        const int end = b == k-1 ? max_batch : b+1;
        for (int i = b; i < end; ++i)
            write_codes(reinterpret_cast<Pair*>(p.scratch),p.scratch+query_groups*512,
                        t/16,i,t%16,hi,lo,s);
    }
#else
    (void)p; (void)k;
#endif
}

__global__ void multiply_pair(VerifyPair p, int k) {
#if defined(__gfx1201__)
    __shared__ float tile[16][128];
    // One FP8 query stripe and three FP6 gate stripes per 16 output rows.
    int part = blockIdx.x, rows = p.query.rows/16;
    if (part < rows) {
        verify_tile(p.query,reinterpret_cast<const Pair*>(p.scratch),p.scratch+query_groups*512,
                    p.q,k,part,0,tile);
    } else {
        auto gate = p.scratch+gate_start;
        part -= rows;
        gate_tile(p.gate,reinterpret_cast<const Pair*>(gate),gate+gate_groups*512,
                  p.scratch+parts_start,k,part/3,part%3,tile);
    }
#else
    (void)p; (void)k;
#endif
}

// Prefill contracts sixteen actual tokens per wave, with a second WMMA
// for their residuals. Input uses the decode packer in adjacent 8-row
// slabs. No expanded weight or per-token split-K buffer is required.
__global__ void fp6_bulk(FP6Linear a, const Pair* __restrict__ x,
                         const float* scales, float* y) {
#if !defined(__gfx1201__)
    (void)a; (void)x; (void)scales; (void)y;
#else
    int lane = threadIdx.x%32, r = lane%16, half = lane/16;
    int tile = blockIdx.x*4+threadIdx.x/32;
    int row = tile*16+r, groups = a.cols/128;
    int token = blockIdx.y*16;
    Acc acc{};
    for (int g = 0; g < groups; ++g) {
        FP6Tile w(a.data,tile*groups+g,lane);
        const auto* input = x+((token/8+r/8)*groups+g)*256+half*16+r%8;
        Acc hi{}, lo{};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto v = w.get(j);
            hi = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(input[j*32],v,hi);
            lo = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(input[j*32+8],v,lo);
        }
        float s = bf(a.scale[(row/128)*groups+g]);
        auto scale = reinterpret_cast<const Acc*>(scales)[(token/8+half)*groups+g];
        acc += (hi+lo*(1.f/16.f))*(s*scale);
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) y[(token+half*8+m)*a.rows+row] = acc[m];
#endif
}

template<class T>
__global__ void verify_reduce(const T* parts, T* y, int n, int stride) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    T v{};
    // Only 1, 3, 8 or 16 stripes in the attention projections.
    #pragma unroll 4
    for (int j = 0; j < n; ++j) v += parts[j*stride+i];
    y[i] = v;
}

void finish_verify(const float* parts, float* y, int n, int stride, int count, Stream s) {
    // Wide gates can cover 64K or 128K elements. Four contiguous results
    // per lane reduce the grid size without changing the order of stripes.
    if (count >= 65536 && count%1024 == 0) {
        using Vec = float __attribute__((ext_vector_type(4)));
        verify_reduce<Vec><<<count/1024,256,0,s>>>(reinterpret_cast<const Vec*>(parts),
                                                   reinterpret_cast<Vec*>(y),n,stride/4);
    } else verify_reduce<float><<<count/256,256,0,s>>>(parts,y,n,stride);
}
#endif

__global__ void packet_words(uint32_t* dst, const uint32_t* src, unsigned count) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) dst[i] = src[i];
}

// Publish the CPU packet and stage one copy of x for every VII expert.
__global__ void route_packet(const float* packet, float* host, float* peer_x, int scores) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    float v = packet[i];
    host[i] = i < scores && isfinite(v) ? sigmoid(v) : v;
    if (peer_x && i >= scores) peer_x[i-scores] = v;
}

// Publish the unchanged FP32 host packet, but give both native expert
// consumers the same rounded latent. One 128-thread block per 512 floats.
__global__ void route_half(const float* packet, float* host, uint16_t* local, uint16_t* peer, int scores) {
    int i = blockIdx.x*128+threadIdx.x;
    if (i < scores) {
        float v = packet[i];
        host[i] = isfinite(v) ? sigmoid(v) : v;
        return;
    }
    i -= scores;
    auto v = reinterpret_cast<const float4*>(packet+scores)[i];
    reinterpret_cast<float4*>(host+scores)[i] = v;
    uint2 h{__builtin_bit_cast(uint32_t,__floats2half2_rn(v.x,v.y).data),
            __builtin_bit_cast(uint32_t,__floats2half2_rn(v.z,v.w).data)};
    reinterpret_cast<uint2*>(local)[i] = h;
    reinterpret_cast<uint2*>(peer)[i] = h;
}

__global__ void merge_residual(float* merged, const float* peer, const float* cpu, bool local) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    float residual = (peer ? peer[i] : 0.f)+(cpu ? cpu[i] : 0.f);
    merged[i] = local ? merged[i]+residual : residual;
}

// Eight independent logical subwaves on both Wave32 and Wave64.
__device__ GreedyKey wave_max(GreedyKey key) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        auto other = __shfl_down(static_cast<unsigned long long>(key),d,32);
        if (other > key) key = other;
    }
    return key;
}

template<bool Final>
__global__ void greedy_reduce(const float* logits, const GreedyKey* tiles, GreedyKey* out) {
    __shared__ GreedyKey partial[8];
    int row = blockIdx.y, t = threadIdx.x;
    GreedyKey key = 0;
    if constexpr (Final) {
        if (t < greedy_tiles) key = tiles[row*greedy_tiles+t];
    } else {
        for (int id = blockIdx.x*256+t; id < vocab; id += 256*greedy_tiles) {
            auto k = greedy_key(__float_as_uint(logits[row*vocab+id]),id);
            if (k > key) key = k;
        }
    }
    key = wave_max(key);
    if (!(t%32)) partial[t/32] = key;
    __syncthreads();
    if (t < 32) {
        key = wave_max(t < 8 ? partial[t] : 0);
        if (!t) out[row*gridDim.x+blockIdx.x] = key;
    }
}

__global__ void lookup(BF table, Tokens ids, float* streams, int pos, int* position,
                       const float* image, int first) {
    if (position && !blockIdx.x && !blockIdx.y && !threadIdx.x) *position = pos;
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    float x = image && ids.id[b] == 120120 ? image[(b-first)*width+i] : bf(table[ids.id[b]*width+i]);
    for (int j = 0; j < 4; ++j) streams[(b*4+j)*width+i] = x;
}

// B25 transports the original BF16 row, not four copies of its FP32 expansion.
__global__ void gather(BF table, Tokens ids, uint16_t* rows, int pos, int* position) {
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    if (!b && !i) *position = pos;
    rows[b*width+i] = table[ids.id[b]*width+i];
}

__global__ void expand(BF rows, Tokens ids, float* streams, int pos, int* position,
                       const float* image, int first) {
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    if (!b && !i) *position = pos;
    float x = image && ids.id[b] == 120120 ? image[(b-first)*width+i] : bf(rows[b*width+i]);
    for (int j = 0; j < 4; ++j) streams[(b*4+j)*width+i] = x;
}

// A proposal more than five nats below the local maximum is unlikely
// under the proxy. This is a pruning heuristic, never an acceptance test.
__global__ void screen_rows(const float* logits, Tokens ids, unsigned* rejected) {
    int b = blockIdx.x, t = threadIdx.x;
    auto row = logits+b*vocab;
    float candidate = row[ids.id[b+1]];
    unsigned mask = 0;
    for (int j = t; j < vocab; j += blockDim.x) {
        if (!isfinite(row[j])) mask |= screen_invalid;
        if (row[j] > candidate+5.f) mask |= 1u<<b;
    }
    if (mask) atomicOr(rejected,mask);
}

// Keep the strongest routes irrespective of location. Fill the long tail
// from the seed profile, without changing the gains of surviving logits.
__global__ void route_budget(float* logits, RouterTap tap) {
    __shared__ float scores[experts], prob[routes];
    __shared__ unsigned pick;
    int e = threadIdx.x;
    if (tap.bank && !e) pick = routes*experts;
    auto& x = logits[blockIdx.x*experts+e];
    float s = sigmoid(x)+tap.bias[e];
    scores[e] = s;
    __syncthreads();
    bool cold = tap.owner && tap.owner[e] == host;
    int limit = cold && !tap.bank ? tap.keep : routes;
    if (!cold && !tap.hits && !tap.bank) return;
    int rank = 0;
    for (int i = 0; i < experts && rank < limit; ++i)
        rank += scores[i] > s || (scores[i] == s && i < e);
    bool drop = cold && rank >= tap.keep;
    if (tap.bank) {
        if (rank < routes) {
            prob[rank] = sigmoid(x);
            if (cold && rank >= 2 && tap.index[e] >= 0)
                atomicMin(&pick,unsigned(rank*experts+e));
        }
        __syncthreads();
        if (!e) {
            auto& route = tap.work->routes[blockIdx.x];
            route = {-1,0.f};
            if (pick < routes*experts) {
                float total = 0;
                for (float p : prob) total += p;
                route = {tap.index[pick%experts],prob[pick/experts]*3.998f/(total+1.e-20f)};
                atomicAdd(&tap.work->uses,1u);
            }
        }
        drop |= pick < routes*experts && pick%experts == unsigned(e);
    }
    if (drop && isfinite(x)) x = -FLT_MAX;
    if (!tap.hits) return;
    if (tap.owner) {
        // Include promoted replacements in the eviction cost as well.
        __syncthreads();
        scores[e] = sigmoid(x)+tap.bias[e];
        __syncthreads();
        s = scores[e];
        rank = 0;
        for (int i = 0; i < experts && rank < routes; ++i)
            rank += scores[i] > s || (scores[i] == s && i < e);
        limit = routes;
    }
    if (rank < limit) {
        // A multi-row cold job reads its panel only once. Distinct
        // append bits give a lower bound even after the mask wraps.
        if (tap.frame) atomicOr(tap.hits+e,tap.frame);
        else atomicAdd(tap.hits+e,1u);
    }
}

// A small residual from the cached W4 channels, computed on GPU0 while
// dispatch is in flight. No read or conversion of a host panel on a hit.
__device__ inline float dot8(uint32_t word, const float* x) {
    float acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        acc = fmaf(float(int((word>>(4*i))&15)-8),x[i],acc);
    return acc;
}

__global__ void sketch_gate(RouterTap tap, const float* x) {
    int b = blockIdx.y, slot = tap.work->routes[b].index;
    if (slot < 0) return;
    const auto& panel = tap.bank[slot];
    int row = blockIdx.x*8+threadIdx.x/16, lane = threadIdx.x%16;
    float gate = 0, up = 0;
    for (int g = 0; g < 12; ++g) {
        int i = g*16+lane;
        auto v = x+b*dim+i*8;
        gate = fmaf(dot8(panel.gu[row][i],v),bf(panel.gu_scale[row][g]),gate);
        up = fmaf(dot8(panel.gu[row+128][i],v),bf(panel.gu_scale[row+128][g]),up);
    }
    gate = fminf(10.f,sum<16>(gate));
    up = fminf(10.f,fmaxf(-10.f,sum<16>(up)));
    if (!lane) tap.work->mid[b][row] = gate*sigmoid(gate)*up;
}

__global__ void sketch_merge(RouterTap tap, const float* x) {
    int b = blockIdx.y, row = blockIdx.x*8+threadIdx.x/16, lane = threadIdx.x%16;
    auto route = tap.work->routes[b];
    float delta = 0;
    if (route.index >= 0) {
        const auto& panel = tap.bank[route.index];
        float y = dot8(panel.down[row][lane],tap.work->mid[b]+lane*8);
        delta = sum<16>(y)*bf(panel.down_scale[row])*route.gain;
    }
    if (!lane) tap.work->merged[b][row] = x[b*dim+row]+delta;
}

template<int B, int N, bool Exact = true>
__global__ void project_z0(BF __restrict__ w, const float* __restrict__ x, float* y,
                           int rows, int cols, int k) {
    int lane = threadIdx.x%32, row = (blockIdx.x*4+threadIdx.x/32)*N;
    x += blockIdx.y*B*cols;
    y += blockIdx.y*B*rows;
    k -= blockIdx.y*B;
    float acc[N][B]{};
    for (int i = 0; i < cols/512; ++i) {
        z0::Fragment weights[N];
        #pragma unroll
        for (int m = 0; m < N; ++m)
            weights[m] = z0::load<false>(w,(row+m)*(cols/512)+i,lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a[N][4];
            #pragma unroll
            for (int m = 0; m < N; ++m) {
                #pragma unroll
                for (int d = 0; d < 4; ++d) a[m][d] = weights[m].value(4*j+d);
            }
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                if (!Exact && b >= k) break;
                auto v = reinterpret_cast<const float4*>(x+b*cols+i*512)[lane+32*j];
                #pragma unroll
                for (int m = 0; m < N; ++m) {
                    auto p = a[m];
                    acc[m][b] = fmaf(p[0],v.x,fmaf(p[1],v.y,fmaf(p[2],v.z,fmaf(p[3],v.w,acc[m][b]))));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (!Exact && b >= k) break;
            float z = sum<32>(acc[m][b]);
            if (!lane) y[b*rows+row+m] = z;
        }
    }
}

// Only the bulk path needs row-major BF16 for the existing WMMA tiles.
template<bool KV>
__global__ void restore(BF w, uint16_t* dst) {
    int tile = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    float a[16];
    z0::unpack<KV>(w,tile,lane,a);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int i = tile*512+lane*4+j%4+j/4*128;
        if constexpr (KV) {
            if (tile%448 < 192) i = tile/16*8192+tile%16*32+lane+j*512;
            else i = tile*512+lane*2+j%2+j/2*64;
        }
        dst[i] = __float_as_uint(a[j])>>16;
    }
}

// Two independent rows use one physical grid. No partial sums are shared.
// Each wave retains the original four FMAs per stripe and sum<32> tree.
template<int K, int U, int Threads, bool Pad>
__global__ void project_pair(BF w0, BF w1, const float* __restrict__ x, float* y0, float* y1,
                             int rows0, int rows1) {
    int row = blockIdx.x*(Threads/32)+threadIdx.x/32;
    constexpr int D = width;
    if (Pad && blockIdx.x+1 == gridDim.x) return;
    const int lane = threadIdx.x%32;
    const bool second = row >= rows0;
    if (second) row -= rows0;
    auto w = reinterpret_cast<const uint2*>((second ? w1 : w0)+row*D);
    float acc[K]{};
    #pragma clang loop unroll_count(U)
    for (int i = lane; i < D/4; i += 32) {
        const uint2 v = w[i];
        #pragma unroll
        for (int t = 0; t < K; ++t) {
            auto z = reinterpret_cast<const float4*>(x+t*D)[i];
            acc[t] = bf_dot4(v,z,acc[t]);
        }
    }
    auto y = second ? y1 : y0;
    int rows = second ? rows1 : rows0;
    #pragma unroll
    for (int t = 0; t < K; ++t) {
        float z = sum<32>(acc[t]);
        if (!lane) y[t*rows+row] = z;
    }
}

template<int K>
void launch_pair(BF w0, BF w1, const float* x, float* y0, float* y1, int n, int m, Stream s) {
    // All three grids use whole workgroups. On gfx1201 ending the 2048-row
    // router launch on a short empty block avoids a repeatable dispatch stall.
    constexpr int unroll = K <= 3 ? 4 : K <= 5 ? 3 : K == 6 ? 2 : 1;
    if (n == experts)
        project_pair<K,(K == 5 ? 2 : 4),128,true><<<(n+m)/4+1,128,0,s>>>(w0,w1,x,y0,y1,n,m);
    else
        project_pair<K,unroll,64,false><<<(n+m)/2,64,0,s>>>(w0,w1,x,y0,y1,n,m);
}

// One wave computes the same output row in both shared matrices.
// Keep both FP32 FMA chains independent until their lane-zero sums.
template<int K>
__global__ void shared_activation(BF gate, BF up, const float* __restrict__ x, float* y) {
    const int row = blockIdx.x*2+threadIdx.x/32, lane = threadIdx.x%32;
    auto w = reinterpret_cast<const uint2*>(gate+row*width);
    auto u = reinterpret_cast<const uint2*>(up+row*width);
    float a[K]{}, b[K]{};
    #pragma clang loop unroll_count(4)
    for (int i = lane; i < width/4; i += 32) {
        auto g = w[i], v = u[i];
        #pragma unroll
        for (int t = 0; t < K; ++t) {
            auto z = reinterpret_cast<const float4*>(x+t*width)[i];
            a[t] = bf_dot4(g,z,a[t]);
            b[t] = bf_dot4(v,z,b[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < K; ++t) {
        float g = first_sum(a[t]), v = first_sum(b[t]);
        if (!lane) y[t*dim+row] = g*sigmoid(g)*v;
    }
}

template<int K>
void launch_shared(BF gate, BF up, const float* x, float* y, Stream s) {
    shared_activation<K><<<dim/2,64,0,s>>>(gate,up,x,y);
}

// Keep the original FP32 FMA chain even for bulk shapes that cannot use
// the half-input WMMA path. A wave shares input across Rows independent
// outputs and weights across B tokens. Pad reads only, never tail stores.
template<int B, int Rows, int Unroll = 1, bool Bulk = true>
__global__ void register_tile(BF __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                              int rows, int cols, int k, BF bias) {
    int lane = threadIdx.x%32, base = Bulk ? blockIdx.x*B : 0;
    int row = ((Bulk ? blockIdx.y : blockIdx.x)*(blockDim.x/32)+threadIdx.x/32)*Rows;
    float sums[Rows][B]{};
    #pragma clang loop unroll_count(Unroll)
    for (int i = lane; i < cols/4; i += 32) {
        uint2 weight[Rows];
        #pragma unroll
        for (int j = 0; j < Rows; ++j)
            weight[j] = reinterpret_cast<const uint2*>(w+(row+j)*cols)[i];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            int src = Bulk ? min(k-1,base+t) : t;
            auto a = reinterpret_cast<const float4*>(x+src*cols)[i];
            #pragma unroll
            for (int j = 0; j < Rows; ++j) sums[j][t] = bf_dot4(weight[j],a,sums[j][t]);
        }
    }
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float v = first_sum(sums[j][t]);
            if (!lane && (!Bulk || base+t < k))
                y[(base+t)*rows+row+j] = Bulk && bias ? v+bf(bias[row+j]) : v;
        }
    }
}

template<int K>
void launch_latent(BF w, const float* x, float* y, hipStream_t s) {
    constexpr int threads = K <= 6 ? 64 : 128;
    constexpr int unroll = K <= 6 ? 4 : K == 7 ? 2 : 1;
    register_tile<K,1,unroll,false><<<width/(threads/32),threads,0,s>>>(w,x,y,width,dim,K,nullptr);
}

// Each subwave loads a full 128-channel stripe. Reuse it across verify slots.
// Adjacent BF16 output rows share one activation load for short proposals.
template<int B, bool Exact = true, int Rows = 1>
__global__ void project(BF w, const float* x, float* y, int rows, int cols, int k, BF bias) {
    int lane = threadIdx.x%32, r = (blockIdx.x*8+threadIdx.x/32)*Rows;
    x += blockIdx.y*B*cols;
    y += blockIdx.y*B*rows;
    k -= blockIdx.y*B;
    float acc[Rows][B]{};
    auto words = reinterpret_cast<const uint2*>(w + r*cols);
    #pragma clang loop unroll_count(Rows)
    for (int i = lane; i < cols/4; i += 32) {
        uint2 weights[Rows];
        #pragma unroll
        for (int j = 0; j < Rows; ++j) weights[j] = words[j*(cols/4)+i];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (!Exact && t >= k) break;
            auto v = reinterpret_cast<const float4*>(x+t*cols)[i];
            #pragma unroll
            for (int j = 0; j < Rows; ++j) {
                auto p = weights[j];
                float a = bf(p.x), b = bf(p.x>>16), c = bf(p.y), d = bf(p.y>>16);
                acc[j][t] = fmaf(a,v.x,fmaf(b,v.y,fmaf(c,v.z,fmaf(d,v.w,acc[j][t]))));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (!Exact && t >= k) break;
            float z = sum<32>(acc[j][t]);
            if (!lane) y[t*rows+r+j] = bias ? z+bf(bias[r+j]) : z;
        }
    }
}

// Score the proposed continuation under its own causal prefix. Normalize
// relative to that candidate. Clipping only affects already-ineligible gaps.
__global__ void phrase_rows(const float* logits, Tokens ids, PhraseScore* out) {
    int b = blockIdx.x, t = threadIdx.x;
    auto row = logits+b*vocab;
    float candidate = row[ids.id[b+1]];
    float mass = 0, above = 0, peak = 0;
    for (int j = t; j < vocab; j += blockDim.x) {
        float gap = row[j]-candidate;
        above += gap > 0;
        peak = fmaxf(peak,gap);
        mass += expf(fminf(gap,20.f));
    }
    __shared__ float peaks[8];
    peak = max32(peak);
    if (!(t%32)) peaks[t/32] = peak;
    __syncthreads();
    peak = max32(t%32 < 8 ? peaks[t%32] : 0.f);
    mass = sum256(mass);
    above = sum256(above);
    if (!t) out[b] = {peak,logf(mass),1+int(above)};
}

// The 3072-wide branch fits in twelve registers per lane. Keep the
// same 256-thread reduction tree, including when adding a residual.
template<int Cols>
__device__ __forceinline__ void normalize_body(float* x, BF w, int stride, float eps, const float* residual) {
    int base = blockIdx.x*stride+threadIdx.x;
    float v[Cols/256], ss = 0;
    #pragma unroll
    for (int j = 0; j < Cols/256; ++j) {
        int i = base+256*j;
        v[j] = x[i];
        if (residual) v[j] += residual[i];
        ss = fmaf(v[j],v[j],ss);
    }
    float inv = rsqrtf(sum256(ss)/Cols+eps);
    #pragma unroll
    for (int j = 0; j < Cols/256; ++j)
        x[base+256*j] = (v[j]*inv)*bf(w[threadIdx.x+256*j]);
}

template<int Cols>
__global__ void normalize_width(float* x, BF w, int stride, float eps, const float* residual) {
    normalize_body<Cols>(x,w,stride,eps,residual);
}

template<bool Copy = false>
__global__ void normalize(float* data, BF w, int cols, int stride, float eps, const float* residual,
                          const float* src) {
    int base = blockIdx.x*stride;
    auto x = data + base;
    const float* input = Copy ? src+base : x;
    float ss = 0;
    for (int i = threadIdx.x; i < cols; i += 256) {
        float v = input[i];
        if (!Copy && residual) x[i] = v += residual[base+i];
        ss = fmaf(v,v,ss);
    }
    float inv = rsqrtf(sum256(ss)/cols+eps);
    for (int i = threadIdx.x; i < cols; i += 256) x[i] = (input[i]*inv)*bf(w[i]);
}

__global__ void rotary(float* x, int channels, const float* table) {
    int t = threadIdx.x;
    auto pair = x+((blockIdx.y*gridDim.x+blockIdx.x)+1)*channels-64+2*t;
    auto rot = table+blockIdx.y*64+t;
    float a = pair[0], b = pair[1];
    pair[0] = a*rot[0]-b*rot[32];
    pair[1] = b*rot[0]+a*rot[32];
}

// Q8_0 sessions keep SWA in BF16. Read the current tile base from embed,
// not the capture-time offset. Only the KV destination wraps.
template<class T>
__device__ __forceinline__ void stage_lane(float* q, const float* kv, T* cache, int rows,
                                             const float* angles, const int* position, int b, int h, int t) {
    int pos = *position+b;
    if (h < 64) {
        auto x = q+(b*64+h)*256+192+2*t;
        auto rot = angles+pos*64+t;
        float a = x[0], c = x[1];
        x[0] = a*rot[0]-c*rot[32];
        x[1] = c*rot[0]+a*rot[32];
        return;
    }
    int d = ((h-64)*32+t)*2;
    auto dst = cache+(pos%rows)*576+d;
    auto src = kv+b*576+d;
    float a = src[0], c = src[1];
    if (d >= 512) {
        auto rot = angles+pos*64+t;
        float v = a*rot[0]-c*rot[32];
        c = c*rot[0]+a*rot[32];
        a = v;
    }
    if constexpr (sizeof(T) == 2) {
        dst[0] = kv_bf(a);
        dst[1] = kv_bf(c);
    } else {
        dst[0] = a;
        dst[1] = c;
    }
}

template<class T>
__global__ void stage_swa(float* q, const float* kv, T* cache, int rows,
                          const float* angles, const int* position) {
    stage_lane(q,kv,cache,rows,angles,position,blockIdx.y,blockIdx.x,threadIdx.x);
}

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
// Finish the FP6 gates while independent waves publish SWA keys.
__global__ void finish_pair(VerifyPair p, int k, int groups) {
    if (int(blockIdx.x) < groups) {
        using Vec = float __attribute__((ext_vector_type(4)));
        auto parts = reinterpret_cast<const Vec*>(p.scratch+parts_start);
        int i = blockIdx.x*256+threadIdx.x;
        Vec v{};
        #pragma unroll
        for (int j = 0; j < 3; ++j) v += parts[j*groups*256+i];
        reinterpret_cast<Vec*>(p.gates)[i] = v;
        return;
    }
    constexpr int tasks = 64+576/64;
    int wave = (blockIdx.x-groups)*8+threadIdx.x/32, b = wave/tasks;
    if (b < k) stage_lane(p.q,p.kv,p.ring,p.rows,p.angles,p.position,b,wave%tasks,threadIdx.x%32);
}
#endif

__global__ void activate(float* gate, const float* up) {
    int i = blockIdx.x*256+threadIdx.x;
    float g = gate[i];
    gate[i] = g*sigmoid(g)*up[i];
}

__device__ __forceinline__ void memory_body(float* streams, float* delta, const float* key, const float* value,
                                            BF query_norm, BF scale, int branch, int start, int end) {
    if (int(blockIdx.x) >= start && int(blockIdx.x) < end) {
        if (delta) for (int i = threadIdx.x; i < width; i += 256)
            delta[(blockIdx.x*4+branch)*width+i] = 0;
        return;
    }
    auto x = streams+(blockIdx.x*4+branch)*width;
    auto out = delta ? delta+(blockIdx.x*4+branch)*width : nullptr;
    int base = blockIdx.x*width;
    float ss = 0;
    for (int i = threadIdx.x; i < width; i += 256) ss = fmaf(x[i],x[i],ss);
    float inv = rsqrtf(sum256(ss)/width+FLT_EPSILON);
    float dot = 0;
    for (int i = threadIdx.x; i < width; i += 256)
        dot = fmaf((x[i]*inv)*bf(query_norm[i]), key[base+i], dot);
    float z = sum256(dot)*rsqrtf(float(width));
    float g = sigmoid(z == 0.f ? 0.f : copysignf(sqrtf(fmaxf(fabsf(z),1.e-6f)),z));
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = value[base+i];
        float increment = g*v+bf(scale[i])*v;
        if (out) out[i] = increment;
        x[i] += increment;
    }
}

__global__ void add_memory(float* streams, float* delta, const float* key, const float* value,
                           BF query_norm, BF scale, int branch, int start, int end) {
    memory_body(streams,delta,key,value,query_norm,scale,branch,start,end);
}

// The five projections read one latent; keep ordinary BF16 dot and bias
// rounding. Keys reside in four disjoint slices of the idle delta arena.
template<int K>
__global__ void memory_projection(MemoryPacket p) {
    int j = blockIdx.y, lane = threadIdx.x%32, row = blockIdx.x*4+threadIdx.x/32;
    auto m = p.mat[j];
    auto w = reinterpret_cast<const uint2*>(m.w+row*dim);
    auto y = j ? p.keys+(j-1)*K*width : p.value;
    float acc[K]{};
    #pragma clang loop unroll_count(4)
    for (int i = lane; i < dim/4; i += 32) {
        auto v = w[i];
        #pragma unroll
        for (int b = 0; b < K; ++b) {
            auto a = reinterpret_cast<const float4*>(p.x+b*dim)[i];
            acc[b] = bf_dot4(v,a,acc[b]);
        }
    }
    float bias = bf(m.bias[row]);
    #pragma unroll
    for (int b = 0; b < K; ++b) {
        float z = sum<32>(acc[b]);
        if (!lane) y[b*width+row] = z+bias;
    }
}

__global__ void memory_normalize(MemoryPacket p, int k) {
    int j = blockIdx.y;
    auto y = j ? p.keys+(j-1)*k*width : p.value;
    normalize_body<width>(y,p.mat[j].norm,width,FLT_EPSILON,nullptr);
}

__global__ void memory_inject(MemoryPacket p, int k) {
    int j = blockIdx.y;
    memory_body(p.streams,nullptr,p.keys+j*k*width,p.value,p.q_norm[j],p.scale[j],j,0,0);
}

template<int K> void memory_launch(MemoryPacket p, Stream s) {
    memory_projection<K><<<dim3(width/4,5),128,0,s>>>(p);
}

} // namespace

void project_memory(MemoryPacket p, int k, Stream s) {
    if (k < 1 || k > max_batch) throw std::invalid_argument("Engram projection batch");
    using Launch = decltype(&memory_launch<1>);
    static constexpr Launch launch[] = {memory_launch<1>,memory_launch<2>,memory_launch<3>,memory_launch<4>,
                                        memory_launch<5>,memory_launch<6>,memory_launch<7>,memory_launch<8>};
    static_assert(sizeof(launch)/sizeof(launch[0]) == max_batch);
    launch[k-1](p,s);
    memory_normalize<<<dim3(k,5),256,0,s>>>(p,k);
    memory_inject<<<dim3(k,4),256,0,s>>>(p,k);
}

void verify_pair(VerifyPair p, int k, Stream s) {
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
    if (k < 1 || k > max_batch || p.query.cols != 1024 || p.gate.cols != width ||
        p.query.rows != p.gate.rows || (p.query.rows != 8192 && p.query.rows != 16384) ||
        (p.ring && (p.query.rows != 16384 || p.rows < k || !p.position || !p.angles)))
        throw std::invalid_argument("paired attention shape");
    prepare_pair<<<2*k+gate_groups/2,256,0,s>>>(p,k);
    multiply_pair<<<p.query.rows/4,256,0,s>>>(p,k);
    const int count = p.query.rows*k;
    if (p.ring) {
        int groups = count/1024;
        finish_pair<<<groups+((64+576/64)*k+7)/8,256,0,s>>>(p,k,groups);
    } else finish_verify(p.scratch+parts_start,p.gates,3,count,count,s);
#else
    (void)p; (void)k; (void)s;
#endif
}

void verify_fp8(Linear a, const float* x, float* y, float* scratch, int k, Stream s) {
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
    if (a.cols%1024 || a.rows%256 || a.cols > 16384 || a.rows > 16384 || k<1 || k>8)
        throw std::invalid_argument("invalid FP8 attention tile");
    int groups = a.cols/128;
    auto data = reinterpret_cast<Pair*>(scratch);
    auto scale = scratch+groups*512;
    auto parts = scale+groups*8;
    pack_verify<><<<groups,128,0,s>>>(x,data,scale,k);
    // A single stripe is already final. Suppress padded stores here rather
    // than launching a separate reduction just to discard those rows.
    bool direct = groups == 8;
    verify_mm<<<dim3(a.rows/16,groups/8),256,0,s>>>(a,data,scale,direct ? y : parts,
                                                  direct ? k : max_batch);
    if (!direct) finish_verify(parts,y,groups/8,8*a.rows,k*a.rows,s);
#else
    (void)scratch;
    fp8_linear(a,x,y,k,s);
#endif
}

void fp6_linear(FP6Linear a, const float* x, float* y, float* scratch, int k, Stream s) {
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
    if (!scratch || a.cols%1024 || a.rows%256 || a.cols > 16384 || a.rows > 16384 ||
        k < 1 || k > 2048)
        throw std::invalid_argument("invalid FP6 projection");
    int groups = a.cols/128;
    auto data = reinterpret_cast<Pair*>(scratch);
    // Bound activation scratch to 8.25 MiB, also during prefill lookahead.
    while (k >= 16) {
        int rows = std::min(k/16,16)*16;
        auto scale = scratch+groups*64*rows;
        pack_verify<true><<<dim3(groups,rows/8),128,0,s>>>(x,data,scale,8);
        fp6_bulk<<<dim3(a.rows/64,rows/16),128,0,s>>>(a,data,scale,y);
        x += rows*a.cols;
        y += rows*a.rows;
        k -= rows;
    }
    auto scale = scratch+groups*512;
    auto parts = scale+groups*8;
    for (; k > 0; k -= 8) {
        int rows = std::min(k,8), count = rows*a.rows;
        pack_verify<><<<groups,128,0,s>>>(x,data,scale,rows);
        fp6_mm<<<dim3(groups/8,a.rows/16),256,0,s>>>(a,data,scale,parts,rows);
        finish_verify(parts,y,groups/8,count,count,s);
        x += rows*a.cols;
        y += count;
    }
#else
    (void)a; (void)x; (void)y; (void)scratch; (void)k; (void)s;
#endif
}

void score_phrase(const float* logits, Tokens ids, PhraseScore* out, int k, Stream s) {
    phrase_rows<<<k-1,256,0,s>>>(logits,ids,out);
}

void pull_packet(void* dst, const void* src, size_t bytes, Stream s) {
    static_assert(sizeof(float) == sizeof(uint32_t) && sizeof(Job)%sizeof(uint32_t) == 0);
    unsigned words = bytes/sizeof(uint32_t);
    packet_words<<<(words+127)/128,128,0,s>>>(static_cast<uint32_t*>(dst),
                                             static_cast<const uint32_t*>(src),words);
}

void publish_router(const float* packet, float* host, float* peer_x, int k, Stream s) {
    static_assert((experts+dim)%256 == 0);
    route_packet<<<k*(experts+dim)/256,256,0,s>>>(packet,host,peer_x,k*experts);
}

void publish_half(const float* packet, float* host, uint16_t* local, uint16_t* peer, int k, Stream s) {
    static_assert(experts%128 == 0 && dim%512 == 0);
    route_half<<<k*(experts+dim/4)/128,128,0,s>>>(packet,host,local,peer,k*experts);
}

void merge_shards(float* merged, const float* peer, const float* cpu, bool local, int k, Stream s) {
    merge_residual<<<k*dim/256,256,0,s>>>(merged,peer,cpu,local);
}

void greedy_reduce_rows(const float* logits, GreedyKey* tiles, GreedyKey* out, int k, Stream s) {
    static_assert(greedy_tiles <= 256 && sizeof(GreedyKey)*max_batch < 256);
    greedy_reduce<false><<<dim3(greedy_tiles,k),256,0,s>>>(logits,nullptr,tiles);
    greedy_reduce<true><<<dim3(1,k),256,0,s>>>(nullptr,tiles,out);
}

void lookup_rows(BF table, Tokens ids, uint16_t* rows, int k, Stream s, int pos, int* position) {
    gather<<<dim3(width/256,k),256,0,s>>>(table,ids,rows,pos,position);
}
void expand_rows(BF rows, Tokens ids, float* streams, int k, Stream s, int pos, int* position,
                 const float* image, int first) {
    expand<<<dim3(width/256,k),256,0,s>>>(rows,ids,streams,pos,position,image,first);
}
void screen_mask(const float* logits, Tokens ids, unsigned* rejected, int k, Stream s) {
    auto rc = hipMemsetAsync(rejected,0,sizeof(unsigned),s);
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    screen_rows<<<k,256,0,s>>>(logits,ids,rejected);
}
void embed(BF table, Tokens ids, float* streams, int k, Stream s, int pos, int* position,
           const float* image, int first) {
    lookup<<<dim3(width/256,k),256,0,s>>>(table,ids,streams,pos,position,image,first);
}
void swa_rope(float* q, const float* kv, void* cache, KVFormat format, int rows,
              const float* angles, const int* position, int k, Stream s) {
    dim3 grid(64+576/64,k);
    if (format == KVFormat::bf16)
        stage_swa<<<grid,32,0,s>>>(q,kv,static_cast<uint16_t*>(cache),rows,angles,position);
    else if (format == KVFormat::fp32)
        stage_swa<<<grid,32,0,s>>>(q,kv,static_cast<float*>(cache),rows,angles,position);
    else throw std::invalid_argument("unexpected SWA format");
}
void restore_bf(BF w, uint16_t* dst, int count, bool kv, Stream s) {
    if (kv) restore<true><<<count/2048,128,0,s>>>(w,dst);
    else restore<false><<<count/2048,128,0,s>>>(w,dst);
}

void bf_shared(BF gate, BF up, const float* x, float* y, int k, Stream s) {
    if (k < 1 || k > max_batch) throw std::invalid_argument("shared projection shape");
    using Launch = decltype(&launch_shared<1>);
    static constexpr Launch launch[]{launch_shared<1>,launch_shared<2>,launch_shared<3>,launch_shared<4>,
                                     launch_shared<5>,launch_shared<6>,launch_shared<7>,launch_shared<8>};
    static_assert(sizeof(launch)/sizeof(launch[0]) == max_batch);
    launch[k-1](gate,up,x,y,s);
}

void bf_pair(BF w0, BF w1, const float* x, float* y0, float* y1, int n, int m, int k, Stream s) {
    const bool shape = (n == 1024 && m == 576) || (n == experts && m == dim) ||
                       (n == dim && m == dim);
    if (!shape || k < 1 || k > max_batch) throw std::invalid_argument("BF16 pair shape");
    using Launch = decltype(&launch_pair<1>);
    static constexpr Launch launch[] = {launch_pair<1>,launch_pair<2>,launch_pair<3>,launch_pair<4>,
                                        launch_pair<5>,launch_pair<6>,launch_pair<7>,launch_pair<8>};
    static_assert(sizeof(launch)/sizeof(launch[0]) == max_batch);
    launch[k-1](w0,w1,x,y0,y1,n,m,s);
}

void bf_linear(BF w, const float* x, float* y, int rows, int cols, int k, Stream s,
               BF bias, bool packed, bool agent) {
    if (rows%8 || cols%128) throw std::invalid_argument("BF16 projection shape");
    // Gate, routed down and routed up are identified by exact allocation.
    // Bulk tiles wider than the decode scratch take the normal W4 path.
    if (k <= max_batch && rows == width && cols == dim) {
        auto tap = router_tap(w);
        if (tap.bank) {
            sketch_merge<<<dim3(dim/8,k),128,0,s>>>(tap,x);
            x = &tap.work->merged[0][0];
        }
    }
    if (packed) {
        if (bias || cols%512) throw std::invalid_argument("Z0 projection shape");
        switch (k) {
        // Four waves per CTA; each wave reuses x for two adjacent outputs.
        case 1: project_z0<1,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 2: project_z0<2,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 3: project_z0<3,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 4: project_z0<4,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 5: project_z0<5,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 6: project_z0<6,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 7: project_z0<7,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k); return;
        case 8:
            if (rows == dim && cols == width) project_z0<8,4><<<rows/16,128,0,s>>>(w,x,y,rows,cols,k);
            else project_z0<8,2><<<rows/8,128,0,s>>>(w,x,y,rows,cols,k);
            return;
        default: project_z0<8,2,false><<<dim3(rows/8,(k+7)/8),128,0,s>>>(w,x,y,rows,cols,k); return;
        }
    }
    // Decode verification is never wider than eight. Specialize the
    // live width so short proposals do not reserve eight accumulators
    // and test the tail inside every 128-channel stripe.
    if (agent && k >= 32 && rows%16 == 0) {
        if (k >= 320 && rows%32 == 0)
            register_tile<6,8><<<dim3((k+5)/6,rows/32),128,0,s>>>(w,x,y,rows,cols,k,bias);
        else register_tile<8,4><<<dim3((k+7)/8,rows/16),128,0,s>>>(w,x,y,rows,cols,k,bias);
    } else if (agent && k >= 1 && k <= max_batch && !bias && rows == width && cols == dim) {
        using Launch = decltype(&launch_latent<1>);
        static constexpr Launch launch[]{launch_latent<1>,launch_latent<2>,launch_latent<3>,launch_latent<4>,
                                         launch_latent<5>,launch_latent<6>,launch_latent<7>,launch_latent<8>};
        static_assert(sizeof(launch)/sizeof(launch[0]) == max_batch);
        launch[k-1](w,x,y,s);
    } else if (rows == width && k >= 2 && k <= 4) {
        if (k == 2) project<2,true,2><<<rows/16,256,0,s>>>(w,x,y,rows,cols,k,bias);
        if (k == 3) project<3,true,2><<<rows/16,256,0,s>>>(w,x,y,rows,cols,k,bias);
        if (k == 4) project<4,true,2><<<rows/16,256,0,s>>>(w,x,y,rows,cols,k,bias);
    } else switch (k) {
    case 1: project<1><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 2: project<2><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 3: project<3><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 4: project<4><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 5: project<5><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 6: project<6><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 7: project<7><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 8: project<8><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    default: project<8,false><<<dim3(rows/8,(k+7)/8),256,0,s>>>(w,x,y,rows,cols,k,bias);
    }
    if (rows == experts && cols == width) {
        auto tap = router_tap(w);
        if (k > max_batch) tap.bank = nullptr;
        if (tap.hits || tap.owner) route_budget<<<k,experts,0,s>>>(y,tap);
    } else if (k <= max_batch && rows == dim && cols == width) {
        auto tap = router_tap(w);
        if (tap.bank) sketch_gate<<<dim3(16,k),128,0,s>>>(tap,y);
    }
}
void rms(float* data, BF w, int cols, int stride, int k, Stream s, float eps, const float* residual) {
    if (k <= max_batch && cols == width)
        normalize_width<width><<<k,256,0,s>>>(data,w,stride,eps,residual);
    else if (k <= max_batch && cols == 1024)
        normalize_width<1024><<<k,256,0,s>>>(data,w,stride,eps,residual);
    else if (k <= max_batch && cols == 512)
        normalize_width<512><<<k,256,0,s>>>(data,w,stride,eps,residual);
    else normalize<false><<<k,256,0,s>>>(data,w,cols,stride,eps,residual,nullptr);
}
void head_norm(const float* src, float* dst, BF w, int k, Stream s) {
    normalize<true><<<k,256,0,s>>>(dst,w,width,width,1.e-5f,nullptr,src);
}
void rotate(float* data, int channels, int heads, const float* angles, int k, Stream s) {
    rotary<<<dim3(heads,k),32,0,s>>>(data,channels,angles);
}
void swiglu(float* gate, const float* up, int elements, Stream s) {
    activate<<<elements/256,256,0,s>>>(gate,up);
}
void inject(float* streams, float* delta, const float* key, const float* value,
            BF norm, BF scale, int branch, int k, Stream s, int start, int end) {
    add_memory<<<k,256,0,s>>>(streams,delta,key,value,norm,scale,branch,start,end);
}

namespace {
__global__ void lora_project_a(const float* __restrict__ a, const float* __restrict__ x,
                               float* __restrict__ mid, int cols, int rank, float scale) {
    int t = blockIdx.x;
    int r = blockIdx.y;
    const float* xr = x + size_t(t) * cols;
    const float* ar = a + size_t(r) * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        sum += xr[c] * ar[c];
    __shared__ float buf[256];
    buf[threadIdx.x] = sum;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) buf[threadIdx.x] += buf[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) mid[size_t(t) * rank + r] = buf[0] * scale;
}

__global__ void lora_project_b(const float* __restrict__ b, const float* __restrict__ mid,
                               float* __restrict__ y, int rows, int rank) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (o >= rows) return;
    const float* mr = mid + size_t(t) * rank;
    const float* br = b + size_t(o) * rank;
    float sum = 0.f;
    for (int r = 0; r < rank; ++r)
        sum += br[r] * mr[r];
    y[size_t(t) * rows + o] += sum;
}
} // namespace

void lora_add(const float* a, const float* b, float* mid, const float* x, float* y,
              int rows, int cols, int rank, float scale, int k, Stream s) {
    lora_project_a<<<dim3(k, rank), 256, 0, s>>>(a, x, mid, cols, rank, scale);
    lora_project_b<<<dim3((rows + 255) / 256, k), 256, 0, s>>>(b, mid, y, rows, rank);
}
} // namespace hy4::target

// ---- Native compact GGUF expert kernels (Q2_K / Q3_K / IQ4_XS / Q4_K) ----
namespace hy4 {
namespace {

__device__ __forceinline__ __half2 qh_bits(uint32_t u) {
    return __half2(__builtin_bit_cast(_Float16_2, u));
}
__device__ __forceinline__ uint32_t qh_u32(__half2 h) {
    return __builtin_bit_cast(uint32_t, h.data);
}

__device__ __forceinline__ uint16_t q_ld16(const uint8_t* p) {
    return uint16_t(p[0] | (p[1] << 8));
}

// A lane reads eight bytes once, then takes four two-bit planes. Its
// columns are 32 apart. Q3 blocks are 110 bytes: memcpy allows 2-byte alignment.
struct alignas(16) QPack { __half2 v[4]; };
template<int T>
__device__ __forceinline__ void q_planes(const uint8_t* bp, int lane, QPack (&w)[4]) {
    constexpr bool q3 = T == int(GQuant::Q3_K);
    const int h = lane/4, off = (lane&3)*8;
    uint2 q, hm{}, sc{};
    unsigned high = 0;
    __builtin_memcpy(&q, bp+(q3 ? 32 : 16)+32*h+off, 8);
    if constexpr (q3) {
        __builtin_memcpy(&hm, bp+off, 8);
        __builtin_memcpy(&sc, bp+96, 8);
        __builtin_memcpy(&high, bp+104, 4);
    } else {
        __builtin_memcpy(&sc, bp+8*h, 8);
    }
    // Select even or odd scale bytes. Q3 stores two groups per byte.
    unsigned ls = __builtin_amdgcn_perm(sc.y,sc.x,(off&16) ? 0x07050301 : 0x06040200);
    if constexpr (q3) ls >>= 4*h;
    unsigned hs = (high >> (8*(off/16))) >> (4*h);
    __half2 steps[2], offsets[2];
    if constexpr (!q3) {
        // A half has unit spacing at 1024. Inserting a nibble and then
        // subtracting 1024 produces exactly 0..15 in both lanes. Scale
        // products of a finite half and a nibble fit exactly in FP32,
        // so the packed multiply rounds at the same point as before.
        auto d = qh_bits(q_ld16(bp+80)*0x10001u);
        auto neg = qh_bits((q_ld16(bp+82)^0x8000u)*0x10001u);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t s = __builtin_amdgcn_perm(0,ls,i ? 0x0c030c02u : 0x0c010c00u);
            auto base = qh_bits(0x64006400u);
            auto a = __hsub2(qh_bits(0x64006400u | (s & 0x000f000fu)),base);
            auto b = __hsub2(qh_bits(0x64006400u | ((s>>4) & 0x000f000fu)),base);
            steps[i] = __hmul2(a,d);
            offsets[i] = __hmul2(b,neg);
        }
    }
    unsigned a[] = {q.x,q.y}, b[] = {hm.x >> (4*h),hm.y >> (4*h)};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 scale, bias;
        if constexpr (q3) {
            int lo = (ls >> (8*j)) & 15, hi = (hs >> (16*(j&1)+2*(j>>1))) & 3;
            scale = __float2half2_rn(__half2float(__ushort_as_half(q_ld16(bp+108)))*(lo+16*hi-32));
        } else {
            scale = j&1 ? __high2half2(steps[j/2]) : __low2half2(steps[j/2]);
            bias = j&1 ? __high2half2(offsets[j/2]) : __low2half2(offsets[j/2]);
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            unsigned z = (a[k] >> (2*j)) & 0x03030303u;
            if constexpr (q3) z |= ((b[k] >> j) & 0x01010101u) << 2;
            // FP16 codes -4..3 have zero low bytes. V_PERM uses one byte
            // per selector, indexing operand two first. Selector 12 emits zero.
            unsigned lut = __builtin_amdgcn_perm(0x42403c00u,q3 ? 0xbcc0c2c4u : 0x42403c00u,z);
            auto lo = qh_bits(__builtin_amdgcn_perm(lut,lut,0x010c000c));
            auto hi = qh_bits(__builtin_amdgcn_perm(lut,lut,0x030c020c));
            if constexpr (q3) {
                w[j].v[2*k] = __hmul2(lo,scale);
                w[j].v[2*k+1] = __hmul2(hi,scale);
            } else {
                w[j].v[2*k] = __hfma2(lo,scale,bias);
                w[j].v[2*k+1] = __hfma2(hi,scale,bias);
            }
        }
    }
}
// For a packed prefill job the high 16 bits identify the original token,
// the low 16 its compact output slot. Ordinary jobs remain tile-relative.
template<bool Live> __device__ __forceinline__ unsigned q_slot(unsigned r) {
    return Live ? r&0xffffu : r;
}
template<bool Live> __device__ __forceinline__ unsigned q_token(unsigned r) {
    return Live ? r>>16 : r/routes;
}

// B=0 is a mixed decode grid. Every workgroup owns one job, so the
// width branch is uniform. Visit the widest jobs first to avoid ending
// the grid with just a few long-running workgroups. No route is remapped.
template<int B>
__device__ __forceinline__ const Job& select_job(const MoE& p, int first) {
    const int job = B != 0 ? blockIdx.y : gridDim.y-1-blockIdx.y;
    return p.jobs[first+job];
}

template<int R, int B, bool Down, int T, bool Live = false>
__device__ __forceinline__ void plane_job(MoE p, const Job& j) {
    const auto e = p.qviews[j.expert];
    constexpr int BB = gq_block_bytes(GQuant(T));
    const int lane = threadIdx.x%8, row0 = (blockIdx.x*16+threadIdx.x/8)*R;
    unsigned route[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) route[b] = j.route[b < j.count ? b : 0];
    float a[R][B]{}, u[R][B]{};
    #pragma clang loop unroll(disable)
    for (int blk = 0; blk < gq_blocks_per_row; ++blk) {
        QPack g[R][4], v[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int off = ((row0+r)*gq_blocks_per_row+blk)*BB;
            q_planes<T>((Down ? e.down : e.gate)+off,lane,g[r]);
            if constexpr (!Down) q_planes<T>(e.up+off,lane,v[r]);
        }
        #if defined(__gfx906__)
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            #pragma unroll
            for (int b = 0; b < B; ++b) {
        #else
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
        #endif
                auto x = Down ? p.midh+q_slot<Live>(route[b])*dim : p.xh+q_token<Live>(route[b])*dim;
                int col = blk*256+(lane/4)*128+(lane%4)*8+(k/4)*32;
                auto z = reinterpret_cast<const QPack*>(x+col)->v[k%4];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    a[r][b] = amd_mixed_dot(g[r][k/4].v[k%4],z,a[r][b],false);
                    if constexpr (!Down) u[r][b] = amd_mixed_dot(v[r][k/4].v[k%4],z,u[r][b],false);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        #pragma unroll
        for (int b=0;b<B;++b) {
            float y = sum<8>(a[r][b]);
            if constexpr (!Down) {
                float up = sum<8>(u[r][b]);
                y = fminf(y, 10.f);
                y *= sigmoid(y) * fmaxf(-10.f, fminf(10.f, up));
            }
            if (!lane && b < j.count) {
                int i = q_slot<Live>(route[b])*dim+row;
                if constexpr (Down) p.part[i] = y;
                else p.midh[i] = __half_as_ushort(__float2half_rn(y));
            }
        }
    }
}

template<int R, int B, bool Down, int T, bool Live = false>
#if defined(__gfx906__)
__global__ __launch_bounds__(128,3)
#else
__global__ __launch_bounds__(128)
#endif
void project_planes(MoE p, int first) {
    const Job& j = select_job<B>(p,first);
    if (!j.count) return;
    if constexpr (B != 0) plane_job<R,B,Down,T,Live>(p,j);
    else if (j.count == 1) plane_job<R,1,Down,T,Live>(p,j);
    else if (j.count == 2) plane_job<R,2,Down,T,Live>(p,j);
    else if (j.count <= 4) plane_job<R,4,Down,T,Live>(p,j);
    else plane_job<R,8,Down,T,Live>(p,j);
}

__device__ __forceinline__ void q4_scale_min(const uint8_t* q, int j, float d, float dm, float& ds, float& mn) {
    int sc, m;
    if (j < 4) { sc = q[j] & 63; m = q[j+4] & 63; }
    else { sc = (q[j+4] & 15) | ((q[j-4] >> 6) << 4);
           m = (q[j+4] >> 4) | ((q[j] >> 6) << 4); }
    ds = d * float(sc); mn = dm * float(m);
}
struct alignas(16) QH2x4 { __half2 a, b, c, d; };

template<int T>
__device__ __forceinline__ void q_dec8_h2(const uint8_t* bp, int lane, const int8_t* qlut,
        __half2& h0, __half2& h1, __half2& h2, __half2& h3) {

    int lv = lane & 15;
    if constexpr (T == int(GQuant::IQ4_XS)) {
        int ib = lane >> 2;
        int qtr = lv & 3;
        int high = qtr >= 2, boff = (qtr & 1)*8;
        float d = __half2float(__ushort_as_half(q_ld16(bp)));
        uint16_t shh = q_ld16(bp + 2);
        int ls = ((bp[4 + ib/2] >> (4*(ib&1))) & 15) | (((shh >> (2*ib)) & 3) << 4);
        float dl = d * float(ls - 32);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 8 + ib*16 + boff);
        uint32_t qa = qp[0], qb = qp[1];
        int ns = high ? 4 : 0;
        float w0 = dl * float(int(qlut[(qa >> (ns + 0)) & 15]));
        float w1 = dl * float(int(qlut[(qa >> (ns + 8)) & 15]));
        float w2 = dl * float(int(qlut[(qa >> (ns + 16)) & 15]));
        float w3 = dl * float(int(qlut[(qa >> (ns + 24)) & 15]));
        float w4 = dl * float(int(qlut[(qb >> (ns + 0)) & 15]));
        float w5 = dl * float(int(qlut[(qb >> (ns + 8)) & 15]));
        float w6 = dl * float(int(qlut[(qb >> (ns + 16)) & 15]));
        float w7 = dl * float(int(qlut[(qb >> (ns + 24)) & 15]));
        h0 = __floats2half2_rn(w0, w1); h1 = __floats2half2_rn(w2, w3);
        h2 = __floats2half2_rn(w4, w5); h3 = __floats2half2_rn(w6, w7);
    } else if constexpr (T == int(GQuant::Q4_K)) {
        int g = lane >> 2;
        int step = g >> 1, high = g & 1, boff = (lv & 3)*8;
        float d = __half2float(__ushort_as_half(q_ld16(bp)));
        float dm = __half2float(__ushort_as_half(q_ld16(bp + 2)));
        float ds, mn; q4_scale_min(bp + 4, g, d, dm, ds, mn);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 16 + step*32 + boff);
        uint32_t qa = qp[0], qb = qp[1];
        uint32_t na = high ? ((qa >> 4) & 0x0f0f0f0fu) : (qa & 0x0f0f0f0fu);
        uint32_t nb = high ? ((qb >> 4) & 0x0f0f0f0fu) : (qb & 0x0f0f0f0fu);
        float w0 = ds * float((na >> 0) & 15) - mn;  float w1 = ds * float((na >> 8) & 15) - mn;
        float w2 = ds * float((na >> 16) & 15) - mn; float w3 = ds * float((na >> 24) & 15) - mn;
        float w4 = ds * float((nb >> 0) & 15) - mn;  float w5 = ds * float((nb >> 8) & 15) - mn;
        float w6 = ds * float((nb >> 16) & 15) - mn; float w7 = ds * float((nb >> 24) & 15) - mn;
        h0 = __floats2half2_rn(w0, w1); h1 = __floats2half2_rn(w2, w3);
        h2 = __floats2half2_rn(w4, w5); h3 = __floats2half2_rn(w6, w7);
    }

}
template<int R, int B, bool Down, int T, bool Live = false>
__device__ __forceinline__ void half_job(MoE p, const Job& j, const int8_t* qlut) {
    const auto e = p.qviews[j.expert];
    int group = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row0 = blockIdx.x*(4*R) + group*R;
    unsigned route[B];
    #pragma unroll
    for (int b=0;b<B;++b) route[b]=j.route[b<j.count?b:0];
    constexpr int RB = gq_row_bytes(GQuant(T));
    constexpr int BB = gq_block_bytes(GQuant(T));
    float a[R][B]{}, u[R][B]{};
    const __half* xh = reinterpret_cast<const __half*>(p.xh);
    const __half* xmh = reinterpret_cast<const __half*>(p.midh);
    #pragma clang loop unroll(disable)
    for (int blk = 0; blk < gq_blocks_per_row; ++blk) {
        __half2 gh[R][4], uh[R][4];

        {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row0 + r;
                if constexpr (Down) {
                    q_dec8_h2<T>(e.down + size_t(row)*RB + blk*BB, lane, qlut,
                                      gh[r][0], gh[r][1], gh[r][2], gh[r][3]);
                } else {
                    q_dec8_h2<T>(e.gate + size_t(row)*RB + blk*BB, lane, qlut,
                                      gh[r][0], gh[r][1], gh[r][2], gh[r][3]);
                    q_dec8_h2<T>(e.up + size_t(row)*RB + blk*BB, lane, qlut,
                                      uh[r][0], uh[r][1], uh[r][2], uh[r][3]);
                }
            }
        }

        int col = blk*256 + lane*8;
        #pragma unroll
        for (int b=0;b<B;++b) {
            const __half* xp = Down ? xmh + q_slot<Live>(route[b])*dim + col
                                   : xh + q_token<Live>(route[b])*dim + col;
            const QH2x4 xv = *reinterpret_cast<const QH2x4*>(xp);
            __half2 x0=xv.a, x1=xv.b, x2=xv.c, x3=xv.d;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                a[r][b]=amd_mixed_dot(gh[r][0],x0,a[r][b],false);
                a[r][b]=amd_mixed_dot(gh[r][1],x1,a[r][b],false);
                a[r][b]=amd_mixed_dot(gh[r][2],x2,a[r][b],false);
                a[r][b]=amd_mixed_dot(gh[r][3],x3,a[r][b],false);
                if constexpr (!Down) {
                    u[r][b]=amd_mixed_dot(uh[r][0],x0,u[r][b],false);
                    u[r][b]=amd_mixed_dot(uh[r][1],x1,u[r][b],false);
                    u[r][b]=amd_mixed_dot(uh[r][2],x2,u[r][b],false);
                    u[r][b]=amd_mixed_dot(uh[r][3],x3,u[r][b],false);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        #pragma unroll
        for (int b=0;b<B;++b) {
            float y = sum<32>(a[r][b]);
            if constexpr (!Down) {
                float up = sum<32>(u[r][b]);
                y = fminf(y, 10.f);
                y *= sigmoid(y) * fmaxf(-10.f, fminf(10.f, up));
            }
            if (!lane && b < j.count) {
                int i = q_slot<Live>(route[b])*dim+row;
                if constexpr (Down) p.part[i] = y;
                else p.midh[i] = __half_as_ushort(__float2half_rn(y));
            }
        }
    }
}

template<int R, int B, bool Down, int T, bool Live = false>
__global__ __launch_bounds__(128) void project_quant_h(MoE p, int first) {
    __shared__ int8_t qlut[16];
    if constexpr (T == int(GQuant::IQ4_XS)) {
        if (threadIdx.x < 16) {
            const int8_t t[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            qlut[threadIdx.x] = t[threadIdx.x];
        }
        __syncthreads();
    }
    const Job& j = select_job<B>(p,first);
    if (!j.count) return;
    if constexpr (B != 0) half_job<R,B,Down,T,Live>(p,j,qlut);
    else if (j.count == 1) half_job<R,1,Down,T,Live>(p,j,qlut);
    else if (j.count == 2) half_job<R,2,Down,T,Live>(p,j,qlut);
    else if (j.count <= 4) half_job<R,4,Down,T,Live>(p,j,qlut);
    else half_job<R,8,Down,T,Live>(p,j,qlut);
}
__global__ void q_convert_f32_half(const float* src, uint16_t* dst, int count4) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count4) return;
    float4 v = *reinterpret_cast<const float4*>(src + size_t(i)*4);
    uint2 out{qh_u32(__floats2half2_rn(v.x, v.y)), qh_u32(__floats2half2_rn(v.z, v.w))};
    *reinterpret_cast<uint2*>(dst + size_t(i)*4) = out;
}
void q_convert_rows(const float* src, uint16_t* dst, size_t rows, hipStream_t stream) {
    size_t count4 = rows*dim/4;
    if (!count4) return;
    q_convert_f32_half<<<(unsigned(count4)+255)/256,256,0,stream>>>(src,dst,int(count4));
}
void q_launch_type(int t) {
    if (t < 1 || t > 4) throw std::invalid_argument("unsupported compact expert quant type");
}

// Reuse the FP32 mid arena: all routed half intermediates, then half input.
// Each projection only reads the live routes written on the same stream.
void q_prepare(MoE& p, int batch, hipStream_t stream, bool prepared = false) {
    if (batch <= 0 || !p.mid || !p.qviews || p.qtype[0] != p.qtype[1])
        throw std::invalid_argument("invalid compact projection");
    for (auto t : p.qtype) q_launch_type(t);
    static_assert(1+routes <= 2*routes);
    p.midh = reinterpret_cast<uint16_t*>(p.mid);
    if (prepared) return;
    auto xh = p.midh+size_t(batch)*routes*dim;
    p.xh = xh;
    q_convert_rows(p.x,xh,batch,stream);
}

template<int B, bool Down, bool Live = false>
void q_launch(MoE p, int first, int count, hipStream_t stream) {
    if (!count) return;
    // Mixed grids trade adjacent rows for more independent workgroups.
    constexpr int rows = (B != 0 && Down) ? 2 : 1;
    dim3 grid(dim/(16*rows),count);
    constexpr int wide = (Down ? 2 : 1)*(B != 0 ? 2 : 1);
    dim3 grid4(dim/(4*wide),count);
    switch (GQuant(p.qtype[Down ? 2 : 0])) {
    case GQuant::Q2_K: project_planes<rows,B,Down,1,Live><<<grid,128,0,stream>>>(p,first); break;
    case GQuant::Q3_K: project_planes<rows,B,Down,2,Live><<<grid,128,0,stream>>>(p,first); break;
    case GQuant::IQ4_XS: project_quant_h<wide,B,Down,3,Live><<<grid4,128,0,stream>>>(p,first); break;
    case GQuant::Q4_K: project_quant_h<wide,B,Down,4,Live><<<grid4,128,0,stream>>>(p,first); break;
    default: throw std::invalid_argument("unknown compact quant type");
    }
}

template<bool Down>
void q_pass(const Plan& host, MoE p, hipStream_t stream) {
    auto& o = host.offsets;
    q_launch<1,Down>(p,o[0],o[1]-o[0],stream);
    q_launch<2,Down>(p,o[1],o[2]-o[1],stream);
    q_launch<4,Down>(p,o[2],o[3]-o[2],stream);
    q_launch<8,Down>(p,o[3],o[4]-o[3],stream);
}
__device__ inline void q_reduce_routes(MoE p, int i, unsigned active) {
    int token = i / dim;
    float acc = 0;
    #pragma unroll
    for (int rank = 0; rank < routes; ++rank) {
        int r = token*routes + rank;
        if (active & (1u << rank)) acc = fmaf(p.gains[r], p.part[r*dim + i%dim], acc);
    }
    p.out[i] = acc;
}
// Fixed order and gains from the original token. Slots advance only for
// resident nonzero routes. Preserve even the cleared terms of gpu_reduce.
__global__ void combine_live(MoE p, const uint32_t* rows) {
    int i = blockIdx.x*128+threadIdx.x, token = i/dim;
    unsigned word = rows[token], slot = word>>16;
    float acc = 0;
    #pragma unroll
    for (int rank = 0; rank < routes; ++rank) {
        float value = 0;
        if (word & (1u<<rank)) value = p.part[slot++*dim+i%dim];
        acc = fmaf(p.gains[token*routes+rank],value,acc);
    }
    p.out[i] = acc;
}

__global__ void q_combine(MoE p) {
    q_reduce_routes(p, blockIdx.x*128 + threadIdx.x, ~0u);
}
__global__ void q_combine_local(MoE p, uint64_t lo, uint64_t hi) {
    int i = blockIdx.x*128 + threadIdx.x, token = blockIdx.x/(dim/128);
    uint64_t bits = token < 4 ? lo : hi;
    q_reduce_routes(p, i, unsigned(bits >> (routes*(token%4))));
}
} // namespace

void gpu_quant_live(MoE p, int count, int narrow, int hits, const uint32_t* rows,
                    size_t arena_floats, hipStream_t stream) {
    // The caller checks the arena size against the live packet, not the
    // number of input rows. All slices are aligned by the latent width.
    if (p.batch < 1 || p.batch > 1024 || hits < 1 || hits > p.batch*routes ||
        count < 1 || count > hits || hits > count*max_batch || narrow < 0 || narrow > count ||
        !rows || !p.x || !p.jobs || !p.gains || !p.out ||
        size_t(3*hits+p.batch)*dim/2 > arena_floats)
        throw std::invalid_argument("invalid resident packet");
    q_prepare(p,p.batch,stream,true);
    auto xh = p.midh+size_t(hits)*dim;
    p.xh = xh;
    p.part = reinterpret_cast<float*>(xh+size_t(p.batch)*dim);
    q_convert_rows(p.x,xh,p.batch,stream);
    q_launch<0,false,true>(p,0,narrow,stream);
    q_launch<8,false,true>(p,narrow,count-narrow,stream);
    q_launch<0,true,true>(p,0,narrow,stream);
    q_launch<8,true,true>(p,narrow,count-narrow,stream);
    combine_live<<<p.batch*dim/128,128,0,stream>>>(p,rows);
}

void gpu_quant_tiles(MoE p, int count, hipStream_t stream, int narrow) {
    if (narrow < 0 || narrow > count) throw std::invalid_argument("invalid compact tile split");
    if (!count) return;
    q_prepare(p,p.batch,stream);
    // The mixed decode grid handles small tails; avoid its register cost
    // on full prefill jobs. The half input is prepared only once per tile.
    q_launch<0,false>(p,0,narrow,stream);
    q_launch<8,false>(p,narrow,count-narrow,stream);
    q_launch<0,true>(p,0,narrow,stream);
    q_launch<8,true>(p,narrow,count-narrow,stream);
}

void gpu_quant_moe(const Plan& host, MoE p, hipStream_t stream, bool mixed_grid) {
    q_prepare(p,host.batch,stream,p.xh != nullptr);
    const auto& o = host.offsets;
    auto boundary = [&](int i) { return o[i] != 0 && o[i] != o[4]; };
    if (mixed_grid && (boundary(1) || boundary(2) || boundary(3))) {
        q_launch<0,false>(p,0,o[4],stream);
        q_launch<0,true>(p,0,o[4],stream);
    } else {
        // No launch to eliminate for a single populated bucket.
        q_pass<false>(host,p,stream);
        q_pass<true>(host,p,stream);
    }
    if (host.partial) {
        uint64_t mask[2]{};
        for (const Job& job : host.jobs)
            for (int b = 0; b < job.count; ++b) {
                int r = job.route[b];
                mask[r/64] |= uint64_t(1) << (r%64);
            }
        q_combine_local<<<host.batch*dim/128,128,0,stream>>>(p,mask[0],mask[1]);
    } else q_combine<<<host.batch*dim/128,128,0,stream>>>(p);
}
} // namespace hy4
