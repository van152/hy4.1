#pragma once
#include "quant.hpp"
#include "draft_norm.hpp"
#include "lc_beam.hpp"

namespace hy4::runtime::ops {

// Interleave j and j+4 in a binary16 pair. The magic exponent maps
// an unsigned nibble to 1024..1039 exactly; subtracting 1032 centers it.
// QDQ codes fit in binary16 exactly; the FP32 token scale is applied once.
using H8 = _Float16 __attribute__((ext_vector_type(8)));
__device__ inline float dot8(unsigned bits, H8 v) {
#if defined(__HIP_DEVICE_COMPILE__)
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto h = __builtin_bit_cast(H2,0x64006400u|((bits>>(4*i))&0xf000f));
        H2 q = {v[i*2],v[i*2+1]};
        sum = __builtin_amdgcn_fdot2(h-H2{1032,1032},q,sum,false);
    }
    return sum;
#else
    (void)bits; (void)v;
    return 0;
#endif
}

template<int K, int Threads>
__device__ void pack_token(const BF* x, _Float16* q, float* scale, int* invalid) {
    q += blockIdx.x*K;
    scale += blockIdx.x;
    float a[K/Threads], peak = 0;
    #pragma unroll
    for (int j = 0; j < K/Threads; ++j) {
        a[j] = fp(x[j*Threads+threadIdx.x]);
        if (!isfinite(a[j])) atomicExch(invalid,1);
        peak = fmaxf(peak,fabsf(a[j]));
    }
    float s = fmaxf(reduce<true>(peak),1.e-12f)/448.f;
    if (!threadIdx.x) scale[0] = s;
    #pragma unroll
    for (int j = 0; j < K/Threads; ++j) {
        int i = j*Threads+threadIdx.x;
        q[i/8*8+i%4*2+i%8/4] = code_fn(a[j],s);
    }
}

template<int K, int Threads>
__global__ void pack_mid(const BF* x, _Float16* q, float* scale, int* invalid) {
    pack_token<K,Threads>(x+blockIdx.x*K,q,scale,invalid);
}

__global__ __launch_bounds__(256) void pack_lc(const BF* h, const BF* embedding, const BF* gamma,
                        int anchor, DraftResult* result, int slot, _Float16* q, float* scale,
                        const BeamPath* parents, const int* live_anchor = nullptr) {
    if (live_anchor && !slot) anchor = *live_anchor;
    // Last lane tracks greedy even when the beam has pruned its prefix.
    int id = !slot ? anchor : blockIdx.x+1 == gridDim.x ? result->proposals.ids[slot-1]
                                                        : parents[blockIdx.x].ids[slot-1];
    const auto* e = embedding+id*width;
    float values[width/256];
    float inv = draft_rms<width>(e,values);
    __shared__ BF input[2*width];
    #pragma unroll
    for (int j = 0; j < width; j += 256) {
        int d = j+threadIdx.x;
        input[d] = h[d];
        input[width+d] = bf(values[j/256]*inv*fp(gamma[d]));
    }
    // pack_token reads the same stride and lane that wrote each entry.
    pack_token<2*width,256>(input,q,scale,&result->invalid);
}

// One packed read per pack and weight matrix, reused across all parents.
// M=1 is the original greedy reduction, including the BF16 boundaries.
struct Group {
    unsigned bits;
    float scale;
    // Keep the original dot_group multiply separate from accumulation.
    __device__ float dot(H8 v) const { return scale*dot8(bits,v); }
};

template<int K>
__device__ inline Group load_group(Linear a, int row, int i) {
    return {static_cast<const unsigned*>(a.weight)[row*(K/8)+i],
            fp(a.scales[row*(K/128)+i/16])};
}

template<int M>
__global__ void lc_gate(Linear gate, Linear up, const H8* x, const float* scale, BF* mid) {
    constexpr int k = 2*width;
    int row = blockIdx.x*4+threadIdx.x/32;
    float g[M]{}, u[M]{};
    #pragma unroll 4
    for (int i = threadIdx.x%32; i < k/8; i += 32) {
        auto wg = load_group<k>(gate,row,i), wu = load_group<k>(up,row,i);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            H8 v = x[m*(k/8)+i];
            g[m] += wg.dot(v);
            u[m] += wu.dot(v);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = round_bf(sum0(g[m])*scale[m]);
        float b = round_bf(sum0(u[m])*scale[m]);
        if (!(threadIdx.x%32)) mid[m*width+row] = bf(a*sigmoid(a)*b);
    }
}

template<int M>
__global__ void lc_down(Linear down, const H8* x, const float* scale, BF* low,
                        const BF* scales, int slot) {
    int i = threadIdx.x;
    float s[M]{};
    static_assert(width % (8*128) == 0);
    #pragma unroll
    for (int j = 0; j < width/8; j += 128) {
        auto w = load_group<width>(down,blockIdx.x,i+j);
        #pragma unroll
        for (int m = 0; m < M; ++m)
            s[m] += w.dot(x[m*(width/8)+i+j]);
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = round_bf(reduce(s[m])*scale[m]);
        if (!i) low[m*128+blockIdx.x] = bf(v*fp(scales[slot]));
    }
}

template<int M>
__global__ void lc_out(Linear a, const H8* x, const float* scale, BF* logits,
                       unsigned* winners, int* invalid, BF* candidates, const float* raw) {
    int t = threadIdx.x, row = blockIdx.x*32+t/4;
    auto p = static_cast<const uint4*>(a.weight)[row*4+t%4];
    int j = (t%4)*4;
    unsigned key = 0;
    float base = t%4 ? 0.f : fp(logits[row]), w = t%4 ? 0.f : fp(a.scales[row]);
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        auto q = x+m*16+j;
        float v = dot8(p.x,q[0])+dot8(p.y,q[1])+dot8(p.z,q[2])+dot8(p.w,q[3]);
        v += __shfl_xor(v,2,4);
        v += __shfl_xor(v,1,4);
        if (!(t%4)) {
            float delta = v*(w*scale[m]);
            // For English prose, temper the first two learned residuals.
            // Rank before rounding; the probability buffer remains BF16.
            float score = raw ? raw[row]+.5f*delta : base+round_bf(delta);
            BF y = bf(score);
            if (!isfinite(fp(y))) atomicExch(invalid,1);
            if (m+1 < M) candidates[m*vocab+row] = y;
            else {
                logits[row] = y;
                // Signed BF16 -> monotone unsigned, treating +/-0 identically.
                unsigned order = (y&0x8000) ? 0x8000-(y&0x7fff) : 0x8000+y;
                if (raw) {
                    // best_id reduces via float, so retain 24 exact key bits.
                    unsigned bits = __float_as_uint(score);
                    order = ((bits&0x80000000u) ? ~bits : bits^0x80000000u) >> 8;
                }
                key = (order<<5) | (31-t/4);
            }
        }
    }
    __shared__ unsigned partial[4];
    for (int i = 16; i >= 4; i >>= 1) key = max(key,__shfl_xor(key,i,32));
    if (!(t%32)) partial[t/32] = key;
    __syncthreads();
    if (!t) winners[blockIdx.x] = max(max(partial[0],partial[1]),max(partial[2],partial[3]));
}

// Two-level full-vocabulary log-sum-exp and stable top B. Special IDs
// participate in the normalizer, but cannot create unsafe verifier rows.
constexpr int lc_tiles = vocab/1024;
static_assert(vocab == lc_tiles*1024 && lc_tiles <= 128);
struct Tile {
    float peak, sum;
    int id[4];
    float value[4];
};

template<int B>
struct BeamScratch {
    Tile tile[B][lc_tiles];
    lc::Children row[B];
    BeamPath paths[2][B];
};

template<int B>
__global__ void shortlist(const BF* logits, BeamScratch<B>* work) {
    int t = threadIdx.x;
    auto& tile = work->tile[blockIdx.y][blockIdx.x];
    int base = blockIdx.x*1024+t;
    float v[4], peak = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = fp(logits[blockIdx.y*vocab+base+i*256]);
        peak = fmaxf(peak,v[i]);
    }
    peak = reduce<true>(peak);
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum += expf(v[i]-peak);
        if (base+i*256 >= 120000) v[i] = -INFINITY;
    }
    sum = reduce(sum);
    if (!t) {
        tile.peak = peak;
        tile.sum = sum;
    }
    for (int k = 0; k < B; ++k) {
        int j = 0;
        #pragma unroll
        for (int i = 1; i < 4; ++i)
            if (v[i] > v[j]) j = i;
        float high = reduce<true>(v[j]);
        int id = base+j*256;
        int best = -int(reduce<true>(v[j] == high && isfinite(high) ? -float(id) : -float(vocab)));
        if (!t) {
            tile.value[k] = high;
            tile.id[k] = best;
        }
        if (id == best) v[j] = -INFINITY;
    }
}

template<int B>
__global__ void normalize_candidates(BeamScratch<B>* work, int* invalid) {
    int t = threadIdx.x;
    const Tile& tile = work->tile[blockIdx.x][t < lc_tiles ? t : 0];
    auto& row = work->row[blockIdx.x];
    float peak = reduce<true>(t < lc_tiles ? tile.peak : -INFINITY);
    float log_sum = logf(reduce(t < lc_tiles ? tile.sum*expf(tile.peak-peak) : 0.f));
    int j = 0;
    for (int k = 0; k < B; ++k) {
        float v = t < lc_tiles ? tile.value[j] : -INFINITY;
        float high = reduce<true>(v);
        int id = -int(reduce<true>(v == high ? -float(tile.id[j]) : -float(vocab)));
        if (!t) {
            float p = (high-peak)-log_sum;
            bool valid = isfinite(p) && unsigned(id) < 120000;
            if (!valid) atomicExch(invalid,1);
            row.id[k] = valid ? id : 0; // stay in bounds until collect rejects
            row.logp[k] = valid ? p : 0.f;
        }
        if (tile.id[j] == id) ++j;
    }
}

template<int B>
__global__ void prune(BeamScratch<B>* work, DraftResult* result, int slot) {
    auto next = work->paths[slot%2];
    lc::advance<B>(slot,work->paths[1-slot%2],work->row,next);
    result->proposals.winner[slot] = next[0];
    result->proposals.beam = B;
}

__global__ void best_id(const unsigned* winners, DraftResult* result, int slot) {
    int id = 0;
    unsigned best = 0;
    for (int i = threadIdx.x; i < vocab/32; i += 256) {
        unsigned key = winners[i];
        if ((key>>5) > best) {
            best = key>>5;
            id = i*32+31-int(key&31);
        }
    }
    float peak = reduce<true>(float(best));
    float neg = reduce<true>(peak == float(best) ? -float(id) : -float(vocab));
    if (!threadIdx.x) result->proposals.ids[slot] = int(-neg);
}

// The learned confidence often saturates even when several LC tokens
// are tied. Normalize all seven corrected rows together, off the serial
// LC dependency chain. The peak is known from best_id.
constexpr int mass_tiles = 64;
__global__ void lc_mass(const BF* logits, const DraftResult* result, float* partial) {
    int slot = blockIdx.y;
    const auto* row = logits+slot*vocab;
    float peak = fp(row[result->proposals.ids[slot]]);
    float sum = 0;
    for (int i = blockIdx.x*256+threadIdx.x; i < vocab; i += mass_tiles*256)
        sum += __expf(fp(row[i])-peak);
    sum = reduce(sum);
    if (!threadIdx.x) partial[slot*mass_tiles+blockIdx.x] = sum;
}

// B=1 also has a winner at each depth: the greedy prefix itself. Use
// the same joint log probability convention as the shared-tile search.
__global__ void lc_prefix(const float* partial, DraftResult* result) {
    int slot = blockIdx.x;
    float joint = 0;
    for (int i = 0; i <= slot; ++i)
        joint -= logf(reduce(partial[i*mass_tiles+threadIdx.x]));
    if (!threadIdx.x) {
        auto& d = result->proposals;
        auto& path = d.winner[slot];
        for (int i = 0; i <= slot; ++i) {
            path.ids[i] = d.ids[i];
            path.confidence[i] = d.confidence[i];
        }
        path.sibling[0] = path.sibling[1] = -1;
        path.logp = joint;
        if (!slot) d.beam = 1;
    }
}

} // namespace hy4::runtime::ops
