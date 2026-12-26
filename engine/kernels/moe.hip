#include "device.hpp"
#include <cstdlib>

namespace hy4 {
namespace {
constexpr int lanes = 16;
constexpr int threads = 128;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));

// Pair nibbles 0/4, 1/5, ... so each packed weight needs just one shift
// and mask per dot2. Only the activation scratch is permuted, not the W4.
__device__ inline int paired(int i) { return i/8*8+i%4*2+i%8/4; }

__global__ void pack_latent(const float* x, _Float16* packed) {
    int i = blockIdx.x*threads+threadIdx.x;
    packed[paired(i)] = _Float16(x[i]);
}

__device__ inline float dot_w4(uint32_t w, Half8 x) {
    float acc = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto v = __builtin_bit_cast(Half2,0x64006400u|((w>>(4*i))&0xf000f));
        acc = __builtin_amdgcn_fdot2(v-Half2{1032,1032},Half2{x[2*i],x[2*i+1]},acc,false);
    }
#else
    (void)w; (void)x;
#endif
    return acc;
}

template<int B, bool Down, bool Packed = false>
__global__ __launch_bounds__(threads) void project(MoE p, int first) {
    const Job& j = p.jobs[first + blockIdx.y];
    if (!j.count) return; // masked route in a fixed-grid VRAM screen
    const auto e = p.expert(j.expert);
    int row = (blockIdx.x*threads + threadIdx.x) / lanes;
    int lane = threadIdx.x % lanes;

    int route[B];
    float a[B]{}, u[B]{};
    #pragma unroll
    for (int b = 0; b < B; ++b) route[b] = j.route[b < j.count ? b : 0];

    // One 64-byte group (16 dwords) per subwave, decoded once across the tile.
    #pragma clang loop unroll_count(B == 1 ? 2 : 1)
    for (int g = 0; g < dim/128; ++g) {
        int i = g*lanes + lane;
        uint32_t wa = Down ? e.down[row][i] : e.gu[row][i];
        float sa = bf(Down ? e.down_scale[row][g] : e.gu_scale[row][g]);
        uint32_t wu = Down ? 0 : e.gu[row+dim][i];
        float su = Down ? 0 : bf(e.gu_scale[row+dim][g]);

        #pragma unroll
        for (int b = 0; b < B; ++b) {
            int offset = (Down ? route[b] : route[b]/routes)*dim + i*8;
            float t = 0, v = 0;
            if constexpr (Packed) {
                auto x = reinterpret_cast<const Half8*>(Down ? p.mid : p.part)[offset/8];
                t = dot_w4(wa,x);
                if constexpr (!Down) v = dot_w4(wu,x);
            } else {
                auto x = (Down ? p.mid : p.x)+offset;
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    t = fmaf(float(int((wa >> (4*n)) & 15)-8), x[n], t);
                    if constexpr (!Down)
                        v = fmaf(float(int((wu >> (4*n)) & 15)-8), x[n], v);
                }
            }
            a[b] = fmaf(t, sa, a[b]);
            if constexpr (!Down) u[b] = fmaf(v, su, u[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float y = sum<lanes>(a[b]);
        if constexpr (!Down) {
            float up = sum<lanes>(u[b]);
            y = fminf(y, 10.f);
            y *= sigmoid(y) * fmaxf(-10.f, fminf(10.f, up));
        }
        if (!lane && b < j.count) {
            if constexpr (Packed && !Down)
                reinterpret_cast<_Float16*>(p.mid)[route[b]*dim + paired(row)] = _Float16(y);
            else
                (Down ? p.part : p.mid)[route[b]*dim + row] = y;
        }
    }
}

// Select top-16 including bias. Preserve the original denominator, then
// drop nonlocal contributions. No host router packet or CPU expert pointers.
__global__ void hot_routes(const float* logits, const float* bias, const ExpertView* views,
                           Job* jobs, float* gains) {
    __shared__ float scores[experts], prob[routes];
    int e = threadIdx.x, b = blockIdx.x;
    float p = sigmoid(logits[b*experts+e]), score = p+bias[e];
    scores[e] = isfinite(score) ? score : -INFINITY;
    __syncthreads();
    int rank = screen_route(scores,e,b,views,jobs);
    if (rank < routes) prob[rank] = isfinite(p) ? p : 0.f;
    __syncthreads();
    if (e < routes) {
        float total = 0;
        for (float v : prob) total += v;
        gains[b*routes+e] = (prob[e]/(total+1.e-20f))*3.998f;
    }
}

__device__ inline void reduce_routes(MoE p, int i, unsigned active) {
    int token = i / dim;
    float acc = 0;
    #pragma unroll
    for (int rank = 0; rank < routes; ++rank) {
        int r = token*routes + rank;
        if (active & (1u << rank))
            acc = fmaf(p.gains[r], p.part[r*dim+i%dim], acc);
    }
    p.out[i] = acc;
}

__global__ void combine(MoE p) {
    reduce_routes(p,blockIdx.x*threads+threadIdx.x,~0u);
}

// A host plan has at most 8 x 16 routes. Pass membership by value, not
// through a second DMA. Absent ranks never read stale peer scratch.
static_assert(routes == 16 && max_batch <= 8 && dim%threads == 0);
__global__ void combine_local(MoE p, uint64_t lo, uint64_t hi) {
    int i = blockIdx.x*threads+threadIdx.x, token = blockIdx.x/(dim/threads);
    uint64_t bits = token < 4 ? lo : hi;
    reduce_routes(p,i,unsigned(bits >> (routes*(token%4))));
}

template<bool Down, bool Packed = false>
void pass(const Plan& host, MoE p, hipStream_t stream) {
    for (int b = 0; b < 4; ++b) {
        int start = host.offsets[b], count = host.offsets[b+1] - start;
        if (!count) continue;
        dim3 grid(dim*lanes/threads, count);
        switch (b) {
            case 0: project<1,Down,Packed><<<grid,threads,0,stream>>>(p,start); break;
            case 1: project<2,Down,Packed><<<grid,threads,0,stream>>>(p,start); break;
            case 2: project<4,Down,Packed><<<grid,threads,0,stream>>>(p,start); break;
            case 3: project<8,Down,Packed><<<grid,threads,0,stream>>>(p,start); break;
        }
    }
}

__global__ void add(const float* peer, float* out) {
    int i = blockIdx.x*threads+threadIdx.x;
    out[i] += peer[i];
}
} // namespace

void gpu_hot(const float* logits, const float* bias, Job* jobs, float* gains,
             MoE p, int batch, hipStream_t stream) {
    p.jobs = jobs;
    p.gains = gains;
    hot_routes<<<batch,experts,0,stream>>>(logits,bias,p.views,jobs,gains);
    auto rc = hipMemsetAsync(p.part,0,batch*routes*dim*sizeof(float),stream);
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    dim3 grid(dim*lanes/threads,batch*routes);
    project<1,false><<<grid,threads,0,stream>>>(p,0);
    project<1,true><<<grid,threads,0,stream>>>(p,0);
    combine<<<batch*dim/threads,threads,0,stream>>>(p);
}

// Flat expert-major 8-route tiles. Keep route indices global: a cold
// weight slot can be reused immediately after its two projections finish.
void gpu_tiles(MoE p, int count, hipStream_t stream) {
    if (!count) return;
    dim3 grid(dim*lanes/threads,count);
    project<8,false><<<grid,threads,0,stream>>>(p,0);
    project<8,true><<<grid,threads,0,stream>>>(p,0);
}

void gpu_reduce(MoE p, int batch, hipStream_t stream) {
    combine<<<batch*dim/threads,threads,0,stream>>>(p);
}

void add_shard(const float* peer, float* out, int batch, hipStream_t stream) {
    add<<<batch*dim/threads,threads,0,stream>>>(peer,out);
}

void gpu_moe(const Plan& host, MoE p, hipStream_t stream) {
    if (host.partial && p.rounded) {
        size_t bytes = sizeof(float)*host.batch*routes*dim;
        hipError_t rc = hipMemsetAsync(p.mid,0,bytes,stream);
        if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    }
    if (p.rounded) {
        fp8_tokens(p.x, p.rounded, host.batch, stream);
        p.x = p.rounded;
    }
    static const bool a16 = [] {
        const char* v = std::getenv("HY4_W4A16");
        return v && v[0]=='1' && !v[1];
    }();
    if (a16 && p.views && !p.rounded && host.batch >= 3) {
        // The gate consumes the packed latent before down reuses part.
        pack_latent<<<host.batch*dim/threads,threads,0,stream>>>(p.x,reinterpret_cast<_Float16*>(p.part));
        pass<false,true>(host,p,stream);
        pass<true,true>(host,p,stream);
    } else {
        pass<false>(host,p,stream);
        if (p.rounded) fp8_tokens(p.mid,p.mid,host.batch*routes,stream);
        pass<true>(host,p,stream);
    }
    if (host.partial) {
        uint64_t mask[2]{};
        for (const Job& job : host.jobs)
            for (int b = 0; b < job.count; ++b) {
                int r = job.route[b];
                mask[r/64] |= uint64_t(1) << (r%64);
            }
        combine_local<<<host.batch*dim/threads,threads,0,stream>>>(p,mask[0],mask[1]);
    } else combine<<<host.batch*dim/threads,threads,0,stream>>>(p);
}
} // namespace hy4
