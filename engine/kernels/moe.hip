#include "device.hpp"

namespace hy4 {
namespace {
constexpr int lanes = 16;
constexpr int threads = 128;

template<int B, bool Down>
__global__ __launch_bounds__(threads) void project(MoE p, int first) {
    const Job& j = p.jobs[first + blockIdx.y];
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
            auto x = (Down ? p.mid + route[b]*dim : p.x + route[b]/routes*dim) + i*8;
            float t = 0, v = 0;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                t = fmaf(float(int((wa >> (4*n)) & 15)-8), x[n], t);
                if constexpr (!Down)
                    v = fmaf(float(int((wu >> (4*n)) & 15)-8), x[n], v);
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
        if (!lane && b < j.count) (Down ? p.part : p.mid)[route[b]*dim + row] = y;
    }
}

__global__ void combine(MoE p) {
    int i = blockIdx.x * threads + threadIdx.x;
    int token = i / dim;
    float acc = 0;
    #pragma unroll
    for (int rank = 0; rank < routes; ++rank) {
        int r = token*routes + rank;
        acc = fmaf(p.gains[r], p.part[r*dim+i%dim], acc);
    }
    p.out[i] = acc;
}

template<bool Down>
void pass(const Plan& host, MoE p, hipStream_t stream) {
    for (int b = 0; b < 4; ++b) {
        int start = host.offsets[b], count = host.offsets[b+1] - start;
        if (!count) continue;
        dim3 grid(dim*lanes/threads, count);
        switch (b) {
            case 0: project<1,Down><<<grid,threads,0,stream>>>(p,start); break;
            case 1: project<2,Down><<<grid,threads,0,stream>>>(p,start); break;
            case 2: project<4,Down><<<grid,threads,0,stream>>>(p,start); break;
            case 3: project<8,Down><<<grid,threads,0,stream>>>(p,start); break;
        }
    }
}

__global__ void add(const float* peer, float* out) {
    int i = blockIdx.x*threads+threadIdx.x;
    out[i] += peer[i];
}
} // namespace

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
    if (host.partial) {
        size_t bytes = sizeof(float)*host.batch*routes*dim;
        hipError_t rc = hipMemsetAsync(p.part,0,bytes,stream);
        if (rc == hipSuccess && p.rounded) rc = hipMemsetAsync(p.mid,0,bytes,stream);
        if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    }
    if (p.rounded) {
        fp8_tokens(p.x, p.rounded, host.batch, stream);
        p.x = p.rounded;
    }
    pass<false>(host, p, stream);
    if (p.rounded) fp8_tokens(p.mid, p.mid, host.batch*routes, stream);
    pass<true>(host, p, stream);
    combine<<<host.batch*dim/threads,threads,0,stream>>>(p);
}
} // namespace hy4
