#include "engram.hpp"
#include "ops.hpp"

#include <cstring>

namespace hy4::runtime {
namespace {
using namespace ops;
constexpr int embed = 1536;
constexpr float eps32 = 0x1p-23f, eps16 = 0x1p-7f;

struct Norms {
    const BF *lookup[heads], *key[4], *query[4], *scale[4], *pre;
};

__global__ void lookup_norm(const BF* x, Norms norm, BF* out) {
    int offset = blockIdx.x*96, d = threadIdx.x;
    float inv = inv_rms(x+offset,96,eps32);
    if (d < 96)
        out[offset+d] = bf(fp(x[offset+d])*inv*fp(norm.lookup[blockIdx.x%heads][d]));
}

// All four keys and the value share [n,1536] input. Keep the lane-wise
// dot and wave_sum order of dense_mm, but issue just one grid per layer.
struct Projections {
    Linear matrix[5];
};
template<int Rows>
__global__ __launch_bounds__(128) void project_kv(Projections p, const BF* x, BF* kv, int n) {
    int c = blockIdx.y, row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    auto a = p.matrix[c];
    const auto* w = static_cast<const BF*>(a.weight)+row*embed;
    float sum[Rows]{};
    #pragma unroll 4
    for (int j = lane; j < embed; j += 32) {
        float v = fp(w[j]);
        #pragma unroll
        for (int m = 0; m < Rows; ++m)
            if (m < n) sum[m] += v*fp(x[m*embed+j]);
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        if (m >= n) break;
        float s = wave_sum(sum[m]);
        if (!lane) kv[(m*5+c)*width+row] = bf(s+fp(a.bias[row]));
    }
}

// Native BF16 Engram (no table FP8 QDQ). Keep every BF16 rounding point
// of SGLang fcde9ef's hy4_flash_engram combine kernel, including the dot.
__global__ void combine(const BF* kv, Norms norm, BF* hidden, unsigned live) {
    int token = blockIdx.x/4, c = blockIdx.x%4;
    if (!(live & (1u<<token))) return;
    auto k = kv + (token*5+c)*width;
    auto v = kv + (token*5+4)*width;
    auto h = hidden + blockIdx.x*width;
    float ik = inv_rms(k,width,eps16);
    float iq = inv_rms(h,width,eps16);
    float iv = inv_rms(v,width,eps32);
    float dot = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        float kn = round_bf(fp(k[d])*ik*fp(norm.key[c][d]));
        float qn = round_bf(fp(h[d])*iq*fp(norm.query[c][d]));
        dot += round_bf(kn*qn);
    }
    float s = round_bf(round_bf(reduce(dot))*0.0180421959121758f); // 1/sqrt(3072)
    float root = round_bf(sqrtf(round_bf(fmaxf(fabsf(s),1.e-6f))));
    float gate = round_bf(sigmoid(s > 0 ? root : s < 0 ? -root : 0.f));
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        float signal = fp(norm.pre[d])*fp(v[d])*iv;
        float delta = round_bf((gate+fp(norm.scale[c][d]))*signal);
        h[d] = bf(fp(h[d])+delta);
    }
}
}  // namespace

struct EngramProjection::Impl {
    struct Layer {
        Norms norm;
        Projections proj;
        Row* staging = nullptr;
        hipEvent_t copied = nullptr;
        ~Layer() {
            if (copied) {
                (void)hipEventSynchronize(copied);
                (void)hipEventDestroy(copied);
            }
            if (staging) (void)hipHostFree(staging);
        }
    };
    std::map<int,Layer> layers;
    DeviceBuffer<BF> raw{block*embed}, x{block*embed}, kv{block*5*width};

    explicit Impl(Weights& w) {
        for (int l : engram_layers) {
            auto& a = layers[l];
            auto p = "model.layers."+std::to_string(l)+".engram_layer.";
            for (size_t i = 0; i < heads; ++i)
                a.norm.lookup[i] = w.bf(p+"lookup_per_head_norms."+std::to_string(i)+".weight",96);
            for (int c = 0; c < 4; ++c) {
                auto i = std::to_string(c);
                a.proj.matrix[c] = dense(w,p+"key_projs."+i,width,embed,true);
                a.norm.key[c] = w.bf(p+"norm_key."+i+".weight",width);
                a.norm.query[c] = w.bf(p+"norm_query."+i+".weight",width);
                a.norm.scale[c] = w.bf(p+"unified_per_hc_scales."+i,width);
            }
            a.proj.matrix[4] = dense(w,p+"value_proj",width,embed,true);
            a.norm.pre = w.bf(p+"unified_pre_gamma",width);
            HY4_HIP(hipHostMalloc(reinterpret_cast<void**>(&a.staging),block*heads*sizeof(Row)));
            HY4_HIP(hipEventCreateWithFlags(&a.copied,hipEventDisableTiming));
        }
    }
};

EngramProjection::EngramProjection(Weights& w) : impl_(std::make_unique<Impl>(w)) {}
EngramProjection::~EngramProjection() = default;

void EngramProjection::apply(const Rows& rows, BF* hidden, hipStream_t stream) {
    auto& a = impl_->layers.at(rows.layer);
    int n = rows.n;
    if (n <= 0 || n > block || !hidden) throw std::invalid_argument("Engram activation");
    if (!rows.live) return;
    const size_t bytes = n*heads*sizeof(Row);
    HY4_HIP(hipEventSynchronize(a.copied));
    std::memcpy(a.staging,rows.data.data(),bytes);
    HY4_HIP(hipMemcpyAsync(impl_->raw.ptr,a.staging,bytes,hipMemcpyHostToDevice,stream));
    HY4_HIP(hipEventRecord(a.copied,stream));
    lookup_norm<<<n*heads,128,0,stream>>>(impl_->raw.ptr,a.norm,impl_->x.ptr);
    dim3 grid(width/4,5);
    if (n == 1) project_kv<1><<<grid,128,0,stream>>>(a.proj,impl_->x.ptr,impl_->kv.ptr,n);
    else project_kv<block><<<grid,128,0,stream>>>(a.proj,impl_->x.ptr,impl_->kv.ptr,n);
    combine<<<n*4,256,0,stream>>>(impl_->kv.ptr,a.norm,hidden,rows.live);
    HY4_HIP(hipGetLastError());
}

}  // namespace hy4::runtime
