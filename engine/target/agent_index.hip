#include "../kernels/device.hpp"
#include "ops.hpp"

namespace hy4::target {
namespace {
// A wave still owns one row. These dot products have different input
// widths, but exactly the same lane and FMA order as project<K>.
template<int K>
__global__ void index_three(IndexPacket p) {
    const int lane = threadIdx.x%32;
    int row = blockIdx.x*4+threadIdx.x/32;
    int n, d;
    BF w;
    const float* x;
    float* y;
    if (row < 2048) {
        n = 2048; d = 1024; w = p.query; x = p.qa; y = p.q;
    } else if (row < 2048+128) {
        row -= 2048;
        n = 128; d = width; w = p.token; x = p.mix; y = p.keys+(p.pos%4)*128;
    } else {
        row -= 2048+128;
        n = 16; d = width; w = p.head; x = p.mix; y = p.factors;
    }
    float acc[K]{};
    auto words = reinterpret_cast<const uint2*>(w+row*d);
    #pragma clang loop unroll_count(K <= 5 ? 4 : K == 8 ? 1 : 2)
    for (int i = lane; i < d/4; i += 32) {
        const uint2 v = words[i];
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            auto a = reinterpret_cast<const float4*>(x+j*d)[i];
            acc[j] = bf_dot4(v,a,acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        float v = sum<32>(acc[j]);
        if (!lane) y[j*n+row] = v;
    }
}

__device__ __forceinline__ void rotary_lane(float* pair, const float* rot, int t) {
    float a = pair[0], b = pair[1];
    pair[0] = a*rot[t]-b*rot[t+32];
    pair[1] = b*rot[t]+a*rot[t+32];
}

// The low 512 KV channels and rotary tail are disjoint. Each of the
// sixteen Q8 blocks keeps pack_block() rounding and scale checks.
__global__ void dsa_rows(float* q, float* kv, Q8Row* dst, const float* angles) {
    int b = blockIdx.y, h = blockIdx.x, t = threadIdx.x;
    auto rot = angles+b*64;
    if (h < 32) {
        rotary_lane(q+(b*32+h)*256+192+2*t,rot,t);
        return;
    }
    auto src = kv+b*576;
    auto& row = dst[b];
    if (h == 32) {
        rotary_lane(src+512+2*t,rot,t);
        #pragma unroll
        for (int i = 2*t; i < 2*t+2; ++i) {
            float v = src[512+i];
            uint16_t a = kv_bf(v);
            if (!isfinite(v) || !isfinite(kv_float(a))) __builtin_trap();
            row.rope[i] = a;
        }
        return;
    }
    auto& block = row.block[h-33];
    float v = src[(h-33)*32+t];
    if (!isfinite(v)) __builtin_trap();
    float z = kv_float(kv_bf(v));
    float peak = max32(fabsf(z));
    float scale = peak/127.f;
    _Float16 d = _Float16(scale);
    if (!isfinite(float(d)) || (peak && !float(d))) __builtin_trap();
    if (!t) block.d = d;
    float inv = peak ? 1.f/scale : 0.f;
    block.q[t] = int8_t(roundf(z*inv));
}

__global__ void index_publish(IndexPacket p, int k) {
    int b = blockIdx.x, t = threadIdx.x, carry = p.pos%4;
    if (b >= k) {
        int j = (b-k)*8+t/32;
        rotary_lane(p.q+j*128+64+2*(t%32),p.angles+j/16*64,t%32);
        return;
    }
    float* v = p.keys+(carry+b)*128;
    float x = t < 128 ? v[t] : 0.f;
    float inv = rsqrtf(sum256(fmaf(x,x,0.f))/128+1.e-5f);
    if (t < 128) {
        float y = (x*inv)*bf(p.norm[t]);
        v[t] = y;
        p.recent[((p.pos+b)%p.capacity)*128+t] = y;
    } else if (!b) {
        // k+carry <= capacity, so writes to the rotating tail cannot
        // alias these preceding unsealed positions, even across a wrap.
        for (int i = 0; i < carry; ++i)
            p.keys[i*128+t-128] = p.recent[((p.pos-carry+i)%p.capacity)*128+t-128];
    }
}

template<int K> void index_launch(IndexPacket p, Stream s) {
    index_three<K><<<(2048+128+16)/4,128,0,s>>>(p);
}
} // namespace

void dsa_store(float* q, float* kv, Q8Row* dest, const float* angles, int k, Stream s) {
    if (k < 1 || k > max_batch) throw std::invalid_argument("DSA store shape");
    dsa_rows<<<dim3(32+1+16,k),32,0,s>>>(q,kv,dest,angles);
}

void project_index(IndexPacket p, int k, Stream s) {
    if (k < 1 || k > max_batch || p.pos < 0 || p.capacity < k+p.pos%4)
        throw std::invalid_argument("DSA index shape");
    using Launch = decltype(&index_launch<1>);
    static constexpr Launch launch[] = {index_launch<1>,index_launch<2>,index_launch<3>,index_launch<4>,
                                        index_launch<5>,index_launch<6>,index_launch<7>,index_launch<8>};
    static_assert(sizeof(launch)/sizeof(launch[0]) == max_batch);
    launch[k-1](p,s);
    index_publish<<<3*k,256,0,s>>>(p,k);
}

} // namespace hy4::target
