// Borrow idle Radeon VII time to compute a few high-fanout CPU projections.
// No resident conversion or half-rounded dot: match moe_q_avx2.cpp exactly.
#include <hip/hip_runtime.h>
#include "dispatch.hpp"
#include <hip/hip_fp16.h>

namespace hy4::prefill {
namespace {
__device__ inline float fp16(const uint8_t* p) {
    return __half2float(__ushort_as_half(uint16_t(p[0] | (p[1]<<8))));
}

// One lane owns the same column in all eight 32-channel groups of a block.
template<GQuant T>
__device__ __forceinline__ void expand(const uint8_t* p, int lane, float (&w)[8]) {
    if constexpr (T == GQuant::Q2_K) {
        float d = fp16(p+80), m = -fp16(p+82);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned s = p[2*j+lane/16];
            int code = (p[16+32*(j/4)+lane]>>(2*(j%4)))&3;
            w[j] = fmaf(float(code),d*float(s&15),m*float(s>>4));
        }
    } else if constexpr (T == GQuant::Q3_K) {
        float d = fp16(p+108);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int id = 2*j+lane/16;
            int low = (p[96+id%8]>>(4*(id/8)))&15;
            int high = (p[104+id%4]>>(2*(id/4)))&3;
            int bits = (p[32+32*(j/4)+lane]>>(2*(j%4)))&3;
            int code = bits-((p[lane]&(1<<j)) ? 0 : 4);
            w[j] = float(code)*(d*float(low+16*high-32));
        }
    } else {
        static_assert(T == GQuant::IQ4_XS);
        float d = fp16(p);
        unsigned high = p[2] | (unsigned(p[3])<<8);
        constexpr int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int low = (p[4+j/2]>>(4*(j%2)))&15;
            int scale = low+16*int((high>>(2*j))&3)-32;
            int code = (p[8+j*16+lane%16]>>(4*(lane/16)))&15;
            w[j] = float(lut[code])*(d*float(scale));
        }
    }
}

// Pair the four AVX2 stripes before reducing the eight lanes of hsum().
__device__ __forceinline__ float reduce_host(float s) {
    s += __shfl_down(s,8,32);
    s += __shfl_down(s,16,32);
    s += __shfl_down(s,4,32);
    s += __shfl_down(s,2,32);
    s += __shfl_down(s,1,32);
    return s;
}

template<GQuant T>
__global__ __launch_bounds__(128) void gate_pairs(const uint8_t* raw, const Job* jobs,
                                                const float* x, float* result) {
    constexpr int bytes = gq_block_bytes(T), size = gq_tensor_bytes(T);
    static_assert(max_batch == 8 && dim == gq_cols && dim%8 == 0);
    const int lane = threadIdx.x%32, idx = blockIdx.y;
    const int first = blockIdx.x*8+threadIdx.x/32*2;
    const Job& job = jobs[idx];
    int start[max_batch];
    #pragma unroll
    for (int b = 0; b < max_batch; ++b)
        start[b] = job.route[min(b,job.count-1)]/routes*dim;
    float acc[4][max_batch]{};
    #pragma clang loop unroll(disable)
    for (int a = 0; a < gq_blocks_per_row; ++a) {
        float w[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto panel = raw+(2*job.expert+r%2)*size;
            expand<T>(panel+((first+r/2)*gq_blocks_per_row+a)*bytes,lane,w[r]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int b = 0; b < max_batch; ++b) {
                float v = x[start[b]+a*gq_block+i*32+lane];
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[r][b] = fmaf(w[r][i],v,acc[r][b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < max_batch; ++b) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = reduce_host(acc[r][b]);
            if (!lane && b < job.count)
                result[((idx*max_batch+b)*2+r%2)*dim+first+r/2] = v;
        }
    }
}
} // namespace

void host_gate(GQuant type, const uint8_t* raw, const Job* jobs, const float* x,
               float* result, int count, Stream s) {
    if (count < 1 || count > GatePlan::max_jobs) throw std::invalid_argument("host gate jobs");
    dim3 grid(dim/8,count);
    switch (type) {
    case GQuant::Q2_K: gate_pairs<GQuant::Q2_K><<<grid,128,0,s>>>(raw,jobs,x,result); break;
    case GQuant::Q3_K: gate_pairs<GQuant::Q3_K><<<grid,128,0,s>>>(raw,jobs,x,result); break;
    case GQuant::IQ4_XS: gate_pairs<GQuant::IQ4_XS><<<grid,128,0,s>>>(raw,jobs,x,result); break;
    default: throw std::invalid_argument("unsupported host gate format");
    }
    HY4_HIP(hipGetLastError());
}
} // namespace hy4::prefill
