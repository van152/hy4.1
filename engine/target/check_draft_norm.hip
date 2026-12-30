// Compare the production draft path with the old two-pass embedding read.
// No checkpoint or target link required.
#include "../runtime/draft_lc.hpp"
#include <cstdio>
#include <random>
#include <vector>

using namespace hy4;
using namespace hy4::runtime;
using namespace hy4::runtime::ops;

namespace {
__global__ void reference_pack(const BF* h, const BF* embedding, const BF* gamma,
                        int anchor, DraftResult* result, int slot, _Float16* q, float* scale,
                        const BeamPath* parents) {
    // Last lane tracks greedy even when the beam has pruned its prefix.
    int id = !slot ? anchor : blockIdx.x+1 == gridDim.x ? result->proposals.ids[slot-1]
                                                        : parents[blockIdx.x].ids[slot-1];
    const auto* e = embedding+id*width;
    float inv = inv_rms(e,width,1.e-5f);
    __shared__ BF input[2*width];
    #pragma unroll
    for (int j = 0; j < width; j += 256) {
        int d = j+threadIdx.x;
        input[d] = h[d];
        input[width+d] = bf(fp(e[d])*inv*fp(gamma[d]));
    }
    // pack_token reads the same stride and lane that wrote each entry.
    pack_token<2*width,256>(input,q,scale,&result->invalid);
}

template<int N, bool Fast>
__global__ void normalize_row(const BF* x, const BF* gamma, BF* out, const float* tap) {
    if constexpr (Fast) {
        draft_norm<N>(x,gamma,out,tap);
    } else {
        if (tap) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) out[i] = bf(tap[i]);
            x = out;
        }
        float inv = inv_rms(x,N,1.e-5f);
        for (int i = threadIdx.x; i < N; i += blockDim.x) out[i] = bf(fp(x[i])*inv*fp(gamma[i]));
    }
}

template<int N>
int check_rows(const BF* bank, const BF* gamma, const float* tap) {
    DeviceBuffer<BF> output(N);
    int checks = 0;
    for (int row = 0; row < 8; ++row) for (int mode : {0,1,2}) {
        auto run = [&](bool fast) {
            auto x = bank+row*width;
            auto live = mode == 2 ? tap+row*width : nullptr;
            if (mode == 1) {
                HY4_HIP(hipMemcpy(output.ptr,x,N*sizeof(BF),hipMemcpyDefault));
                x = output.ptr; // in-place Q/K norm
            } else HY4_HIP(hipMemset(output.ptr,0xff,N*sizeof(BF)));
            if (fast) normalize_row<N,true><<<1,256>>>(x,gamma,output.ptr,live);
            else normalize_row<N,false><<<1,256>>>(x,gamma,output.ptr,live);
            HY4_HIP(hipGetLastError());
            std::vector<BF> result(N);
            HY4_HIP(hipMemcpy(result.data(),output.ptr,N*sizeof(BF),hipMemcpyDeviceToHost));
            return result;
        };
        auto reference = run(false);
        if (reference != run(true)) throw std::runtime_error("draft norm mismatch");
        ++checks;
    }
    return checks;
}
} // namespace

int main() try {
    HY4_HIP(hipSetDevice(0));
    constexpr int rows = 64, size = rows*width;
    std::mt19937 rng(1296);
    std::vector<float> input(size);
    BF *data, *mapped;
    HY4_HIP(hipHostMalloc(&data,size*sizeof(BF),hipHostMallocPortable));
    HY4_HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped),data,0));
    for (int i = 0; i < size; ++i) {
        input[i] = i < width ? 0.f : float(int(rng()%65537)-32768)/8192.f;
        data[i] = kv_bf(input[i]);
    }
    DeviceBuffer<BF> local(size);
    DeviceBuffer<float> tap(size);
    HY4_HIP(hipMemcpy(local.ptr,data,size*sizeof(BF),hipMemcpyHostToDevice));
    HY4_HIP(hipMemcpy(tap.ptr,input.data(),size*sizeof(float),hipMemcpyHostToDevice));
    DeviceBuffer<DraftResult> state(1);
    DeviceBuffer<BeamPath> tree(4);
    BeamPath paths[4]{};
    DraftResult host{};
    for (int i = 0; i < queries; ++i) {
        host.proposals.ids[i] = rng()%rows;
        for (auto& t : paths) t.ids[i] = rng()%rows;
    }
    HY4_HIP(hipMemcpy(state.ptr,&host,sizeof(host),hipMemcpyHostToDevice));
    HY4_HIP(hipMemcpy(tree.ptr,paths,sizeof(paths),hipMemcpyHostToDevice));
    DeviceBuffer<_Float16> packed(12*width);
    DeviceBuffer<float> scale(6);
    int norms = 0, packs = 0;
    for (auto bank : {mapped,local.ptr}) {
        auto gamma = local.ptr+8*width;
        norms += check_rows<512>(bank,gamma,tap.ptr);
        norms += check_rows<1024>(bank,gamma,tap.ptr);
        norms += check_rows<width>(bank,gamma,tap.ptr);
        for (int m : {1,3,5}) for (int slot = 0; slot < queries; ++slot) {
            auto h = local.ptr+(slot+10)*width;
            int anchor = 17;
            auto run = [&](bool fast) {
                // Include one inactive row and all unused parent slots.
                HY4_HIP(hipMemset(packed.ptr,0xff,12*width*sizeof(_Float16)));
                HY4_HIP(hipMemset(scale.ptr,0xff,6*sizeof(float)));
                if (fast) pack_lc<<<m,256>>>(h,bank,gamma,anchor,state.ptr,slot,packed.ptr,scale.ptr,tree.ptr);
                else reference_pack<<<m,256>>>(h,bank,gamma,anchor,state.ptr,slot,packed.ptr,scale.ptr,tree.ptr);
                HY4_HIP(hipGetLastError());
                std::vector<uint32_t> bits(6*width+6);
                HY4_HIP(hipMemcpy(bits.data(),packed.ptr,12*width*sizeof(_Float16),hipMemcpyDeviceToHost));
                HY4_HIP(hipMemcpy(bits.data()+6*width,scale.ptr,6*sizeof(float),hipMemcpyDeviceToHost));
                return bits;
            };
            auto reference = run(false);
            if (reference != run(true)) throw std::runtime_error("LC packing mismatch");
            ++packs;
        }
    }
    HY4_HIP(hipMemcpy(&host,state.ptr,sizeof(host),hipMemcpyDeviceToHost));
    HY4_HIP(hipHostFree(data));
    if (host.invalid) throw std::runtime_error("invalid draft result");
    std::printf("DFly: %d norm and %d LC bitwise checks passed\n",norms,packs);
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
