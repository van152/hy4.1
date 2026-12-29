#pragma once
#include "device.hpp"

namespace hy4::z0 {
// Wave32 owns 512 weights. One 128-bit low-byte load and a 64-bit
// sideband per lane. Only the sentinel fetches a second raw half.
// Keep each lane as four byte-plane pairs until its quartet is consumed.
// Even escaped lanes use the same permute in the hot FMA loop.
struct Fragment {
    unsigned lo[4], hi[4];
    __device__ __forceinline__ float value(int i) const {
        return __uint_as_float(__builtin_amdgcn_perm(hi[i/4],lo[i/4],
            0x04000c0cu+(i%4)*0x01010000u));
    }
};

template<bool KV>
__device__ __forceinline__ Fragment load(const uint16_t* ptr, int tile, int lane) {
    auto base = ptr+tile*384;
    auto f = reinterpret_cast<const uint4*>(base)[lane];
    auto hi = reinterpret_cast<const uint2*>(base+256)[lane];
    Fragment v{{f.x,f.y,f.z,f.w},{}};
    if (__builtin_expect(hi.y == ~0u,0)) {
        auto g = reinterpret_cast<const uint4*>(ptr)[hi.x];
        unsigned raw[] = {f.x,f.y,f.z,f.w,g.x,g.y,g.z,g.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v.lo[i] = __builtin_amdgcn_perm(raw[2*i+1],raw[2*i],0x06040200u);
            v.hi[i] = __builtin_amdgcn_perm(raw[2*i+1],raw[2*i],0x07050301u);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned h = i < 2 ? hi.x : hi.y;
            if (i&1) h = h>>4 | h<<28;
            v.hi[i] = (h & 0x87878787u) + (KV ? 0x37373737u : 0x36363636u);
        }
    }
    return v;
}

template<bool KV>
__device__ __forceinline__ void unpack(const uint16_t* ptr, int tile, int lane,
                                       float (&out)[16]) {
    auto v = load<KV>(ptr,tile,lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = v.value(i);
}
} // namespace hy4::z0
