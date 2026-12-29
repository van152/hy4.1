#pragma once
#include "device.hpp"

namespace hy4::z0 {
// Wave32 owns 512 weights. One 128-bit low-byte load and a 64-bit
// sideband per lane. Only the sentinel fetches a second raw half.
template<bool KV>
__device__ __forceinline__ void unpack(const uint16_t* ptr, int tile, int lane,
                                       float (&out)[16]) {
    auto base = ptr+tile*384;
    auto f = reinterpret_cast<const uint4*>(base)[lane];
    auto hi = reinterpret_cast<const uint2*>(base+256)[lane];
    if (__builtin_expect(hi.y == ~0u,0)) {
        auto g = reinterpret_cast<const uint4*>(ptr)[hi.x];
        unsigned raw[] = {f.x,f.y,f.z,f.w,g.x,g.y,g.z,g.w};
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = bf(raw[i/2]>>(i%2*16));
        return;
    }
    unsigned lo[] = {f.x,f.y,f.z,f.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned h = i < 2 ? hi.x : hi.y;
        if (i&1) h = h>>4 | h<<28;
        h = (h & 0x87878787u) + (KV ? 0x37373737u : 0x36363636u);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            out[i*4+j] = __uint_as_float(__builtin_amdgcn_perm(h,lo[i],0x04000c0cu+j*0x01010000u));
    }
}
} // namespace hy4::z0
