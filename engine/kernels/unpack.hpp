#pragma once
#include "packed.hpp"

namespace hy4 {
struct FP6Tile {
    using Pair = int __attribute__((ext_vector_type(2)));
    using Quad = unsigned __attribute__((ext_vector_type(4)));

    // A wave covers 16 rows x 128 channels. Each lane reads two adjacent
    // 16-byte low fragments (one per half tile) and one high fragment.
    Quad low[2], high;
    unsigned meta;

    __device__ FP6Tile(const uint8_t* base, int tile, int lane) {
        auto data = base+tile*(16*fp6_bytes);
        low[0] = reinterpret_cast<const Quad*>(data)[lane];
        low[1] = reinterpret_cast<const Quad*>(data)[lane+32];
        high = reinterpret_cast<const Quad*>(data+1024)[lane];
        meta = reinterpret_cast<const unsigned*>(data+1536)[lane%16];
    }

    // For m>=8 the E4M3 byte is simply m+8*(e+8). The first
    // eight magnitudes instead use a register LUT (one byte permute).
    // b=0 indicates already rounded literal magnitudes for tiny groups.
    __device__ static unsigned aligned(unsigned x, unsigned h, unsigned b) {
        unsigned lo = b >= 24 ? b*0x01010100u-0x04081000u :
                      b == 16 ? 0x0c080400u : b ? 0x06040200u : 0x03020100u;
        unsigned hi = b ? b*0x01010101u+0x06040200u : 0x07060504u;
        unsigned m = x&0x07070707;
        unsigned small = __builtin_amdgcn_perm(hi,lo,m);
        unsigned large = (m | (h<<3))+b*0x01010101u;
        unsigned mask = (((h+0x03030303u)>>2)&0x01010101u)*255;
        return ((x&0x08080808)<<4) | ((large&mask) | (small&~mask));
    }

    __device__ Pair get(int j) const {
        unsigned l = low[j/4][j%4];
        Pair p;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned x = (l>>(4*i))&0x0f0f0f0f;
            unsigned h = (high[j/2]>>((j%2)*4+i*2))&0x03030303;
            p[i] = aligned(x,h,(meta>>(j/2*8))&255);
        }
        return p;
    }
};
} // namespace hy4
