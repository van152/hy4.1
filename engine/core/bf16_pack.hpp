#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace hy4::z0 {
// A 512-weight tile is a Wave32. Each lane owns the next 16 operands
// of its original FP32 reduction, not 16 consecutive checkpoint values.
enum class Order { linear, key, value };

template<Order O>
inline void encode(const uint16_t* src, uint16_t* dst, uint16_t*& extra,
                   uint16_t* limit, unsigned& offset) {
    constexpr int stride = O == Order::key ? 1 : O == Order::value ? 2 : 4;
    for (int lane = 0; lane < 32; ++lane) {
        uint16_t raw[16];
        uint8_t lo[16];
        uint32_t high[2]{};
        bool escape = false;
        for (int i = 0; i < 16; ++i) {
            int j = lane*stride + i%stride + i/stride*(O == Order::key ? 512 : 32*stride);
            uint16_t b = raw[i] = src[j];
            lo[i] = uint8_t(b);
            unsigned h = (b >> 8) - (O == Order::linear ? 0x36u : 0x37u);
            escape |= (h & ~0x87u) != 0;
            // Four high bytes in bits 7,2:0; the next four rotate by
            // four bits. Their signs wrap around the 32-bit word.
            int shift = i%4*8 + (i/4%2)*4;
            high[i/8] |= ((h&7)<<shift) | (((h>>7)&1)<<((shift+7)%32));
        }
        if (escape || high[1] == UINT32_MAX) {
            if (extra == limit) throw std::runtime_error("HY4_BF16_PACK=z0: exception area full");
            std::memcpy(lo,raw,16);
            high[0] = offset++;
            high[1] = UINT32_MAX;
            std::memcpy(extra,raw+8,16);
            extra += 8;
        }
        std::memcpy(dst+lane*8,lo,16);
        std::memcpy(dst+256+lane*4,high,8);
    }
}

// Called by a loader reader on its own pinned slot. Read a full stripe
// before overwriting it; K stripes run down 16 rows rather than across.
inline void pack(const std::byte* src, std::byte* dst, size_t bytes, bool kv,
                 size_t start, size_t tail, size_t capacity) {
    constexpr size_t stripe = 16*512;
    uint16_t block[stripe], exceptions[256*1024/2];
    if (capacity > sizeof(exceptions) || bytes%(2*stripe) || capacity%16)
        throw std::logic_error("Z0 chunk geometry");
    auto limit = exceptions+capacity/2;
    auto extra = exceptions;
    unsigned offset = tail/16;
    auto out = reinterpret_cast<uint16_t*>(dst);
    for (size_t i = 0; i < bytes; i += sizeof(block)) {
        std::memcpy(block,src+i,sizeof(block));
        bool key = kv && (start+i)/1024%448 < 192;
        for (int tile = 0; tile < 16; ++tile, out += 384) {
            if (key) encode<Order::key>(block+tile*32,out,extra,limit,offset);
            else if (kv) encode<Order::value>(block+tile*512,out,extra,limit,offset);
            else encode<Order::linear>(block+tile*512,out,extra,limit,offset);
        }
    }
    std::memcpy(out,exceptions,2*(extra-exceptions));
    std::memset(out+(extra-exceptions),0,capacity-2*(extra-exceptions));
}
} // namespace hy4::z0