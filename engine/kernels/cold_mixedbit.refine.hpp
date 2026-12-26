#pragma once
// Experimental, lossless enhancement of a calibrated HYCB v1 base.
// No original W4 codes are needed for the protected banks. For every
// low-bit group, condition the source nibble on the fitted code, store
// the minimum in each bucket and bit-pack deltas at the narrowest common
// width. The base alone still works with an unmodified v1 loader.
#include "cold_mixedbit.hpp"
#include <cstring>
#include <immintrin.h>

namespace hy4::cold::refine {
constexpr size_t block = 4096;
constexpr size_t slots = 41*experts;
constexpr size_t capacity = 4*1024*1024;
constexpr size_t align(size_t n) { return (n+block-1)/block*block; }
struct Entry {
    uint64_t offset;
    uint32_t bytes, crc, base, reserved;
};
struct alignas(block) Directory {
    char magic[8];
    uint32_t version, checksum;
    Entry entries[slots];
};
struct alignas(block) Record { uint8_t data[capacity]; };
static_assert(3*dim*(4+groups*(7+64))+8 < capacity);

__attribute__((target("sse4.2")))
inline uint32_t crc(const void* data, size_t n) {
    auto p = static_cast<const uint8_t*>(data);
    uint64_t c = 0xffffffff;
    for (; n >= 8; n -= 8,p += 8) {
        uint64_t w;
        std::memcpy(&w,p,8);
        c = _mm_crc32_u64(c,w);
    }
    while (n--) c = _mm_crc32_u8(c,*p++);
    return ~uint32_t(c);
}

inline void validate_directory(const Directory& dir, size_t bytes) {
    if (std::memcmp(dir.magic,"HY4REF01",8) || dir.version!=1 ||
        dir.checksum!=crc(dir.entries,sizeof(dir.entries)))
        throw std::runtime_error("HYR1 directory");
    std::vector<Entry> sorted(std::begin(dir.entries),std::end(dir.entries));
    std::sort(sorted.begin(),sorted.end(),[](auto a,auto b){return a.offset<b.offset;});
    size_t end = sizeof(dir);
    for (auto& e : sorted) {
        if (e.offset!=end || e.bytes<8 || e.bytes>capacity || e.reserved)
            throw std::runtime_error("HYR1 record layout");
        end += align(e.bytes);
    }
    if (end!=bytes) throw std::runtime_error("HYR1 file size");
}

inline unsigned load(const uint8_t* p, int bytes) {
    unsigned word = 0;
    std::memcpy(&word,p,bytes);
    return word;
}

// Row directory relative to each bank; group header = BF16, bits,
// eight 4-bit minima. Last vector load is protected by eight zero bytes.
inline size_t encode(const Expert& e, const View& v, Record& dst) {
    auto p = dst.data;
    for (int i : {0,1,3,4}) {
        auto& bank = v.banks[i];
        const int mult = i < 3 ? 2 : 1, b = i%3+2;
        auto start = p;
        p += 4*bank.rows*mult;
        for (int r = 0; r < bank.rows*mult; ++r) {
            uint32_t off = p-start;
            std::memcpy(start+4*r,&off,4);
            int id = load(bank.ids+2*(r/mult),2)+(r%mult)*dim;
            const auto words = i < 3 ? e.gu[id] : e.down[id];
            const auto scales = i < 3 ? e.gu_scale[id] : e.down_scale[id];
            for (int g = 0; g < groups; ++g) {
                const auto q = bank.codes+(r*groups+g)*16*b;
                unsigned lo[8]{15,15,15,15,15,15,15,15}, hi[8]{}, code[128], src[128];
                for (int t = 0; t < 16; ++t) {
                    unsigned x = load(q+t*b,b), y = words[g*16+t];
                    for (int j = 0; j < 8; ++j) {
                        unsigned k = x & ((1<<b)-1), c = y & 15;
                        code[8*t+j] = k;
                        src[8*t+j] = c;
                        lo[k] = std::min(lo[k],c);
                        hi[k] = std::max(hi[k],c);
                        x >>= b;
                        y >>= 4;
                    }
                }
                unsigned lut = 0, width = 0;
                for (int j = 0; j < 8; ++j) {
                    lut |= lo[j] << (4*j);
                    while (hi[j] >= lo[j]+(1u<<width)) ++width;
                }
                std::memcpy(p,scales+g,2);
                p[2] = width;
                std::memcpy(p+3,&lut,4);
                p += 7;
                for (int t = 0; t < 16 && width; ++t) {
                    unsigned word = 0;
                    for (int j = 0; j < 8; ++j) {
                        int k = t*8+j;
                        word |= (src[k]-lo[code[k]]) << (j*width);
                    }
                    std::memcpy(p,&word,width);
                    p += width;
                }
            }
        }
    }
    size_t n = p-dst.data+8;
    std::memset(p,0,align(n)-(n-8));
    return n;
}

using Streams = std::array<const uint8_t*,6>;

// Check every offset, width and source scale before the first vector load.
inline Streams validate(const View& v, const Record& record, size_t bytes) {
    if (bytes < 8 || bytes > capacity) throw std::invalid_argument("HYR1 length");
    Streams streams{};
    size_t at = 0, end = bytes-8;
    auto take = [&](size_t n) {
        if (n > end-at) throw std::invalid_argument("HYR1 stream length");
        auto ptr = record.data+at;
        at += n;
        return ptr;
    };
    for (int i : {0,1,3,4}) {
        int rows = v.banks[i].rows*(i < 3 ? 2 : 1);
        size_t start = at;
        auto table = streams[i] = take(4*rows);
        for (int r = 0; r < rows; ++r) {
            if (load(table+4*r,4)!=at-start) throw std::invalid_argument("HYR1 offset");
            for (int g = 0; g < groups; ++g) {
                auto h = take(7);
                if ((load(h,2)&0x7f80)==0x7f80 || h[2]>4)
                    throw std::invalid_argument("HYR1 scale/width");
                take(16*h[2]);
            }
        }
    }
    if (at!=end) throw std::invalid_argument("HYR1 trailing data");
    return streams;
}

// Benchmark-only seam. A null return is the unmodified resident v1 path.
const Streams* prepare(const std::vector<Job>& jobs, const View* views);
} // namespace hy4::cold::refine
