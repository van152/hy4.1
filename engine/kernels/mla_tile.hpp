#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Physical order of the BF16 kv_b projection, not the sequence KV cache.
// Every 16 x 512 panel is permuted independently; one WMMA wave reads
// consecutive vectors of 8 BF16 values. All indexing below is in elements.
namespace hy4::mla_layout {
constexpr int rows = 16, cols = 512, key_rows = 192, head_rows = 448;
constexpr size_t panel_bytes = rows*cols*sizeof(uint16_t);

#if defined(__HIP__)
#define HY4_TILE_HD __host__ __device__
#else
#define HY4_TILE_HD
#endif
// row is relative to the K or V submatrix, never to another head.
HY4_TILE_HD constexpr int key(int row, int col) {
    return (row/16*32+col/16)*256 + (row/8%2)*128 + col%16*8 + row%8;
}
HY4_TILE_HD constexpr int value(int row, int col) {
    return (row/16*32+col/16)*256 + (col/8%2)*128 + row%16*8 + col%8;
}
#undef HY4_TILE_HD

// The reader owns this staging slot until publication. Source may have
// a page prefix; writing at or before it cannot overwrite a later panel.
inline void pack(const std::byte* src, std::byte* dst, size_t start, size_t bytes) {
    if (start%panel_bytes || bytes%panel_bytes)
        throw std::invalid_argument("unaligned MLA tile range");
    alignas(64) std::byte tmp[panel_bytes];
    for (size_t pos = 0; pos < bytes; pos += panel_bytes) {
        const bool is_key = ((start+pos)/panel_bytes)%(head_rows/rows) < key_rows/rows;
        auto in = src+pos;
        if (is_key) {
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    std::memcpy(tmp+2*key(r,c),in+2*(r*cols+c),2);
        } else {
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; c += 8)
                    std::memcpy(tmp+2*value(r,c),in+2*(r*cols+c),16);
        }
        std::memcpy(dst+pos,tmp,panel_bytes);
    }
}
} // namespace hy4::mla_layout
