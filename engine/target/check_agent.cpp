#include "decode.hpp"
#include "layout.hpp"
#include "../kernels/mla_tile.hpp"
#include <cassert>
#include <random>

using namespace hy4::target;

// Deliberately cross a head boundary and a 4 MiB reader boundary, with
// a nonzero prefix in the staging slot. Compare every bit, including K/V.
static void check_tiles() {
    using namespace hy4::mla_layout;
    constexpr size_t bytes = 10*head_rows*cols*sizeof(uint16_t);
    constexpr size_t split = 4*1024*1024, skip = 74;
    std::vector<std::byte> raw(bytes), packed(bytes+skip);
    std::mt19937 rng(85);
    for (auto& b : raw) b = std::byte(rng() & 255);
    std::memcpy(packed.data()+skip,raw.data(),bytes);
    pack(packed.data()+skip,packed.data(),0,split);
    pack(packed.data()+skip+split,packed.data()+split,split,bytes-split);
    for (int h = 0; h < 10; ++h) for (int r = 0; r < head_rows; ++r) {
        int base = h*head_rows*cols;
        for (int c = 0; c < cols; ++c) {
            int idx = r < key_rows ? key(r,c) : key_rows*cols+value(r-key_rows,c);
            assert(idx >= 0 && idx < head_rows*cols);
            assert(!std::memcmp(packed.data()+2*(base+idx),raw.data()+2*(base+r*cols+c),2));
        }
    }
    try { pack(raw.data(),packed.data(),1,panel_bytes); assert(false); }
    catch (const std::invalid_argument&) {}
}

int main() {
    check_tiles();
    static_assert(Layout::anchor_bytes == 30*512*1152);
    static_assert(Layout::anchor_cut(2047) == 0);
    static_assert(Layout::anchor_cut(3303) == 3236);
    static_assert(Layout::fallback(3232,4096,3236) == 0);
    static_assert(Layout::fallback(3236,4096,3236) == 3236);
    static_assert(Layout::fallback(4200,4096,3236) == 4096);
    static_assert(Layout::fallback(3236,2048,3236) == 3236);

    int tokens[] = {42,120030,13};
    DecodePolicy p;
    p.tail = .42f;
    p.committed(tokens,3);
    assert(p.tail == .42f); // non-Agent policies never switch
    p.agent = p.agent_heat = true;
    p.committed(tokens,1);
    assert(p.agent_heat && p.tail == .42f); // marker beyond accepted span
    p.committed(tokens+1,2);
    assert(!p.agent_heat && p.tail == .32f && p.unrestricted == 12 && p.reuse == 0);
}
