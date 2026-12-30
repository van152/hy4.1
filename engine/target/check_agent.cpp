#include "decode.hpp"
#include "layout.hpp"
#include <cassert>

using namespace hy4::target;

int main() {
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
