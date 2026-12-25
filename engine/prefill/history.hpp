#pragma once
#include <algorithm>

namespace hy4::prefill {
constexpr int window = 512;

// A chronological suffix of the sequence ending at 'end', possibly wrapped.
// Offsets are rows, not bytes. During commit only write surviving new keys.
struct Suffix {
    int rows, start, first;
    Suffix(int end, int available)
        : rows(std::min(window,available)), start((end-rows)%window),
          first(std::min(rows,window-start)) {}

    template<class F> void spans(F move) const {
        if (first) move(0,start,first);
        if (rows>first) move(first,0,rows-first);
    }
};

// Copy absolute [start,start+n) between differently sized rings, including
// simultaneous wraps. Bulk prefill uses one scratch ring shared by all layers.
template<class F>
void copy_ring(int start, int n, int from, int to, F copy) {
    while (n > 0) {
        int a = start%from, b = start%to;
        int count = std::min({n,from-a,to-b});
        copy(a,b,count);
        start += count;
        n -= count;
    }
}

struct Groups {
    int first, carry, completed, tail;
    Groups(int pos, int k)
        : first(pos/4), carry(pos%4), completed((carry+k)/4), tail((carry+k)%4) {}
};

inline int query_tile(int pos, int left, bool sparse) {
    int n = std::min(32,left);
    return sparse && pos < 2048 ? std::min(n,2048-pos) : n;
}
} // namespace hy4::prefill
