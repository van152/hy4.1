#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace hy4::prefill {
constexpr int window = 512;

// A single-use ticket for an already gathered first Engram site. The
// caller owns prompt for one synchronous generation only. Never carry this
// ticket across a worker command, cancellation, or profile change.
struct PromptTile {
    const std::vector<int>* prompt = nullptr;
    const void* owner = nullptr;
    int start = -1;
    std::size_t unique = 0;

    // A site hashes at most two predecessor tokens and the current tile.
    bool matches(const std::vector<int>& history, int pos) const {
        if (!prompt || pos < 0 || std::size_t(pos) > history.size() || history.size() > prompt->size())
            return false;
        int from = std::max(0,pos-2);
        return std::equal(history.begin()+from,history.end(),prompt->begin()+from);
    }
    bool take(const void* consumer, int pos) {
        bool ready = owner == consumer && start == pos;
        owner = nullptr;
        start = -1;
        return ready;
    }
};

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
