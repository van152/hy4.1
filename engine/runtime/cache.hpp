#pragma once

#include "../core/tier_loader.hpp"

namespace hy4::runtime {

using BF = uint16_t;  // raw BF16
constexpr int width = 3072, vocab = 120832, pad = 120002;
constexpr int layers = 42, window = 512, block = 8, topk = 2048;
constexpr int kv_dim = 576, index_dim = 128, group = 4;
constexpr std::array<int, 5> shared_layers{25,29,33,37,41};
constexpr bool dsa(int l) { return l == 0 || l % 4 == 1; }

struct CacheBytes {
    size_t mla, index, tails, selections;
    size_t total() const { return mla + index + tails + selections; }
};
CacheBytes cache_bytes(int max_ctx);

// L1 keeps all hot weights (including DFly and Engram projections) on GPU0.
// These are ADDITIONAL allowances, not a second copy of the weights.
// Host reserve includes metadata, lookup maps, AIO buffers and OS slack.
struct RuntimeBudget {
    int max_ctx = 4096;
    std::array<size_t,2> workspace{384*MiB, 256*MiB};
    size_t draft_scratch = 32*MiB;
    size_t safety_per_gpu = 256*MiB;
    size_t host_reserve = 1536*MiB;
    Budget loader() const;
};

struct History {
    int prev = pad, prev2 = pad;
    void push(int token) { prev2 = prev; prev = token; }
};

// Reconstruct from the committed raw prefix, never a speculative hash.
inline History before(const int* ids, int end) {
    return {end > 0 ? ids[end-1] : pad, end > 1 ? ids[end-2] : pad};
}

// All positions are absolute, starting at zero. A block can wrap the ring
// but never aliases the committed window, even if the whole block is aborted.
struct LayerView {
    const BF* kv;           // [capacity,576] normed latent + rotated key
    const BF* groups;       // [floor(end/4),128] pooled/rotated K, DSA only
    const BF* recent;       // [4+8,128] projected K before pooling
    const int* selected;    // [2048] last row's target selection, -1 padded
    int capacity, end;      // exclusive end, including appended tentative rows
    int first() const;
    int slot(int absolute) const;
    const BF* row(int absolute) const;
    int sealed() const { return groups ? end/group : 0; }
    int tail() const { return groups ? end%group : 0; }
    // Last query must never select its own group, even at the seal boundary.
    int selectable() const { return groups && end ? (end-1)/group : 0; }
    const BF* token_key(int absolute) const;
};

struct Append {
    int position;
    BF* kv;
    BF* token_key;          // DSA only
    BF* seal;               // only on the 4th token of a group
    int* selected;          // only on shared layers
};

// Expand up to 511 ranked, distinct, strictly historical groups and this
// row's own causal prefix. Returns valid count; fills remaining slots with -1.
int expand(int position, const int* ranked, int count, int* out);

// One stream, one sequence. append reserves a writable slot; the target
// producer must fill every non-null field before consuming or committing it.
// Slots and views borrow the arena until the next mutation. No copy on commit.
class Cache {
public:
    explicit Cache(int max_ctx, int device = 0);  // host for CPU reference
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    int size() const { return size_; }
    int device() const { return device_; }
    History history() const { return history_; }
    void begin(const int* tokens, int n);
    Append append(int layer);
    // With all K rows appended, view(layer,j+1) is query j's causal view.
    // 0 gives the committed view; -1 includes all rows staged on that layer.
    LayerView view(int layer, int tentative = -1) const;
    void commit(int rows);           // 0 aborts even a partially executed block
    void verify(int accepted);       // commit anchor + accepted proposals
    bool active() const { return n_ != 0; }
    bool pending(const int* ids, int n) const;  // exact active transaction

private:
    struct Layer {
        BF *kv = nullptr, *groups = nullptr, *recent = nullptr;
        int* selections = nullptr;
        int written = 0;
    };
    int max_ctx_, device_, size_ = 0, n_ = 0;
    std::array<int,block> tokens_;
    History history_;
    std::array<Layer,layers> layer_;
    void* data_ = nullptr;
};

}  // namespace hy4::runtime
