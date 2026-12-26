#pragma once

#include "cache.hpp"
#include "../kv.hpp"
#include <stdexcept>

namespace hy4::runtime {

constexpr int queries = block-1;
struct Chain {
    int ids[queries];
    float confidence[queries];
};

struct BeamPath : Chain {
    float logp;                  // joint, including this slot
    int sibling[2];              // other top-2 child at slot 0/1, or -1
    float sibling_logp[2];       // joint reach mass in log space
};

// Unpruned LC rows for a two-step reachability audit / compact verifier.
// children[i] is recomputed with root.ids[i], not the greedy predecessor.
struct Shortlist {
    int ids[4];
    float logp[4], confidence, entropy;
};

struct Frontier {
    Shortlist root, children[4];
};

// ids/confidence remain the independent greedy control used to price V.
// The winner at depth q need not prefix the winner at depth q+1.
struct Proposal : Chain {
    int beam;                    // zero-initialized = greedy
    BeamPath winner[queries];    // indexed by q-1, only for beam > 1
    Frontier frontier;           // only populated for beam 4
};

// Tail-device linear DSA views ending immediately before the anchor. A null selection
// means the whole dense prefix, never the first 2048 rows of a sparse one.
struct PrefixLease {
    std::weak_ptr<const uint64_t> epoch;
    uint64_t version = 0;
    void validate() const {
        if (!version) return; // independent, caller-owned fixture
        auto current = epoch.lock();
        if (!current || *current != version) throw std::invalid_argument("stale target prefix");
    }
};

struct TargetPrefix {
    const float* hidden; // last committed row, after model.norm by default
    int length;
    std::array<KVView,shared_layers.size()> kv;
    std::array<const int*,shared_layers.size()> selected;
    PrefixLease lease{};
    int device = 0;
    int rope_delta = 0; // physical length still bounds the recalled KV rows

    void validate() const {
        lease.validate();
        if (!hidden || length < 1 || length > 1048576-queries || rope_delta > 0 || rope_delta <= -length)
            throw std::invalid_argument("invalid target prefix");
        for (size_t i = 0; i < kv.size(); ++i)
            if (!kv[i] || kv[i].format != kv[0].format || length > kv[i].capacity ||
                (length > topk && !selected[i]))
                throw std::invalid_argument("missing target KV or recall");
    }
};

} // namespace hy4::runtime
