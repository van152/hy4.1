#pragma once

#include "cache.hpp"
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

// ids/confidence remain the independent greedy control used to price V.
// The winner at depth q need not prefix the winner at depth q+1.
struct Proposal : Chain {
    int beam;                    // zero-initialized = greedy
    BeamPath winner[queries];    // indexed by q-1, only for beam > 1
};

// GPU0 FP32 views ending immediately before the anchor. A null selection
// means the whole dense prefix, never the first 2048 rows of a sparse one.
struct TargetPrefix {
    const float* hidden; // last committed row, after model.norm by default
    int length;
    std::array<const float*,shared_layers.size()> kv;
    std::array<const int*,shared_layers.size()> selected;

    void validate() const {
        if (!hidden || length < 1 || length > 1048576-queries)
            throw std::invalid_argument("invalid target prefix");
        for (size_t i = 0; i < kv.size(); ++i)
            if (!kv[i] || (length > topk && !selected[i]))
                throw std::invalid_argument("missing target KV or recall");
    }
};

} // namespace hy4::runtime
