#pragma once

#include "weights.hpp"

namespace hy4::runtime {

constexpr int queries = block-1;
struct Proposal {
    int ids[queries];
    float confidence[queries];
};

// Linear target prefix ending immediately before the anchor. Device pointers
// in shared_layers order; selected[i] is null for an unpruned causal prefix.
struct TargetPrefix {
    const float* collapsed;
    int length;
    std::array<const float*,shared_layers.size()> kv;
    std::array<const int*,shared_layers.size()> selected;
};

enum class Activations { dynamic_fp8, bf16 };

class DFly {
public:
    explicit DFly(Weights&, Activations = Activations::dynamic_fp8);
    ~DFly();

    // Greedy text decode, GPU0. target_hidden = [3072] device BF16 after
    // target HC collapse, BEFORE target final norm. cache ends immediately
    // before anchor. Override position for a text continuation after mRoPE.
    // One request per instance; synchronizes stream once, after the last LC.
    Proposal propose(int anchor, const BF* target_hidden, const Cache& cache,
                     hipStream_t stream = nullptr, int position = -1);
    Proposal propose(int anchor, const TargetPrefix&, hipStream_t stream = nullptr,
                     double* readback_us = nullptr);
    const BF* normalized_hidden() const;  // [7,3072], for head-only parity
    const BF* logits() const;   // corrected device [7,vocab], until next call

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hy4::runtime
