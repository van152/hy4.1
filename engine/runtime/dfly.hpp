#pragma once

#include "weights.hpp"
#include "proposal.hpp"

namespace hy4::runtime {

struct DraftResult {
    Proposal proposals;
    int invalid;
};

enum class Activations { dynamic_fp8, bf16 };

class DFly {
public:
    // Beam 2/4 is opt-in for the dynamic FP8 / W4-g128 LC path.
    explicit DFly(Weights&, Activations = Activations::dynamic_fp8, int beam = 1);
    ~DFly();

    // Greedy text decode on the binding GPU. target_hidden = [3072] device BF16
    // after model.norm, before DFly's own hnorm. Cache ends immediately
    // before anchor. Override position for a text continuation after mRoPE.
    // One request per instance; synchronizes stream once, after the last LC.
    using Marker = void (*)(const char*, hipStream_t);  // optional profiling only
    Proposal propose(int anchor, const BF* target_hidden, const Cache& cache,
                     hipStream_t stream = nullptr, int position = -1, Marker mark = nullptr);
    Proposal propose(int anchor, const TargetPrefix&, hipStream_t stream = nullptr,
                     double* readback_us = nullptr, DraftMode mode = DraftMode::standard,
                     DraftPath path = DraftPath::direct);
    // Graph-safe submission. Returned device result belongs to this instance;
    // inspect invalid before use. The caller must serialize reuse. A capture
    // binds all pointers, positions, the anchor, and the exact selection views.
    const DraftResult* enqueue(int anchor, const BF* target_hidden, const Cache& cache,
                               hipStream_t stream, int position = -1, Marker mark = nullptr);
    Proposal collect(hipStream_t stream);
    size_t graph_launches() const noexcept;
    const BF* normalized_hidden() const;  // [7,3072], for head-only parity
    const BF* logits() const;   // greedy corrected device [7,vocab], until next call

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hy4::runtime
