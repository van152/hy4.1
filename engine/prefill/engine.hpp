#pragma once
#include "dispatch.hpp"
#include "../target/context.hpp"

namespace hy4::prefill {
// All destinations belong to Target's normal decode workspace on GPU0.
// Filled on the prefill stream and visible only after the terminal fence.
struct LastRow {
    float *collapsed, *hidden;
    std::array<int*,layers> selected{};
};

// A contiguous run of model layers. Full [0,42) is a live appendable
// session. Other intervals exchange FP32 iHC streams at chunk boundaries.
class Engine {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Engine(Weights, Context&, int batch, int first, int end, Policy, bool audit, Stats&);
    ~Engine();
    void rebind(const Model&); // full, idle Target sessions only
    Engine(const Engine&) = delete;
    // Input and output streams are host buffers [k,4,3072] or null at the
    // corresponding model endpoint. Return only requested final logits.
    vector<float> append(const vector<int>& ids, const float* input, float* output,
                         int logit_rows, bool sweep = false, LastRow* last = nullptr);
};
} // namespace hy4::prefill
