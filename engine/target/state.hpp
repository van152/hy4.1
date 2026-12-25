#pragma once
#include "../runtime/proposal.hpp"
#include <cmath>

namespace hy4::target {

// One pass, strict comparison preserves lowest-ID ties (including signed zero).
inline int best(const float* row) {
    int id = 0;
    float peak = row[0];
    for (int i = 0; i < runtime::vocab; ++i) {
        float x = row[i];
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite target logit");
        if (x > peak) {
            peak = x;
            id = i;
        }
    }
    return id;
}

// Non-intrusive counters. Wait time includes queued work, not just PCIe.
struct StepStats {
    size_t cold_jobs = 0, bytes = 0, waits = 0, graph_launches = 0;
    double graph_build_us = 0;
    double wait_us = 0, cpu_us = 0, aio_wait_us = 0;
    // Replaced on each append, unlike the cumulative counters.
    std::array<int,runtime::block> top1{};
    void classify(const float* logits, int rows) {
        for (int j = 0; j < rows; ++j) top1[j] = best(logits+j*runtime::vocab);
    }
};

struct Capture {
    // Borrowed GPU0 pointers, valid until next append. The KV uses adjacent RoPE pairs.
    const float *collapsed, *hidden; // [k,3072] before / after model.norm
    std::array<const float*,runtime::layers> kv; // [length,576] per layer
    int length, k;
    std::array<const int*,runtime::layers> selected{}; // last row, null for dense prefix
};

} // namespace hy4::target
