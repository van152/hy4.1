#pragma once
#include "../runtime/proposal.hpp"
#include <cmath>

namespace hy4::target {

// Routing always returns one result packet after pulling logits + x;
// only an A0 peer assignment adds an extra pair.
constexpr int moe_legs(bool peer) { return peer ? 4 : 2; }
constexpr int bridge_legs = 2;

// Low bits prune proposals. A corrupt proxy row must fail even if an
// earlier proposal has already been rejected.
constexpr unsigned screen_invalid = 1u << 31;
inline int screen_width(unsigned rejected, int rows) {
    if (rejected & screen_invalid) throw std::runtime_error("nonfinite screen logit");
    if (rows < 1 || rows > runtime::block) throw std::invalid_argument("screen width");
    for (int i = 1; i < rows; ++i)
        if (rejected & (1u<<(i-1))) return i;
    return rows;
}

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
    size_t cold_jobs = 0, bytes = 0, waits = 0, graph_launches = 0, head_bytes = 0;
    size_t cold_bytes = 0; // sum of actual panel widths over distinct jobs per layer
    // Placement after routing/backfill and before pruning; active routes after pruning.
    std::array<size_t,3> selected{}, active{};
    // Wave 3 payload legs. Control-only packets and Engram/logits are separate.
    size_t data_legs = 0, copies = 0;
    double graph_build_us = 0;
    double wait_us = 0, cpu_us = 0, aio_wait_us = 0;
    // Replaced on each append, unlike the cumulative counters.
    std::array<int,runtime::block> top1{};
    void classify(const float* logits, int rows) {
        for (int j = 0; j < rows; ++j) top1[j] = best(logits+j*runtime::vocab);
    }
};

struct Capture {
    // Hidden and all five draft taps are on device. Other KV follows its layer.
    const float *collapsed, *hidden; // [k,3072] before / after model.norm
    std::array<KVView,runtime::layers> kv; // SWA ring or linear DSA
    int length, k;
    runtime::PrefixLease lease{};
    int device = 0;
    std::array<const int*,runtime::layers> selected{}; // last row, null for dense prefix
    int rope_delta = 0;
};

} // namespace hy4::target
