#pragma once
#include "../runtime/proposal.hpp"

namespace hy4::target {

// Non-intrusive counters. Wait time includes queued work, not just PCIe.
struct StepStats {
    size_t cold_jobs = 0, bytes = 0, waits = 0, graph_launches = 0;
    double graph_build_us = 0;
    double wait_us = 0, cpu_us = 0, aio_wait_us = 0;
};

struct Capture {
    // Borrowed GPU0 pointers, valid until next append. The KV uses adjacent RoPE pairs.
    const float *collapsed, *hidden; // [k,3072] before / after model.norm
    std::array<KVView,runtime::layers> kv; // SWA ring or linear DSA
    int length, k;
    runtime::PrefixLease lease{};
    std::array<const int*,runtime::layers> selected{}; // last row, null for dense prefix
    int rope_delta = 0;
};

} // namespace hy4::target
