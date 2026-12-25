#pragma once
#include "target.hpp"
#include "../runtime/dfly.hpp"

namespace hy4::target {

struct Round {
    int position, anchor, committed;
    runtime::Proposal draft{};
    bool drafted = false;
    std::vector<int> predictions;
    StepStats stats;
    double pressure, draft_us = 0, readback_us = 0, verify_us, wall_us;
};

struct Generation {
    std::vector<int> tokens;
    std::vector<Round> rounds;
    double prefill_us, decode_us;
};

// Fresh unpadded request. First output is the prefill argmax; thereafter
// the target cache trails generated tokens by exactly one (the anchor).
// nullptr draft is the independent serial greedy baseline.
Generation generate(Target&, const std::vector<int>& prompt, int count,
                    runtime::DFly* draft = nullptr, bool adaptive = true);

} // namespace hy4::target
