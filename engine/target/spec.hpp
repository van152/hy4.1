#pragma once
#include "target.hpp"
#include "decode.hpp"
#include "../runtime/dfly.hpp"

namespace hy4::target {

// A nonempty retained prefix must have been matched by the session owner.
// nullptr draft is the independent serial greedy baseline.
Generation generate(Target&, const std::vector<int>& prompt, int count,
                    runtime::DFly* draft = nullptr, const Options& options = {});

} // namespace hy4::target
