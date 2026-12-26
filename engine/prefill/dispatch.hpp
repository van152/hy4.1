#pragma once
#include "../target/runtime.hpp"
#include "plan.hpp"
#include <functional>

namespace hy4::prefill {
using namespace target;
struct Stats {
    bool shared_overlap = false;
    size_t cold = 0, streamed = 0, hits[3]{}, unique_rows = 0;
    size_t sparse = 0, evicted = 0, checked_dsa = 0, checked_swa = 0;
    double cpu_us = 0, peer_wait_us = 0;
    double wait_io_us = 0, ready_us = 0, moe_us = 0, attention_us = 0, max_mla_error = 0;
};
class Dispatch {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Dispatch(Weights, int batch, int first, int end, Policy, Stats&);
    ~Dispatch();
    void rebind(const Model&);
    void run(const Run&, int layer, const float* router, const float* x, float* merged, bool sweep,
             const std::function<void()>& shared);
};
} // namespace hy4::prefill
