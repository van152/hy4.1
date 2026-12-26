#pragma once
#include "../target/runtime.hpp"
#include "plan.hpp"

namespace hy4::prefill {
using namespace target;
struct Stats {
    size_t cold = 0, streamed = 0, hits[3]{}, unique_rows = 0;
    size_t sparse = 0, evicted = 0, checked_dsa = 0, checked_swa = 0;
    double wait_io_us = 0, ready_us = 0, moe_us = 0, attention_us = 0, max_mla_error = 0;
};
class Dispatch {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Dispatch(Weights, int batch, int first, int end, Policy, Stats&, bool turbo);
    ~Dispatch();
    void rebind(const Model&);
    float* scratch(); // GPU0, 2*min(batch,device_rows)*routes*dim floats, idle outside run()
    void run(const Run&, int layer, const float* router, const float* x, float* merged, bool sweep,
             const std::function<void()>& shared);
};
} // namespace hy4::prefill
