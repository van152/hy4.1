#pragma once
#include "../target/runtime.hpp"
#include "plan.hpp"

namespace hy4::prefill {
using namespace target;
// Inputs are raw [panel, gate/up] GGUF bytes and the original FP32 latent.
void host_gate(GQuant type, const uint8_t* raw, const Job* jobs, const float* x,
               float* result, int count, Stream s);

struct Stats {
    size_t gate_groups = 0, gate_hits = 0, gate_bytes = 0, prepared_sites = 0;
    size_t live_tiles = 0, saved_jobs = 0;
    size_t cold = 0, streamed = 0, hits[3]{}, unique_rows = 0;
    size_t sparse = 0, evicted = 0, checked_dsa = 0, checked_swa = 0;
    double schedule_us = 0, cpu_us = 0, peer_us = 0, merge_us = 0;
    double wait_io_us = 0, ready_us = 0, moe_us = 0, attention_us = 0, max_mla_error = 0;
};
class Dispatch {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Dispatch(Weights, int batch, int first, int end, Policy, Stats&, bool turbo);
    ~Dispatch();
    void rebind(const Model&);
    int tile_size() const;
    float* scratch(); // GPU0, tile + phase arena; whole span reusable for Engram
    // On the owner stream, pre-stage the other 1024-row half. Its D2H is
    // complete when the current run() retires. staged = -1 uses synchronous
    // preparation; otherwise it is the row offset passed to stage().
    // Consume merged only on the owner stream. A steady-state merge can
    // still be in flight when run() returns and retires before shard reuse.
    void stage(const Run&, const float* router, const float* x, int row);
    void run(const Run&, int layer, const float* router, const float* x, float* merged, bool sweep,
             const std::function<void()>& shared, bool wide,
             const std::function<void()>& ahead, bool final, int staged = -1);
};
} // namespace hy4::prefill
