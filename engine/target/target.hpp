#pragma once
#include "../core/tier_loader.hpp"
#include "ops.hpp"
#include <functional>

namespace hy4::target {

// Optional host trace; data is borrowed for the callback only. FP32 except
// route_ids (int32) and engram_rows (int64). Never used during benchmarks.
using Trace = std::function<void(const std::string&, const void*, size_t bytes)>;
struct Resident { int device; ExpertView view; };
using PlacementFn = std::function<Resident(int layer, int expert)>;
using RouteFn = std::function<void(int layer, int position, int k, const int* ids,
                                   const float* weights)>;

struct Profile {
    enum Stage { embed, engram_io, engram_compute, ihc, swa_proj, swa_mla, dsa_proj,
                 dsa_index, dsa_mla, dense_shared, router_latent, dispatch, parallel_moe,
                 pcie_sync, head, count };
    double us[count]{};
    // Nested, not additive: device event spans and CPU duration inside parallel_moe.
    double gpu_us[2]{}, cpu_us = 0;
    size_t jobs[3]{}, transfers = 0;
};

// Non-intrusive counters. Wait time includes queued work, not just PCIe.
struct StepStats {
    size_t cold_jobs = 0, bytes = 0, waits = 0, graph_launches = 0;
    double graph_build_us = 0;
    double wait_us = 0, cpu_us = 0, aio_wait_us = 0;
};

struct Capture {
    // Borrowed GPU0 pointers, valid until next append. The KV uses adjacent RoPE pairs.
    const float *collapsed, *hidden; // [k,3072] before / after model.norm
    std::array<const float*,layers> kv; // [length,576] per layer
    int length, k;
    std::array<const int*,layers> selected{}; // last row, null for dense prefix
};

class Target {
public:
    // The catalog, model and all supplied placements must outlive this session.
    // Linear caches retain the prefix, including SWA history, for exact rollback.
    Target(const Catalog&, const Model&, int capacity, PlacementFn = {}, RouteFn = {});
    ~Target();
    void enable_graphs(bool enabled); // GPU0 SWA, K1 only
    // Single unpadded sequence, 1..8 new tokens. Returns all k*vocab FP32 logits.
    // A profile, if provided, accumulates synchronized wall intervals.
    std::vector<float> append(const std::vector<int>& ids, Profile* = nullptr, Trace = {},
                              StepStats* = nullptr);
    int length() const;
    // Keeping a nonempty prefix of the last append also trims its capture.
    void rewind(int length);
    Capture capture() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hy4::target
