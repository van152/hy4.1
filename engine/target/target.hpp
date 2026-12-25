#pragma once
#include "../core/tier_loader.hpp"
#include "ops.hpp"
#include "../prefill/plan.hpp"
#include "state.hpp"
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
    std::array<size_t,max_batch> cold_m{}; // CPU jobs with exactly m=index+1 active rows
};

enum class GreedyMode { device, host, check };

struct Config {
    KVFormat format = KVFormat::fp32;
    int chunk = 0;
    prefill::Policy policy = prefill::Policy::split;
    GreedyMode greedy = GreedyMode::device;
    bool overlap = true;
};

class Target {
public:
    // The catalog, model and all supplied placements must outlive this session.
    // Long sessions keep a 512-token SWA window plus speculative guard rows.
    Target(const Catalog&, const Model&, int capacity, PlacementFn = {}, RouteFn = {}, Config = {});
    ~Target();
    void enable_graphs(bool enabled); // GPU0 SWA, K1 only
    // Single unpadded sequence, 1..8 new tokens. Returns all k*vocab FP32 logits.
    // A profile, if provided, accumulates synchronized wall intervals.
    std::vector<float> append(const std::vector<int>& ids, Profile* = nullptr, Trace = {},
                              StepStats* = nullptr);
    // Same append / capture transaction, but only one ID per row. In check
    // mode compare both return paths on the very same device logits.
    std::vector<int> greedy(const std::vector<int>& ids, StepStats* = nullptr);
    int chunk_size() const;
    void prefill(const std::vector<int>& ids); // no logits; append the final prompt tile normally
    bool reusable(int length) const;
    int length() const;
    // Keeping a nonempty prefix of the last append also trims its capture.
    void rewind(int length);
    Capture capture() const;
private:
    std::vector<float> append_impl(const std::vector<int>&, Profile*, Trace, StepStats*,
                                   std::vector<int>* predictions);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hy4::target
