#pragma once
#include "../core/tier_loader.hpp"
#include "ops.hpp"
#include "../prefill/plan.hpp"
#include "state.hpp"
#include "image.hpp"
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
    EngramReader::Stats aio{};
    size_t aio_rounds = 0, aio_late_rounds = 0, aio_pending_after_l0 = 0;
    std::array<size_t,max_batch> cold_m{}; // CPU jobs with exactly m=index+1 active rows
};

enum class GreedyMode { device, host, check };

struct Config {
    KVFormat format = KVFormat::fp32;
    int chunk = 0;
    prefill::Policy policy = prefill::Policy::split;
    GreedyMode greedy = GreedyMode::host;
    bool overlap = false;
    bool prefix = false;
    bool agent_fast = false;
    bool agent_session = false; // retain only verified, exactly matched token history
    bool agent_verify = false; // permit fixed-shape decode fusions
    bool agent_hc = false; // bridge adjacent normalized HC stages
};

class Target {
public:
    // The catalog, model and all supplied placements must outlive this session.
    // Long sessions keep a 512-token SWA window plus speculative guard rows.
    Target(const Catalog&, const Model&, int capacity, PlacementFn = {}, RouteFn = {}, Config = {});
    ~Target();
    // Like append/rewind, single caller only. Retire the request and rewind
    // to zero first. No borrowed expert views may survive this boundary.
    MorphResult morph(Model&, const std::string& name);
    void enable_graphs(bool enabled); // SWA, K1 only
    int tail() const;
    // Scratch pass: consumes the current output lease; never advances history.
    // Return only a width, including the anchor, never a prediction.
    int screen(const int* ids, int rows);
    // Single unpadded sequence, 1..8 new tokens. Returns all k*vocab FP32 logits.
    // A profile, if provided, accumulates synchronized wall intervals.
    std::vector<float> append(const std::vector<int>& ids, Profile* = nullptr, Trace = {},
                              StepStats* = nullptr);
    // Same append / capture transaction, but only one ID per row. In check
    // mode compare both return paths on the very same device logits.
    std::vector<int> greedy(const std::vector<int>& ids, StepStats* = nullptr);
    int chunk_size() const;
    size_t cold_panel_bytes() const;
    void set_image(Image image);
    // A final chunk returns one logits row and installs the matching capture.
    std::vector<float> prefill(const std::vector<int>& ids, bool final);
    // Trusted, same-build A0 Q8 text prefix between bounded CLI runs.
    void prefix_file(const char* path, const std::vector<int>& prompt, bool save);
    bool reusable(int length) const;
    int matched_prefix(const std::vector<int>& prompt) const;
    int length() const;
    // Keeping a nonempty prefix of the last append also trims its capture.
    void rewind(int length);
    Capture capture() const;
private:
    std::vector<float> append_impl(const std::vector<int>&, Profile*, Trace, StepStats*,
                                   std::vector<int>* predictions);
    const Model* bound_ = nullptr;
    bool custom_ = false;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hy4::target
