#pragma once
#include "expert_plan.hpp"
#include <cstring>
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
#endif

namespace hy4 {

// One aligned intermediate group: exact W4 rows for gate + up and
// matching columns of down. No shared scales cross the chosen boundary.
struct Sketch {
    uint32_t gu[256][192];
    uint16_t gu_scale[256][12];
    uint32_t down[1536][16];
    uint16_t down_scale[1536];
};
static_assert(sizeof(Sketch)*12 == 3649536);

struct SketchWork {
    struct Route { int index; float gain; } routes[8];
    float mid[8][128], merged[8][1536];
    unsigned uses;
};

// Decode and bulk share BF16 projections. Identify the exact router by
// its allocation, not merely by shape. Pointers live until Model teardown.
struct RouterTap {
    const float* bias;
    unsigned* hits;
    const int8_t* owner;
    int keep;
    unsigned frame = 0;
    const int* index = nullptr;
    const Sketch* bank = nullptr;
    SketchWork* work = nullptr;
};
#ifdef __HIP_PLATFORM_AMD__
// Called before layer zero; run the returned work on the Engram producer.
std::function<void()> prepare_vii(const Placement&, hipStream_t);
#endif
RouterTap router_tap(const void* weight);

// Flattened logical IDs, not offsets into a particular layer's shard.
struct Exchange { int hot, cold, device; };

// One frequency window per refresh. A rejected proposal still costs a
// panel read, so count evaluated routes, not just committed tokens.
inline std::vector<Exchange> promote_vii(const Placement& live,
                                         const std::vector<unsigned>& hits, size_t limit,
                                         std::istream& seed) {
    std::vector<int> cold, idle;
    // Evict the seed profile's least popular unused entries first,
    // rather than draining the first few layers.
    int i;
    while (seed >> i) {
        int d = live.owner.at(i/experts).at(i%experts);
        if (d == host && hits[i] >= 3) cold.push_back(i);
        if (d == 1 && !hits[i]) idle.push_back(i);
    }
    size_t n = std::min({limit,cold.size(),idle.size()});
    std::partial_sort(cold.begin(),cold.begin()+n,cold.end(),[&](int a,int b) {
        return hits[a] == hits[b] ? a < b : hits[a] > hits[b];
    });
    std::vector<Exchange> pairs;
    pairs.reserve(n);
    for (size_t j = 0; j < n; ++j) pairs.push_back({idle[idle.size()-1-j],cold[j],1});
    return pairs;
}

inline std::vector<Exchange> profile_delta(const Placement& live, const Placement& desired) {
    if (live.topology != desired.topology || live.gpu_slots != desired.gpu_slots)
        throw std::invalid_argument("profile capacity or topology changed");
    if (live.topology == Topology::B25) {
        check_split(live);
        check_split(desired);
    }
    std::array<std::vector<int>,2> out, in;
    std::array<size_t,2> before{}, after{};
    for (int l = 0; l < moe_layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            int a = live.owner[l][e], b = desired.owner[l][e], id = l*experts+e;
            if (a != host) ++before.at(a);
            if (b != host) ++after.at(b);
            if (a != host && b == host) out[a].push_back(id);
            if (a == host && b != host) in[b].push_back(id);
        }
    }
    if (before != live.gpu_slots || after != desired.gpu_slots)
        throw std::logic_error("inconsistent expert slots");
    // A0 common IDs keep their physical device, even when the cold-start
    // stripe differs. Match nominal owners first, then fill residual holes.
    std::vector<Exchange> pairs;
    auto match = [&](int d, int source) {
        while (!out[d].empty() && !in[source].empty()) {
            pairs.push_back({out[d].back(),in[source].back(),d});
            out[d].pop_back();
            in[source].pop_back();
        }
    };
    for (int d : {0,1}) match(d,d);
    if (live.topology == Topology::A0)
        for (int d : {0,1}) match(d,1-d);
    for (int d : {0,1})
        if (!out[d].empty() || !in[d].empty()) throw std::logic_error("unpaired profile delta");
    return pairs;
}

// All four original W4 tensors keep their own physical arenas. One pointer
// tuple can now name slots from another layer, even across checkpoint shards.
using Panel = std::array<std::byte*,4>;
using PartBytes = std::array<size_t,4>;

class ProfileFatal : public std::runtime_error {
public:
    ProfileFatal() : std::runtime_error("profile rollback failed; discard model") {}
};

// Precondition: exclusive, drained session. transfer retires all DMA
// before returning, running the supplied host work while copies are in flight.
// Nothing can observe a partial epoch: neither dispatch table is in use,
// and the worker cannot ACK until *both* caches have been refreshed.
template<class Transfer, class Rebind>
MorphResult exchange_profile(Placement& live, std::vector<Panel>& panels,
                             const PartBytes& sizes, const std::vector<Exchange>& pairs,
                             std::string next, std::byte* scratch, size_t capacity,
                             Transfer transfer, Rebind rebind) {
    size_t bytes = 0;
    for (size_t n : sizes) {
        if (!n || n > capacity/2-bytes) throw std::invalid_argument("profile scratch");
        bytes += n;
    }
    if (!scratch || panels.size() != moe_layers*experts)
        throw std::invalid_argument("missing profile storage");
    auto exchange = [&](const Exchange& x) {
        auto& gpu = panels[x.hot];
        auto& cpu = panels[x.cold];
        auto saved = scratch, incoming = scratch+bytes;
        // Never DMA and memcpy the same staging half concurrently.
        transfer(x.device,gpu,saved,false,[&] {
            auto dst = incoming;
            for (size_t j = 0; j < sizes.size(); ++j) {
                std::memcpy(dst,cpu[j],sizes[j]);
                dst += sizes[j];
            }
        });
        auto install = [&](std::byte* device_src, const std::byte* host_src) {
            transfer(x.device,gpu,device_src,true,[&] {
                for (size_t j = 0; j < sizes.size(); ++j) {
                    std::memcpy(cpu[j],host_src,sizes[j]);
                    host_src += sizes[j];
                }
            });
        };
        try {
            install(incoming,saved);
        } catch (...) {
            // Both destinations may have been written; both originals
            // are still intact in the two pinned halves.
            try { install(saved,incoming); }
            catch (...) { throw ProfileFatal(); }
            throw;
        }
    };
    // Pairs are disjoint. Keep the old physical pointers throughout the
    // copy phase; the same operation then undoes any completed exchange.
    auto flip = [&]() noexcept {
        for (const auto& x : pairs) {
            std::swap(panels[x.hot],panels[x.cold]);
            std::swap(live.owner[x.hot/experts][x.hot%experts],
                      live.owner[x.cold/experts][x.cold%experts]);
        }
    };
    MorphResult result{live.profile_epoch+1,{}};
    size_t done = 0;
    bool flipped = false;
    try {
        for (const auto& x : pairs) {
            exchange(x);
            ++done;
            ++result.swaps[x.device];
        }
        flip();
        flipped = true;
        rebind();
    } catch (...) {
        try {
            if (flipped) flip();
            while (done) exchange(pairs[--done]);
            if (flipped) rebind();
        } catch (...) { throw ProfileFatal(); }
        throw;
    }
    live.expert_profile.swap(next);
    live.profile_epoch = result.epoch;
    return result;
}

} // namespace hy4
