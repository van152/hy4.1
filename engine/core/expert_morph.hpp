#pragma once
#include "expert_plan.hpp"
#include <cstring>

namespace hy4 {

// Flattened logical IDs, not offsets into a particular layer's shard.
struct Exchange { int hot, cold, device; };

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

// Precondition: exclusive, drained session. read/write are synchronous.
// Nothing can observe a partial epoch: neither dispatch table is in use,
// and the worker cannot ACK until *both* caches have been refreshed.
template<class Read, class Write, class Rebind>
MorphResult exchange_profile(Placement& live, std::vector<Panel>& panels,
                             const PartBytes& sizes, const std::vector<Exchange>& pairs,
                             std::string next, std::byte* scratch, size_t capacity,
                             Read read, Write write, Rebind rebind) {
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
        size_t offset = 0;
        for (size_t j = 0; j < sizes.size(); ++j) {
            read(x.device,scratch+offset,gpu[j],sizes[j]);
            std::memcpy(scratch+bytes+offset,cpu[j],sizes[j]);
            offset += sizes[j];
        }
        auto upload = [&](const std::byte* src) {
            for (size_t j = 0; j < sizes.size(); ++j) {
                write(x.device,gpu[j],src,sizes[j]);
                src += sizes[j];
            }
        };
        try {
            upload(scratch+bytes);
        } catch (...) {
            // A failed H2D may already have overwritten part of its destination.
            try { upload(scratch); }
            catch (...) { throw ProfileFatal(); }
            throw;
        }
        offset = 0;
        for (size_t j = 0; j < sizes.size(); ++j) {
            std::memcpy(cpu[j],scratch+offset,sizes[j]);
            offset += sizes[j];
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
