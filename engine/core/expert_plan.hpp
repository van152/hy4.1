#pragma once
#include "tier_loader.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string_view>
#include <stdexcept>

namespace hy4 {

#ifndef HY4_SCALED_PANEL_TEST
constexpr size_t expert_bytes = 3649536;
#endif
constexpr size_t reader_chunk = 4*MiB, reader_scratch = reader_chunk+page;

inline bool ram_fits(size_t available, size_t payload, size_t reserve) {
    return available >= reserve && available-reserve >= payload;
}

inline constexpr std::string_view profile_names[] = {
    "global", "code", "math", "zh", "en", "chat", "code_zh"
};

inline size_t profile_index(std::string_view name) {
    auto it = std::find(std::begin(profile_names),std::end(profile_names),name);
    if (it == std::end(profile_names))
        throw std::invalid_argument("profile: global | code | math | zh | en | chat | code_zh");
    return it-std::begin(profile_names);
}

// Integrity guard for the exact L5 bank shipped by tracks/hotset/profiles.py.
// Use the same validated permutation readers as user-supplied K1 orders.
inline std::istringstream profile_order(const std::string& path, const std::string& name) {
    constexpr size_t count = moe_layers*experts;
    size_t start = profile_index(name)*count;
    std::ifstream in(path,std::ios::binary);
    std::vector<unsigned char> bytes(std::size(profile_names)*count*2);
    if (!in.read(reinterpret_cast<char*>(bytes.data()),bytes.size()) || in.peek() != EOF)
        throw std::runtime_error("missing or invalid L5 profile bank: "+path);
    uint64_t hash = 14695981039346656037ULL;
    for (auto v : bytes) hash = (hash^v)*1099511628211ULL;
    if (hash != 0x4419a06e99c0a201ULL)
        throw std::runtime_error("L5 profile checksum mismatch: "+path);
    std::ostringstream order;
    for (size_t i = start; i < start+count; ++i)
        order << (bytes[2*i] | (bytes[2*i+1]<<8)) << ' ';
    return std::istringstream(order.str());
}

inline void check_policy(const Budget& b) {
    if (int(!b.expert_profile.empty())+!b.expert_order.empty()+!b.expert_map.empty()+
        !b.expert_rank.empty() > 1)
        throw std::invalid_argument("multiple expert policies");
    if (!b.expert_profile.empty()) profile_index(b.expert_profile);
}

// Two bounded exchange buffers, plus pointer table, order, delta and reload
// metadata. Loader readers have retired before the first idle window.
constexpr size_t morph_workspace = 2*expert_bytes+4*MiB;

// Each shadow has one idle host and one idle VII panel. The small
// staging ring, unlike the shadows, is recycled on every decode block.
constexpr size_t vii_batch = 12;
inline size_t vii_shadows() {
    const char* flag = std::getenv("HY4_ASYNC_VII");
    if (!flag || std::string_view(flag) == "0") return 0;
    if (std::string_view(flag) != "1")
        throw std::invalid_argument("HY4_ASYNC_VII: 0 | 1");
    auto arg = std::getenv("HY4_PROMOTE_VII");
    return arg ? std::min<size_t>(96,std::strtoul(arg,nullptr,10)) : 0;
}

inline size_t sketch_slots() {
    auto arg = std::getenv("HY4_SKETCH");
    if (!arg) return 0;
    char* end;
    auto n = std::strtoul(arg,&end,10);
    if (end == arg || *end || n > 4096)
        throw std::invalid_argument("HY4_SKETCH: expected 0..4096");
    return n;
}

inline size_t loader_workspace(const Budget& b, size_t ring_bytes) {
    if (b.expert_profile.empty()) return ring_bytes;
    size_t n = vii_shadows();
    size_t shadow = n ? (n+2*vii_batch)*expert_bytes+2*MiB : 0;
    return std::max(ring_bytes,morph_workspace+shadow);
}

inline size_t ram_limit(const Budget& b) {
    return std::min(b.host_limit,host_ceiling);
}

// The same function is used for planning and for arena construction.
// E, final iHC/norm, head and all DFly tensors follow the last layer.
inline int hot_device(Topology t, const std::string& name) {
    if (t == Topology::A0 || name.rfind("vit.",0) == 0) return 0;
    if (name.rfind("model.layers.",0) != 0) return tail_device(t);
    return layer_device(t,std::stoi(name.substr(13)));
}

inline bool reclaim(const Budget& b) {
    auto arg = std::getenv("HY4_RECLAIM");
    if (!arg || std::string_view(arg) == "0") return false;
    if (std::string_view(arg) != "1") throw std::invalid_argument("HY4_RECLAIM: 0 | 1");
    return b.topology == Topology::A0 && b.omit_vision && !b.expert_profile.empty() &&
           b.cold_format == ColdFormat::w4;
}

// One BF16 row (6 KiB) per input token; do not dedicate ~708 MiB of
// device-local space to the entire vocabulary. The dense head stays local.
inline constexpr auto embedding = "model.embed_tokens.weight";
inline int storage_device(const Budget& b, const std::string& name) {
    return name == embedding && reclaim(b) ? host : hot_device(b.topology,name);
}

// No pooling across cards. hot is this card's fixed payload only.
// Subtract one charge at a time to avoid wrapping on an oversized reserve.
inline size_t expert_room(const Budget& b, int device, size_t hot,
                          size_t total, size_t used, size_t hip_free) {
    if (used > total) throw std::runtime_error("invalid physical VRAM usage");
    size_t free = std::min(hip_free,total-used);
    // For named A0 profiles, WITHHOLD unused Q8 savings before clipping
    // to a slot ceiling. Otherwise even a low deployment cap loses slots.
    size_t held = !b.expert_profile.empty() && b.topology == Topology::A0 &&
                  !b.reinvest && device == 0 ? b.kv_credit : 0;
    // L40 left ~100/55 MiB above the 768 MiB READY floor. Spend
    // another 48/16 MiB of driver allowance, never the physical reserve.
    size_t overhead = b.gpu_overhead;
    if (reclaim(b) && overhead == 512*MiB) overhead -= (device ? 208 : 240)*MiB;
    // Separate sketch allocations on gfx1201 exhausted the load-time
    // physical reserve at the tight W4-only cut. Keep driver headroom.
    const size_t n = sketch_slots();
    size_t cache = device ? vii_shadows()*expert_bytes : 0;
    if (!device && n) cache = n*(expert_bytes/12)+80*MiB;
    for (size_t charge : {b.gpu_reserve.at(device),overhead,hot,held,cache}) {
        if (free < charge)
            throw std::runtime_error("GPU "+std::to_string(device)+" insufficient VRAM");
        free -= charge;
    }
    size_t cap = b.slot_cap.at(device);
    return cap < free/expert_bytes ? cap*expert_bytes : free;
}

inline void check_slots(const Placement& p, const std::array<size_t,2>& room, size_t count,
                        size_t slot = expert_bytes) {
    for (int d : {0,1}) {
        if (p.gpu_slots[d] > room[d]/slot || p.gpu_slots[d] > count)
            throw std::runtime_error("expert allocation exceeds GPU "+std::to_string(d)+" capacity");
        count -= p.gpu_slots[d];
    }
}

// B25 cannot borrow expert slots from the opposite side of the cut.
// Filter the global priority stream *before* consuming either quota. Without
// a frequency file, stripe by within-layer rank, including the partial stripe.
inline void plan_split(std::istream* order, Placement& p, const Budget& b,
                       const std::array<size_t,2>& room) {
    constexpr int count = moe_layers*experts;
    p.topology = Topology::B25;
    p.gpu_slots = {};
    for (auto& row : p.owner) row.fill(host);
    std::array<bool,count> seen{};
    std::array<size_t,2> quota{};
    for (int d : {0,1})
        quota[d] = std::min({room[d]/expert_bytes,b.slot_cap[d],b.base_slots[d]});
    // Invert HY4_RANKS once; the file maps logical ID to within-layer rank.
    std::array<std::array<int,experts>,moe_layers> ranked{};
    for (const auto& [l,rank] : b.expert_rank)
        for (int e = 0; e < experts; ++e) ranked.at(l-1).at(rank[e]) = e;
    if (!b.expert_rank.empty() && b.expert_rank.size() != moe_layers)
        throw std::invalid_argument("incomplete B25 ranks");
    std::array<size_t,moe_layers> used{};
    for (int j = 0; j < count; ++j) {
        int l = j%moe_layers, e = j/moe_layers;
        if (order) {
            int id;
            if (!(*order >> id) || id < 0 || id >= count || seen[id])
                throw std::invalid_argument("invalid B25 expert order");
            seen[id] = true;
            l = id/experts;
            e = id%experts;
        } else if (!b.expert_rank.empty()) e = ranked[l][e];
        int d = layer_device(Topology::B25,l+1);
        if (p.gpu_slots[d] >= quota[d] || used[l] >= b.expert_limit[d]) continue;
        p.owner[l][e] = d;
        ++p.gpu_slots[d];
        ++used[l];
    }
    if (order && !(*order >> std::ws).eof())
        throw std::invalid_argument("extra B25 expert order data");
}

inline void check_split(const Placement& p) {
    std::array<size_t,2> slots{};
    for (int l = 1; l <= moe_layers; ++l) {
        int d = layer_device(Topology::B25,l);
        for (int owner : p.owner[l-1]) {
            if (owner == host) continue;
            if (owner != d) throw std::invalid_argument("nonlocal B25 expert at layer "+std::to_string(l));
            ++slots[d];
        }
    }
    if (slots != p.gpu_slots) throw std::logic_error("inconsistent B25 slots");
}

// The train-only file is a permutation of (layer-1)*512 + logical ID,
// ordered by (-count, within-layer rank, layer). Filtering a layer slice
// preserves this order. Equal panel sizes make each prefix optimal.
inline void allocate_hot(std::istream& in, Placement& p, int first, int end,
                         size_t gpu0, size_t vii, size_t extra) {
    std::array<std::vector<int>,moe_layers> hot;
    std::array<bool,moe_layers*experts> seen{};
    for (auto& row : p.owner) row.fill(host);
    size_t used = 0;
    for (size_t j = 0; j < seen.size(); ++j) {
        int index;
        if (!(in >> index) || index < 0 || size_t(index) >= seen.size() || seen[index])
            throw std::invalid_argument("invalid expert order");
        seen[index] = true;
        int l = index/experts, e = index%experts;
        if (l+1 < first || l+1 >= end) continue;
        if (used < gpu0+vii) {
            hot[l].push_back(e);
            p.owner[l][e] = 1;
        } else if (used < gpu0+vii+extra) {
            p.owner[l][e] = 0;
        }
        ++used;
    }
    if (!(in >> std::ws).eof() || used < gpu0+vii+extra)
        throw std::invalid_argument("expert order or slot budget");

    // Split only the baseline. Round-robin over layer ranks gives 13 per
    // layer for 533 slots; additions never displace or migrate a VII ID.
    size_t left = gpu0;
    for (size_t rank = 0; left && rank < experts; ++rank)
        for (int l = 0; left && l < moe_layers; ++l)
            if (rank < hot[l].size()) {
                p.owner[l][hot[l][rank]] = 0;
                --left;
            }
    if (left) throw std::logic_error("unfilled GPU0 slots");
    p.gpu_slots = {gpu0+extra,vii};
}

// room is *after* hot weights, workspace, format-specific KV and overhead.
// Remove the included credit before picking the baseline, then spend whole
// panels only. The fractional remainder cannot change the VII assignment.
inline void plan_hot(std::istream& in, Placement& p, const Budget& budget,
                     std::array<size_t,2> room, size_t slot = expert_bytes) {
    const int first = std::max(1,budget.first_layer), end = budget.end_layer;
    const size_t active = end-first, count = active*experts;
    if (room[0] < budget.kv_credit)
        throw std::runtime_error("insufficient BF16 baseline budget");
    room[0] -= budget.kv_credit;
    auto quota = [&](int d, size_t left) {
        return std::min({room[d]/slot,budget.base_slots[d],
                         active*std::min<size_t>(budget.expert_limit[d],experts),left});
    };
    size_t a = quota(0,count), b = quota(1,count-a);
    size_t extra = budget.reinvest ? budget.kv_credit/slot : 0;
    allocate_hot(in,p,first,end,a,b,std::min(extra,count-a-b));
}

// A profile changes priority, never capacity. In particular, a Q8 saving
// cannot override either a deployment cap or the current GPU0 room.
inline void plan_profile(Placement& p, const Budget& b, std::array<size_t,2> room) {
    check_policy(b);
    auto order = profile_order(b.profile_file,b.expert_profile);
    p.expert_profile = b.expert_profile;
    p.topology = b.topology;
    for (int d : {0,1}) {
        size_t cap = std::min(b.slot_cap[d],b.base_slots[d]);
        if (cap < room[d]/expert_bytes) room[d] = cap*expert_bytes;
    }
    if (b.topology == Topology::B25) {
        plan_split(&order,p,b,room);
        check_split(p);
    } else {
        auto live = b;
        // expert_room already withheld any non-reinvested credit. Use
        // the actual room; never add virtual bytes above a deployment cap.
        live.kv_credit = 0;
        plan_hot(order,p,live,room);
    }
    check_slots(p,room,moe_layers*experts);
}

} // namespace hy4
