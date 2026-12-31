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

// The calibrated Agent order is separate: do not weaken or renumber the L5 bank.
// Use the same validated permutation readers as user-supplied K1 orders.
inline std::istringstream profile_order(const std::string& path, const std::string& name,
                                        bool agent_heat = false) {
    constexpr size_t count = moe_layers*experts;
    if (agent_heat && name != "code")
        throw std::invalid_argument("Agent order requires code residency");
    const size_t start = agent_heat ? 0 : profile_index(name)*count;
    std::ifstream in(path,std::ios::binary);
    std::vector<unsigned char> bytes((agent_heat ? 1 : std::size(profile_names))*count*2);
    if (!in.read(reinterpret_cast<char*>(bytes.data()),bytes.size()) || in.peek() != EOF)
        throw std::runtime_error("missing or invalid expert profile bank: "+path);
    uint64_t hash = 14695981039346656037ULL;
    for (auto v : bytes) hash = (hash^v)*1099511628211ULL;
    if (hash != (agent_heat ? 0xe91106fc35c96325ULL : 0x4419a06e99c0a201ULL))
        throw std::runtime_error("expert profile checksum mismatch: "+path);
    std::ostringstream order;
    for (size_t i = start; i < start+count; ++i)
        order << (bytes[2*i] | (bytes[2*i+1]<<8)) << ' ';
    return std::istringstream(order.str());
}

// Only the calibrated native Agent worker changes its host page policy.
// Keep the original huge-page hint for every other placement and for A/B.
inline bool agent_base_pages(const Budget& b, const char* thp) {
    if (!b.agent_heat || b.cold_format != ColdFormat::gguf_q ||
        b.topology != Topology::A0 || b.expert_profile != "code") return false;
    if (!thp || std::string_view(thp) == "0") return true;
    if (std::string_view(thp) == "1") return false;
    throw std::invalid_argument("HY4_AGENT_THP: 0 | 1");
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
           (b.cold_format == ColdFormat::w4 || b.cold_format == ColdFormat::gguf_q);
}

// One BF16 row (6 KiB) per input token; do not dedicate ~708 MiB of
// device-local space to the entire vocabulary. The dense head stays local.
inline constexpr auto embedding = "model.embed_tokens.weight";
inline int storage_device(const Budget& b, const std::string& name) {
    return name == embedding && reclaim(b) ? host : hot_device(b.topology,name);
}

// No pooling across cards. hot is this card's fixed payload only.
// Subtract one charge at a time to avoid wrapping on an oversized reserve.
inline size_t expert_room_bytes(const Budget& b, int device, size_t hot,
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
    if (b.cold_format == ColdFormat::w4 && reclaim(b) && overhead == 512*MiB) overhead -= (device ? 208 : 240)*MiB;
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
    return free;
}

inline size_t expert_room(const Budget& b, int device, size_t hot,
                          size_t total, size_t used, size_t hip_free) {
    size_t free = expert_room_bytes(b,device,hot,total,used,hip_free);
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

// ---- Variable compact-expert planning (Q2_K/Q3_K/IQ4_XS native streams) ----
//
// With native compact weights every layer can have a different expert slot
// size (down_proj/gate_proj/up_proj may use different quant types). Planning
// therefore tracks byte budgets per device and per-layer widths instead of a
// single slot size. Slots remain whole layer-experts; capacity is spent in
// the same profile/order priority as the legacy W4 planner.
inline size_t expert_cap_count(const Budget& b, int device) {
    return std::min(b.slot_cap.at(device), b.base_slots.at(device));
}

inline size_t placement_expert_bytes(const Placement& p,
                                     const std::array<size_t,moe_layers>& widths,
                                     int first, int end, int device) {
    size_t bytes = 0;
    for (int l = first; l < end; ++l)
        for (int e = 0; e < experts; ++e)
            if (p.owner[l-1][e] == device)
                bytes = (bytes > SIZE_MAX - widths[l-1]) ? SIZE_MAX : bytes + widths[l-1];
    return bytes;
}

inline void check_slots_variable(const Placement& p, const Budget& b,
                                 const std::array<size_t,2>& room,
                                 const std::array<size_t,moe_layers>& widths,
                                 int first, int end) {
    const size_t count = size_t(std::max(0,end-first))*experts;
    size_t total = 0;
    for (int d : {0,1}) {
        size_t bytes = placement_expert_bytes(p,widths,first,end,d);
        if (bytes > room[d])
            throw std::runtime_error("compact expert allocation exceeds GPU "+std::to_string(d)+" capacity");
        if (p.gpu_slots[d] > expert_cap_count(b,d) || p.gpu_slots[d] > count-total)
            throw std::runtime_error("compact expert count exceeds GPU "+std::to_string(d)+" slots");
        size_t count_d = 0;
        for (int l = first; l < end; ++l) {
            size_t per_layer = 0;
            for (int e = 0; e < experts; ++e) per_layer += p.owner[l-1][e] == d;
            if (per_layer > b.expert_limit[d])
                throw std::runtime_error("compact expert layer limit exceeded");
            count_d += per_layer;
        }
        if (count_d != p.gpu_slots[d]) throw std::logic_error("compact expert count mismatch");
        total += count_d;
    }
    if (total > count) throw std::logic_error("compact expert total overflow");
}

inline void plan_hot_variable(std::istream& in, Placement& p, const Budget& b,
                              std::array<size_t,2> room,
                              const std::array<size_t,moe_layers>& widths) {
    if (b.topology != Topology::A0) throw std::invalid_argument("compact experts require A0");
    const int first = std::max(1,b.first_layer), end = b.end_layer;
    for (auto& row : p.owner) row.fill(host);
    p.gpu_slots = {};
    p.topology = b.topology;
    const size_t cap[] = {expert_cap_count(b,0),expert_cap_count(b,1)};
    std::array<bool,moe_layers*experts> seen{};
    std::array<std::vector<int>,moe_layers> hot;
    std::vector<int> order;
    // As in allocate_hot, bound GPU0 rank rotation by a global hot prefix.
    // This is only an upper bound: never transfer capacity between cards.
    size_t pool = room[0] > SIZE_MAX-room[1] ? SIZE_MAX : room[0]+room[1];
    size_t slots = std::min(cap[0],seen.size())+std::min(cap[1],seen.size());
    for (size_t j = 0; j < seen.size(); ++j) {
        int id;
        if (!(in >> id) || id < 0 || size_t(id) >= seen.size() || seen[id])
            throw std::invalid_argument("invalid expert order");
        seen[id] = true;
        int l = id/experts;
        if (l+1 < first || l+1 >= end) continue;
        order.push_back(id);
        if (slots && widths[l] <= pool && (widths[l] <= room[0] || widths[l] <= room[1])) {
            hot[l].push_back(id%experts);
            pool -= widths[l];
            --slots;
        }
    }
    if (!(in >> std::ws).eof()) throw std::invalid_argument("extra expert order data");
    auto rem = room;
    std::array<std::array<size_t,moe_layers>,2> used{};
    auto assign = [&](int d, int l, int e) {
        if (p.owner[l][e] != host || widths[l] > rem[d] || p.gpu_slots[d] >= cap[d] ||
            used[d][l] >= b.expert_limit[d]) return;
        rem[d] -= widths[l];
        p.owner[l][e] = d;
        ++used[d][l];
        ++p.gpu_slots[d];
    };
    for (size_t rank = 0; rank < experts && p.gpu_slots[0] < cap[0]; ++rank)
        for (int l = first-1; l < end-1; ++l)
            if (rank < hot[l].size()) assign(0,l,hot[l][rank]);
    // Consume residual budgets in profile order, including holes from
    // whole-expert rounding or per-layer ceilings on either device.
    for (int id : order) {
        assign(1,id/experts,id%experts);
        assign(0,id/experts,id%experts);
    }
    check_slots_variable(p,b,room,widths,first,end);
}

inline void plan_profile_variable(Placement& p, const Budget& b,
                                  std::array<size_t,2> room,
                                  const std::array<size_t,moe_layers>& widths) {
    check_policy(b);
    if (b.agent_heat && b.cold_format != ColdFormat::gguf_q)
        throw std::invalid_argument("Agent order requires native GGUF experts");
    auto order = profile_order(b.profile_file,b.expert_profile,b.agent_heat);
    plan_hot_variable(order,p,b,room,widths);
    p.expert_profile = b.expert_profile;
}

inline void plan_stripe_variable(Placement& p, const Budget& b,
                                 std::array<size_t,2> room,
                                 const std::array<size_t,moe_layers>& widths) {
    const int first = std::max(1,b.first_layer), end = b.end_layer;
    for (auto& row : p.owner) row.fill(host);
    size_t rem[2] = {room[0], room[1]};
    size_t cap[2] = {expert_cap_count(b,0), expert_cap_count(b,1)};
    size_t counts[2]{};
    std::array<std::array<int,experts>,moe_layers> by_rank{};
    for (const auto& [layer,ranks] : b.expert_rank)
        for (int e = 0; e < experts; ++e) by_rank.at(layer-1).at(ranks[e]) = e;
    for (int d : {0,1}) {
        std::array<size_t,moe_layers> per{};
        for (int rank = 0; rank < experts; ++rank) {
            if (counts[d] >= cap[d]) break;
            for (int l = first-1; l < end-1; ++l) {
                int e = b.expert_rank.empty() ? rank : by_rank[l][rank];
                if (p.owner[l][e] != host) continue;
                if (counts[d] >= cap[d] || per[l] >= b.expert_limit[d]) continue;
                size_t cost = widths[l];
                if (cost > rem[d]) continue;
                p.owner[l][e] = d;
                rem[d] -= cost;
                ++per[l];
                ++counts[d];
            }
        }
    }
    p.gpu_slots = {counts[0], counts[1]};
    if (b.expert_rank.empty() && end > first)
        for (int d : {0,1}) p.gpu_experts[d] = counts[d]/size_t(end-first);
    check_slots_variable(p,b,room,widths,first,end);
}

} // namespace hy4
