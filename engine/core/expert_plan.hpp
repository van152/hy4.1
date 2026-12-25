#pragma once
#include "tier_loader.hpp"
#include <algorithm>
#include <istream>
#include <stdexcept>

namespace hy4 {

constexpr size_t expert_bytes = 3649536;
constexpr size_t reader_chunk = 4*MiB, reader_scratch = reader_chunk+page;

inline bool ram_fits(size_t available, size_t payload, size_t reserve) {
    return available >= reserve && available-reserve >= payload;
}

// No pooling across cards: GPU0 alone pays for non-expert tensors.
// Subtract one charge at a time to avoid wrapping on an oversized reserve.
inline size_t expert_room(const Budget& b, int device, size_t hot,
                          size_t total, size_t used, size_t hip_free) {
    if (used > total) throw std::runtime_error("invalid physical VRAM usage");
    size_t free = std::min(hip_free,total-used);
    for (size_t charge : {b.gpu_reserve.at(device),b.gpu_overhead,device == 0 ? hot : size_t(0)}) {
        if (free < charge)
            throw std::runtime_error("GPU "+std::to_string(device)+" insufficient VRAM");
        free -= charge;
    }
    return free;
}

inline void check_slots(const Placement& p, const std::array<size_t,2>& room, size_t count,
                        size_t slot = expert_bytes) {
    for (int d : {0,1}) {
        if (p.gpu_slots[d] > room[d]/slot || p.gpu_slots[d] > count)
            throw std::runtime_error("expert allocation exceeds GPU "+std::to_string(d)+" capacity");
        count -= p.gpu_slots[d];
    }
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

} // namespace hy4
