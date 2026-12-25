#pragma once
#include "vit_hip.hpp"
#include <vector>

namespace hy4::vision {
constexpr int start_id = 120118, pad_id = 120120, end_id = 120119;

// Physical cache slots never change. Only the RoPE lookup depends on the
// image grid. This also applies to the first token of every DSA pool group.
struct Span {
    Grid grid{};
    int begin = 0;
    bool contains(int slot) const { return begin <= slot && slot < begin+grid.rows(); }
    int position(int slot, int pair) const {
        if (!begin || slot < begin) return slot;
        int rows = grid.h/2, cols = grid.w/2+1;
        if (!contains(slot)) return slot + std::max(rows,cols)-rows*cols;
        int axis = pair < 30 ? pair%3 : 0;
        return begin + (axis == 1 ? (slot-begin)/cols : axis == 2 ? (slot-begin)%cols : 0);
    }
    static Span parse(Grid grid, const std::vector<int>& ids) {
        auto it = std::find(ids.begin(),ids.end(),pad_id);
        int p = int(it-ids.begin());
        if (!grid.valid() || p < 1 || p+grid.rows() >= int(ids.size()) ||
            ids[p-1] != start_id || ids[p+grid.rows()] != end_id ||
            std::count(ids.begin(),ids.end(),start_id) != 1 ||
            std::count(ids.begin(),ids.end(),end_id) != 1 ||
            std::count(ids.begin(),ids.end(),pad_id) != grid.rows() ||
            !std::all_of(it,it+grid.rows(),[](int id){ return id == pad_id; }))
            throw std::invalid_argument("image span");
        return {grid,p};
    }
};
} // namespace hy4::vision
