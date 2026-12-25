#pragma once

#include "proposal.hpp"

namespace hy4::runtime::lc {

// Common CPU/device pruning. Only normalized log probabilities from different
// parents are comparable. Within a parent, top B suffices for global top B.
struct Children {
    int id[4];
    float logp[4];
    float confidence;
};

#if defined(__HIP__)
#define HY4_LC_HD __host__ __device__
#else
#define HY4_LC_HD
#endif

template<int B>
HY4_LC_HD inline void advance(int slot, const BeamPath* parents, const Children* rows,
                              BeamPath* next) {
    static_assert(B == 1 || B == 2 || B == 4);
    // Merge sorted streams. Equal joint mass: earlier parent, then lower ID.
    int cursor[B]{};
    for (int rank = 0; rank < B; ++rank) {
        int p = 0;
        float score = rows[0].logp[cursor[0]] + (slot ? parents[0].logp : 0.f);
        for (int i = 1; i < (slot ? B : 1); ++i) {
            float candidate = parents[i].logp + rows[i].logp[cursor[i]];
            if (candidate > score) {
                p = i;
                score = candidate;
            }
        }
        int child = cursor[p]++;
        auto& path = next[rank];
        path = slot ? parents[p] : BeamPath{};
        path.ids[slot] = rows[p].id[child];
        path.confidence[slot] = rows[p].confidence;
        path.logp = score;
        if (slot < 2) {
            int alt = child ^ 1;
            bool top2 = B > 1 && child < 2;
            path.sibling[slot] = top2 ? rows[p].id[alt] : -1;
            if (top2)
                path.sibling_logp[slot] = rows[p].logp[alt] + (slot ? parents[p].logp : 0.f);
        }
    }
}

#undef HY4_LC_HD
} // namespace hy4::runtime::lc
