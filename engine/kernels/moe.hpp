#pragma once
#include "../geometry.hpp"
#include "gguf_q.hpp"
#include <algorithm>
#include <functional>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace hy4 {
constexpr int dim = 1536, routes = 16, max_batch = 8;

// No nibble or scale reordering. One copy per miss after a four-range gather at load time.
struct alignas(64) Expert {
    uint32_t gu[2 * dim][dim / 8];
    uint16_t gu_scale[2 * dim][dim / 128];
    uint32_t down[dim][dim / 8];
    uint16_t down_scale[dim][dim / 128];
};
static_assert(sizeof(Expert) == 3649536);

// route index = token * 16 + rank. Scratch arrays use [batch,16,1536].
struct Job {
    int expert, count, route[max_batch];
};

struct Plan {
    int batch;
    std::vector<Job> jobs;
    std::array<int, 5> offsets{}; // buckets with tile widths 1,2,4,8

    bool partial = false;
    // Optional global ID -> local slot table (512 entries); -1 belongs to a peer.
    // Optional per-route gains: omit zeroed routes before grouping shared jobs.
    Plan(int k, const int* ids, const int* slots = nullptr, const float* gains = nullptr)
        : batch(k) {
        if (k < 1 || k > max_batch) throw std::invalid_argument("batch");
        // At most k*routes live jobs. A set bit owns one initialized Job;
        // on first touch zero its entire packet, including the unused lanes.
        std::array<Job,experts> groups;
        static_assert(experts%64 == 0 && max_batch == 8);
        uint64_t used[experts/64]{};
        int unique = 0;
        for (int i = 0; i < k * routes; ++i) {
            int e = ids[i];
            if (e < 0 || e >= experts) throw std::invalid_argument("expert");
            if (slots) {
                e = slots[e];
                if (e == -1) { partial = true; continue; }
                if (e < 0 || e >= experts) throw std::invalid_argument("local slot");
            }
            if (gains && gains[i] == 0.f) { partial = true; continue; }
            auto& g = groups[e];
            const uint64_t bit = uint64_t(1) << (e%64);
            if (!(used[e/64]&bit)) {
                used[e/64] |= bit;
                ++unique;
                g = Job{e,0,{}};
            }
            if (g.count && g.route[g.count-1]/routes == i/routes)
                throw std::invalid_argument("repeated expert within token");
            g.route[g.count++] = i;
        }
        jobs.reserve(unique);
        // Preserve increasing local slot order in each width bucket. No
        // dependence on the order in which experts first appear in a batch.
        auto first_bit = [](uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
            return __builtin_ctzll(bits);
#else
            int n = 0;
            while (!(bits&1)) { bits >>= 1; ++n; }
            return n;
#endif
        };
        uint64_t buckets[4][experts/64]{};
        for (int w = 0; w < experts/64; ++w) {
            for (uint64_t bits = used[w]; bits; bits &= bits-1) {
                const int j = first_bit(bits);
                int m = groups[w*64+j].count;
                int b = (m > 1) + (m > 2) + (m > 4);
                buckets[b][w] |= bits & -bits;
            }
        }
        for (int b = 0; b < 4; ++b) {
            for (int w = 0; w < experts/64; ++w)
                for (uint64_t bits = buckets[b][w]; bits; bits &= bits-1)
                    jobs.push_back(groups[w*64+first_bit(bits)]);
            offsets[b+1] = int(jobs.size());
        }
    }
};

// L1 owns four separate row-major arrays per expert. No repacking required.
struct ExpertView {
    const uint32_t (*gu)[dim/8];
    const uint16_t (*gu_scale)[dim/128];
    const uint32_t (*down)[dim/8];
    const uint16_t (*down_scale)[dim/128];
};

// Compact GGUF expert tensors. Each pointer addresses the first row of the
// selected expert's tensor slice; rows use the original GGUF block layout.
struct QuantExpertView {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
};

// One lane per logical expert in the VRAM-only screen. Input scores have
// already had nonfinite values replaced by -inf. Each top-16 rank has one
// writer, including misses (count=0); no stale job can survive a reroute.
#ifdef __HIPCC__
__host__ __device__
#endif
inline int screen_route(const float* scores, int e, int b, const ExpertView* local, Job* jobs) {
    int rank = 0;
    for (int i = 0; i < experts && rank < routes; ++i)
        rank += scores[i] > scores[e] || (scores[i] == scores[e] && i < e);
    if (rank < routes) {
        int r = b*routes+rank;
        jobs[r].expert = e;
        jobs[r].count = local[e].gu ? 1 : 0;
        jobs[r].route[0] = r;
    }
    return rank;
}

struct MoE {
    const Expert* weights;
    const Job* jobs;     // same memory space as weights, in Plan order
    const float* x;      // [batch,1536] after routed_expert_down_proj
    const float* gains;  // [batch,16] already normalized and scaled
    float *mid, *part, *out; // out [batch,1536] before routed_expert_up_proj
    float* rounded = nullptr; // optional [batch,1536]: enables per-token E4M3 QDQ on x and mid
    const ExpertView* views = nullptr; // if supplied, replaces weights; indexed by job.expert
    const QuantExpertView* qviews = nullptr; // native compact GGUF experts
    uint8_t qtype[3] = {0, 0, 0}; // gate, up, down GQuant codes
    const uint16_t* xh = nullptr; // compact path: half x [batch,1536]
    uint16_t* midh = nullptr;     // compact path: half mid [batch*16,1536]
    int batch = 0;                // token rows represented by xh/midh

#ifdef __HIPCC__
    __host__ __device__
#endif
    ExpertView expert(int id) const {
        if (views) return views[id];
        const auto& e = weights[id];
        return {e.gu, e.gu_scale, e.down, e.down_scale};
    }
};

void cpu_moe(const Plan&, MoE);
// jobs are consecutive subtiles of each expert; offsets delimit the experts.
void cpu_grouped(MoE, const std::vector<int>& offsets, const uint16_t* mask, int batch);
void cpu_moe_q(const Plan&, MoE);
// mid and part are scratch: for >2 routes grouped mid stores four contiguous
// 8-lane K stripes. The per-route down results and merged output are row-major.
// Optional prefix of high-reuse groups: fetch returns raw FP32 gate and up
// as [job, max_batch, 2, dim]. Activation and down stay on the CPU.
// Optional issue runs once on the caller, after input packing, alongside the
// first dynamic pass. It must not touch any CPU projection inputs or outputs.
void cpu_grouped_q(MoE, const std::vector<int>& offsets, const uint16_t* mask, int batch,
                   int prefix = 0, const std::function<const float*()>& fetch = {},
                   const std::function<void()>& issue = {});
} // namespace hy4
