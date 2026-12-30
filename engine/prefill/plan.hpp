#pragma once
#include "../kernels/moe.hpp"
#include <cmath>

namespace hy4::prefill {
constexpr int panel = 4, device_rows = 1024;
// Keep the DDR reuse window independent of the lifetime of GPU partials.
constexpr int tile_rows = 256, max_tiles = 2*device_rows/tile_rows;
constexpr int packed_routes = tile_rows*routes;
constexpr int phase_floats = 16*2048*(576+512)/2;
enum class Policy { cpu, stream, split };

struct Packet {
    int ids[panel]{};
    int count = 0, start = 0, tiles = 0;
};

struct Schedule {
    struct Station {
        std::vector<Job> jobs;
        int hits = 0;
        std::array<int,max_tiles> ends{}, narrow{};

        void finish_tile(int tile, bool compact) {
            int start = tile ? ends[tile-1] : 0;
            ends[tile] = int(jobs.size());
            if (!compact) return;
            // Only reorder independent jobs WITHIN this resident tile. Each
            // route still writes its original slot; reduction stays in rank order.
            auto first = jobs.begin()+start;
            auto split = std::partition(first,jobs.end(),[](const Job& j) { return j.count <= 4; });
            narrow[tile] = int(split-first);
        }
        void add(int slot, const std::vector<int>& rows) {
            for (int i = 0; i < int(rows.size()); i += max_batch) {
                Job j{slot,std::min(max_batch,int(rows.size())-i),{}};
                std::copy_n(rows.begin()+i,j.count,j.route);
                jobs.push_back(j);
                hits += j.count;
            }
        }
    };
    Station local, peer, cpu;
    std::vector<Packet> packets;
    std::vector<int> offsets{0};
    std::vector<uint16_t> mask;
    int cold = 0, streamed = 0, hot_tiles = 0;

    // Per-layer physical ownership. Group BEFORE subdividing
    // arithmetic into 8-row microtiles; every cold panel has exactly one owner.
    using Owners = std::array<int8_t,experts>;
    static Owners prefix(int n0, int n1) {
        Owners owner;
        for (int e = 0; e < experts; ++e) owner[e] = e < n0 ? 0 : e < n0+n1 ? 1 : -1;
        return owner;
    }
    Schedule(int k, const int* ids, int n0, int n1, Policy policy, bool cold_only = false)
        : Schedule(k,ids,prefix(n0,n1),policy,cold_only) {}
    Schedule(int k, const int* ids, const Owners& owner, Policy policy, bool cold_only = false,
             const float* gains = nullptr, bool pair_local = false, bool compact = false)
        : mask(k) {
        int active = 0;
        std::array<std::vector<int>,experts> groups;
        // Only the resident kernels use tile-relative token indices. Flush
        // their lists at each boundary, retaining all CPU groups until the end.
        bool tiled = pair_local && policy == Policy::cpu;
        auto flush = [&](int tile) {
            for (int e = 0; e < experts; ++e) {
                auto& rows = groups[e];
                if (owner[e] == -1 || rows.empty()) continue;
                if (!cold_only) {
                    auto& station = owner[e] == 0 ? local : peer;
                    station.add(e,rows);
                    if (pair_local && !compact && owner[e] == 0 && local.jobs.size()%2)
                        local.jobs.push_back(Job{e,0,{}});
                }
                rows.clear();
            }
            local.finish_tile(tile,compact && tiled);
            peer.finish_tile(tile,compact && tiled);
        };
        if (k > 2*device_rows || (k > device_rows && policy != Policy::cpu))
            throw std::invalid_argument("large chunks require CPU cold");
        for (int r = 0; r < k*routes; ++r) {
            if (tiled && r && r%packed_routes == 0) flush(r/packed_routes-1);
            if (gains && !gains[r]) continue;
            ++active;
            int e = ids[r];
            if (e < 0 || e >= experts) throw std::invalid_argument("route ID");
            auto& g = groups[e];
            int index = tiled && owner[e] != -1 ? r%packed_routes : r;
            if (!g.empty() && g.back()/routes == index/routes) throw std::invalid_argument("duplicate route");
            g.push_back(index);
        }
        flush(tiled ? (k-1)/tile_rows : 0);
        std::vector<int> order;
        double cpu_us = 0;
        for (int e = 0; e < experts; ++e) if (!groups[e].empty()) {
            if (owner[e] == -1) {
                order.push_back(e);
                cpu_us += 70 + 13*groups[e].size();
            }
        }
        hot_tiles = int(peer.jobs.size());
        cold = int(order.size());
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            return groups[a].size() > groups[b].size();
        });
        // Cost priors only, not bandwidth measurements. Search a multiplicity
        // prefix and charge the VII for its resident work and the host bounce.
        double best = std::max(cpu_us,hot_tiles*8*6.);
        int pick = 0, tiles = hot_tiles;
        for (int i = 0; i < cold && policy == Policy::split; ++i) {
            int m = int(groups[order[i]].size());
            cpu_us -= 70 + 13*m;
            tiles += (m+7)/8;
            double span = std::max({cpu_us, tiles*8*6., 350.*(i+1)+300.});
            if (span < best) { pick = i+1; best = span; }
        }
        if (policy == Policy::stream) pick = cold;
        for (int i = 0; i < cold; ++i) {
            int e = order[i];
            const auto& g = groups[e];
            if (i < pick) {
                if (i%panel == 0) {
                    packets.emplace_back();
                    packets.back().start = int(peer.jobs.size());
                }
                auto& p = packets.back();
                peer.add(p.count,g);
                p.ids[p.count++] = e;
                p.tiles = int(peer.jobs.size())-p.start;
                ++streamed;
            } else {
                cpu.add(e,g);
                offsets.push_back(int(cpu.jobs.size()));
                for (int r : g) mask[r/routes] |= uint16_t(1u<<(r%routes));
            }
        }
        if (!cold_only && local.hits+peer.hits+cpu.hits != active)
            throw std::logic_error("lost routes");
    }
};

// Keep token order inside each expert, and rank order inside each token.
// One job route stores [source token:16 | live slot:16]. The per-token
// word stores [first slot:16 | original active rank mask:16].
struct LiveTile {
    std::vector<uint32_t> rows;
    std::vector<Job> jobs;
    int narrow = 0, hits = 0;
    bool build(int k, const int* ids, const float* gains, const Schedule::Owners& owner,
               int device, int active) {
        static_assert(routes == 16 && device_rows*routes < 65536);
        hits = 0;
        if (k <= tile_rows || k > device_rows || active <= 0 || active > k*routes ||
            3*active+k > 4*packed_routes) return false;
        // One half input per token, a half mid and FP32 result per hit.
        // The fallback uses two 256 x 16 FP32 arrays in the same arena.
        rows.resize(k);
        jobs.clear();
        // A slot per live route, with one final partial job per expert.
        jobs.reserve(std::min(active,active/max_batch+experts));
        int last[experts]{};
        for (int t = 0; t < k; ++t) {
            unsigned word = unsigned(hits)<<16;
            for (int rank = 0; rank < routes; ++rank) {
                int r = t*routes+rank;
                if (!gains[r]) continue;
                int e = ids[r];
                if (unsigned(e) >= experts) throw std::invalid_argument("live route ID");
                if (owner[e] != device) continue;
                word |= 1u<<rank;
                if (!last[e] || jobs[last[e]-1].count == max_batch) {
                    jobs.push_back(Job{e,0,{}});
                    last[e] = int(jobs.size());
                }
                auto& job = jobs[last[e]-1];
                job.route[job.count++] = (t<<16) | hits++;
            }
            rows[t] = word;
        }
        if (hits != active) throw std::logic_error("inconsistent live route count");
        narrow = int(std::partition(jobs.begin(),jobs.end(),[](const Job& j) {
            return j.count <= 4;
        })-jobs.begin());
        return true;
    }
};

// Temporary projections only: a job remains on the CPU owner list and
// retains its original route and mask. Use the actual multiplicity order.
struct GatePlan {
    static constexpr int per_slot = 5, max_jobs = 96;
    int groups = 0, jobs = 0, hits = 0;

    // Split only on complete raw gate/up pairs. Reserve the largest job
    // header in slot zero, even when the first packet uses fewer jobs.
    static int slot_capacity(GQuant type) {
        size_t bytes = gq_tensor_bytes(type);
        return bytes ? int((panel*sizeof(Expert)-max_jobs*sizeof(Job))/(2*bytes)) : 0;
    }

    static GatePlan choose(const Schedule& plan, GQuant type, int live_jobs = 0) {
        if (plan.streamed || (type != GQuant::Q2_K && type != GQuant::Q3_K &&
                              type != GQuant::IQ4_XS)) return {};
        // Calibrated microsecond estimates on the 3900X + VII. Charge
        // transfer and GPU work AND the CPU work saved against slack.
        int slack = 82*plan.cold+15*plan.cpu.hits-22*int(plan.peer.jobs.size())-1550;
        // Only spend time saved on a successfully packed VII packet.
        const int saved = live_jobs ? std::max(0,int(plan.peer.jobs.size())-live_jobs) : 0;
        slack += 15*saved;
        const int fixed = gq_tensor_bytes(type)/5500+48;
        GatePlan pick;
        const int slots = live_jobs ? slot_capacity(type) : per_slot;
        const int limit = std::min(2*slots,int(plan.offsets.size())-1);
        for (int i = 0; i < limit; ++i) {
            int first = plan.offsets[i], end = plan.offsets[i+1];
            if (first >= end || end > max_jobs) break;
            int n = (end-first-1)*max_batch+plan.cpu.jobs[end-1].count;
            if (n < (live_jobs ? 16 : 24)) break; // never send plain-layout singletons or pairs
            slack -= fixed+(type == GQuant::IQ4_XS ? 20 : 16)*n;
            if (slack < 0) break;
            pick = {i+1,end,pick.hits+n};
        }
        return pick.hits >= 88 ? pick : GatePlan{};
    }
};
} // namespace hy4::prefill
