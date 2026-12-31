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

// Native prefill often runs at half the reserved batch. One route plane
// holds the striped input and then the down output, the other the live
// gate activation. Their full physical route ranges must not intersect.
inline float* spare_mid(float* base, size_t floats, int batch) {
    const size_t span = size_t(batch)*routes*dim;
    return batch > 0 && span <= floats/2 ? base+span : nullptr;
}

struct Packet {
    int ids[panel]{};
    int count = 0, start = 0, tiles = 0;
};

struct Schedule {
    struct Station {
        std::vector<Job> jobs;
        int hits = 0;
        std::array<int,max_tiles> ends{}, narrow{};

        // In a packed station each route stores [source token:16 | live slot:16].
        // Each token stores [first slot:16 | original active rank mask:16].
        std::vector<uint32_t> rows;
        int separate = 0; // jobs the four ordinary resident tiles would issue
        bool packed() const { return !rows.empty(); }
        void enable(int k, int active) {
            static_assert(routes == 16 && device_rows*routes < 65536);
            // A half input per token, half mid and FP32 result per hit.
            if (k <= tile_rows || k > device_rows || active <= 0 || active > k*routes ||
                3*active+k > 4*packed_routes) return;
            rows.resize(k);
            jobs.reserve(std::min(active,active/max_batch+experts));
        }
        void append(int e, int r, int& last) {
            int t = r/routes;
            if (last) {
                const auto& prev = jobs[last-1];
                if ((prev.route[prev.count-1]>>16) == t) throw std::invalid_argument("duplicate route");
            }
            if (!last || jobs[last-1].count == max_batch) {
                jobs.push_back(Job{e,0,{}});
                last = int(jobs.size());
            }
            auto& job = jobs[last-1];
            job.route[job.count++] = (t<<16) | hits++;
            rows[t] |= 1u<<(r%routes);
        }
        void finish_live() {
            if (!packed()) return;
            unsigned base = 0;
            for (auto& word : rows) {
                unsigned mask = word;
                word |= base<<16;
                base += __builtin_popcount(mask);
            }
            if (base != unsigned(hits) || 3*hits+int(rows.size()) > 4*packed_routes ||
                int(jobs.size()) > separate) throw std::logic_error("inconsistent live schedule");
            finish_tile(0,true);
        }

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
             const float* gains = nullptr, bool pair_local = false, bool compact = false,
             bool pack = false, const int* counts = nullptr)
        : mask(k) {
        int active = 0;
        std::array<std::vector<int>,experts> groups;
        // Packed stations take full-token routes directly. Flush ordinary
        // resident lists per tile but keep CPU groups for the entire run.
        bool tiled = pair_local && policy == Policy::cpu;
        // trim_rare only removes CPU routes. Its pre-trim histogram is
        // still exact on both GPUs. Without it, count resident hits here.
        int tail[experts]{}, within[experts]{};
        if (pack && tiled && compact && !cold_only && gains && k > tile_rows && k <= device_rows) {
            int count[2]{};
            if (counts) {
                for (int e = 0; e < experts; ++e) if (unsigned(owner[e]) < 2) count[owner[e]] += counts[e];
            } else {
                for (int r = 0; r < k*routes; ++r) if (gains[r]) {
                    if (unsigned(ids[r]) >= experts) throw std::invalid_argument("route ID");
                    const int device = owner[ids[r]];
                    if (unsigned(device) < 2) ++count[device];
                }
            }
            local.enable(k,count[0]);
            peer.enable(k,count[1]);
        }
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
            if (!local.packed()) local.finish_tile(tile,compact && tiled);
            if (!peer.packed()) peer.finish_tile(tile,compact && tiled);
            if (pack) std::fill_n(within,experts,0);
        };
        if (k > 2*device_rows || (k > device_rows && policy != Policy::cpu))
            throw std::invalid_argument("large chunks require CPU cold");
        for (int r = 0; r < k*routes; ++r) {
            if (tiled && r && r%packed_routes == 0) flush(r/packed_routes-1);
            if (gains && !gains[r]) continue;
            ++active;
            int e = ids[r];
            if (e < 0 || e >= experts) throw std::invalid_argument("route ID");
            if (pack && owner[e] >= 0) {
                auto& s = owner[e] == 0 ? local : peer;
                if (s.packed()) {
                    // Preserve the old tile count for GatePlan without
                    // constructing or staging any of the superseded jobs.
                    if (within[e]++%max_batch == 0) ++s.separate;
                    s.append(e,r,tail[e]);
                    continue;
                }
            }
            auto& g = groups[e];
            int index = tiled && owner[e] != -1 ? r%packed_routes : r;
            if (!g.empty() && g.back()/routes == index/routes) throw std::invalid_argument("duplicate route");
            g.push_back(index);
        }
        flush(tiled ? (k-1)/tile_rows : 0);
        local.finish_live();
        peer.finish_live();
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

    static GatePlan choose(const Schedule& plan, GQuant type) {
        if (plan.streamed || (type != GQuant::Q2_K && type != GQuant::Q3_K &&
                              type != GQuant::IQ4_XS)) return {};
        // Calibrated microsecond estimates on the 3900X + VII. Charge
        // transfer and GPU work AND the CPU work saved against slack.
        const int jobs = int(plan.peer.jobs.size());
        const bool live = plan.peer.packed();
        const int separate = live ? plan.peer.separate : jobs;
        int slack = 82*plan.cold+15*plan.cpu.hits-22*separate-1550;
        // Only spend time saved on a successfully packed VII packet.
        slack += 15*(separate-jobs);
        const int fixed = gq_tensor_bytes(type)/5500+48;
        GatePlan pick;
        const int slots = live ? slot_capacity(type) : per_slot;
        const int limit = std::min(2*slots,int(plan.offsets.size())-1);
        for (int i = 0; i < limit; ++i) {
            int first = plan.offsets[i], end = plan.offsets[i+1];
            if (first >= end || end > max_jobs) break;
            int n = (end-first-1)*max_batch+plan.cpu.jobs[end-1].count;
            if (n < (live ? 16 : 24)) break; // never send plain-layout singletons or pairs
            slack -= fixed+(type == GQuant::IQ4_XS ? 20 : 16)*n;
            if (slack < 0) break;
            pick = {i+1,end,pick.hits+n};
        }
        return pick.hits >= 88 ? pick : GatePlan{};
    }
};
} // namespace hy4::prefill
