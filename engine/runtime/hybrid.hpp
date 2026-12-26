#pragma once

#include "proposal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace hy4::runtime {

struct SuffixMatch {
    int order = 0, count = 0;  // longest key and number of matching sources
    int n = 0, shared = 0;     // newest continuation; common prefix if count >= 2
    int ids[block-1]{};
};

// One per request. Index only the 3-gram seed, then extend exact matches
// backwards to 8. Bucket eviction can lose a hit, never invent one.
class SuffixIndex {
    static constexpr int bits = 13;
public:
    static constexpr int capacity = 1 << bits;
    // Conservative text-only boundary: exclude all added IDs, including
    // pad, media, draft mask and EOS. Stops are always emitted by target.
    static constexpr int text_ids = 120000;
    static bool text(int id) { return unsigned(id) < text_ids; }
    int size() const { return size_; }  // committed count, like Cache::size()

    void reset(const int* prompt, int n) {
        recent_.fill({});
        size_ = 0;
        append(prompt,n);
    }

    void append(const int* ids, int n) {
        if (n < 0 || n > 1048576-size_ || (n && !ids))
            throw std::invalid_argument("suffix history");
        int first = std::max(0,size_+n-capacity);
        int skip = std::max(0,n-capacity);  // large prefill: only index the tail
        size_ += skip;
        for (int i = skip; i < n; ++i, ++size_) {
            // Publish a key only when its first continuation token commits.
            if (size_ >= first+3 && text(ids[i])) {
                auto& ends = recent_[bucket(at(size_-3),at(size_-2),at(size_-1))];
                for (int k = 3; k > 0; --k) ends[k] = ends[k-1];
                ends[0] = size_;
            }
            ring_[size_%capacity] = ids[i];
        }
    }

    // Find a source spanning the boundary between the pending anchor and
    // its draft. An exact two-token seed can recover a split identifier
    // before the regular three-gram lookup would fire. Read only committed
    // text; no self-overlap into this tile, even for a periodic prompt.
    SuffixMatch span(const int* prefix, int n) const {
        SuffixMatch m;
        if (!prefix || n < 2 || n > block) return m;
        int first = std::max(0,size_-512);
        for (int end = size_-1; end >= first+2; --end) {
            if (at(end-1) != prefix[n-1] || !text(at(end))) continue;
            int k = 0;
            while (k < n && end-k > first && at(end-1-k) == prefix[n-1-k]) ++k;
            if (k < 2 || k < m.order) continue;
            if (k == m.order) {
                // Repeated field names often precede changing values.
                // Don't extrapolate beyond the common continuation.
                int shared = 0;
                while (shared < m.n && end+shared < size_ && at(end+shared) == m.ids[shared])
                    ++shared;
                m.n = shared;
                continue;
            }
            m.order = k;
            m.n = 0;
            while (m.n < queries && end+m.n < size_ && text(at(end+m.n))) {
                m.ids[m.n] = at(end+m.n);
                ++m.n;
            }
        }
        return m;
    }

    // Optional ByteLevel token classes: D declaration, H space-prefixed
    // name, T name fragment, ( opening paren, R return. Copy the entire
    // most recent declared name or nothing. No prompt or token-ID rules.
    int declaration(std::string_view tags, int* dst, int room) const {
        if (tags.size() != text_ids || !dst || room <= 0) return 0;
        auto tag = [&](int pos) { return text(at(pos)) ? tags[at(pos)] : '.'; };
        int first = std::max(0,size_-512);
        for (int i = size_-1; i >= first; --i) {
            if (tag(i) != 'D') continue;
            if (i+2 >= size_ || tag(i+1) != 'H') return 0;
            int n = 1;
            while (i+n+1 < size_ && tag(i+n+1) == 'T') ++n;
            if (n > room || i+n+1 == size_ || tag(i+n+1) != '(') return 0;
            for (int j = 0; j < n; ++j) dst[j] = at(i+1+j);
            return n;
        }
        return 0;
    }

    // The already-emitted anchor participates in the key, NOT the source.
    // No mutation on lookup, rejected tails, retries or cache.commit(0).
    SuffixMatch lookup(int anchor) const {
        SuffixMatch m;
        if (size_ < 4 || !text(anchor)) return m;
        int first = std::max(0,size_-capacity);
        for (int end : recent_[bucket(at(size_-2),at(size_-1),anchor)]) {
            if (end < first+3) break;  // expired or empty, newest first
            int k = 0;
            while (k < 8 && end-k > first) {
                int id = at(end-1-k);
                if (!text(id) || id != (k ? at(size_-k) : anchor)) break;
                ++k;
            }
            if (k < 3 || k < m.order) continue;
            if (k > m.order) {
                m.order = k;
                m.count = 1;
                m.n = 0;
                while (m.n < block-1 && end+m.n < size_ && text(at(end+m.n))) {
                    m.ids[m.n] = at(end+m.n);
                    ++m.n;
                }
                m.shared = m.n;
            } else {
                ++m.count;
                int j = 0;
                while (j < m.shared && end+j < size_ && at(end+j) == m.ids[j]) ++j;
                m.shared = j;
            }
        }
        if (m.count < 2) m.shared = 0;
        return m;
    }

private:
    static unsigned bucket(unsigned a, unsigned b, unsigned c) {
        return (((a*31+b)*31+c)*2654435761u) >> (32-bits);
    }
    int at(int pos) const { return ring_[pos%capacity]; }
    int size_ = 0;
    int ring_[capacity]{};
    std::array<std::array<int,4>,capacity> recent_{};
};

// Entry i forecasts ALL i+1 verifier rows (including rejects). Replace with
// causal prefix estimates from prior routes/timings, never this round's oracle.
// lambda = sum(commits)/sum(wall ms) on replay; already-paid draft is common.
struct VerifyCost {
    double tokens_per_ms, bytes_per_ms = 46.4443e6;  // L1 DDR proxy, not wall
    double cold_bytes[block]{}, other_ms[block]{};
    double draft_ms = 0;  // optional causal forecast, only before calling DFly
    bool maximize_rate = false;  // requires an absolute (not marginal) time forecast

    // R2 flat 384-expert cold tail, hot route fraction h and copy rate rho.
    VerifyCost(double lambda, double h, double rho = 0) : tokens_per_ms(lambda) {
        if (!(h >= 0 && h <= 1 && rho >= 0 && rho <= 1))
            throw std::invalid_argument("cold forecast");
        double p = (1-h)/24, seen = p;
        for (double& bytes : cold_bytes) {
            bytes = 41*384*seen*3649536;
            seen += (1-seen)*(1-rho)*p;
        }
    }

    // Conditional acceptance -> prefix survival -> argmax R_v - lambda*T_v.
    // Scan even after a negative marginal gain. Strict > breaks ties narrow.
    int select(const double* conditional, int q, double launch_ms = 0) const {
        if (q < 0 || q >= block || (q && !conditional))
            throw std::invalid_argument("proposal count");
        if (!(tokens_per_ms > 0 && bytes_per_ms > 0 && launch_ms >= 0) ||
            !std::isfinite(tokens_per_ms) || !std::isfinite(bytes_per_ms)) return 1;
        int rows = 1;
        double survival = 1, reward = 1, best = 0;
        for (int i = 0; i <= q; ++i) {
            if (i) {
                double a = conditional[i-1];
                if (!(a >= 0 && a <= 1)) break;
                survival *= a;
                reward += survival;
            }
            double ms = other_ms[i]+cold_bytes[i]/bytes_per_ms+(i ? launch_ms : 0);
            if (maximize_rate && !(ms > 0)) return 1;
            double score = maximize_rate ? reward/ms : reward - tokens_per_ms*ms;
            if (!std::isfinite(score) || cold_bytes[i] < 0 || other_ms[i] < 0) return 1;
            if (!i || score > best) {
                best = score;
                rows = i+1;
            }
        }
        return rows;
    }
};

// Illustrative bins, NOT measured probabilities. Substitute held-out per-slot
// risk-set estimates for the domain. Set suffix=0 to disable bypass.
struct HybridPrior {
    double suffix = .95;
    double operator()(int /*slot*/, float w_conf, bool agrees) const {
        constexpr double prior[2][4] = {{.10,.35,.60,.85}, {.30,.55,.80,.95}};
        return prior[agrees][std::min(3,int(w_conf*4))];
    }
};

struct HybridPlan {
    int ids[block]{}, rows = 1;  // ids[0] is anchor; only [0,rows) is live
    int order = 0, shared = 0, agreement = 0;
    bool drafted = false;        // true even for DFly then rows=1

    // Rerank AFTER selecting V using the unpruned greedy control. Do not
    // truncate the deepest winner, or splice it onto a different LC prefix.
    void rerank(const Proposal& d) {
        if (rows == 1 || d.beam <= 1) return;
        if (rows < 2 || rows > block || (d.beam != 2 && d.beam != 4))
            throw std::invalid_argument("invalid LC beam");
        const auto& path = d.winner[rows-2];
        if (!std::isfinite(path.logp)) throw std::runtime_error("nonfinite beam score");
        for (int i = 0; i < rows-1; ++i) {
            if (!SuffixIndex::text(path.ids[i]) || !(path.confidence[i] >= 0 && path.confidence[i] <= 1))
                throw std::runtime_error("invalid beam path");
            ids[i+1] = path.ids[i];
        }
    }

    // Experimental equal-budget tree: replace (never append to) the last
    // leaf only when the sibling's joint reach beats the dropped leaf's.
    // LC probabilities are not calibrated target acceptance rates.
    int swap_leaf(const Proposal& d) const {
        if (rows < 3 || d.beam <= 1) return -1;
        const auto& path = d.winner[rows-2];
        int slot = -1;
        float mass = path.logp;
        for (int i = 0; i < std::min(2,rows-2); ++i) {
            int id = path.sibling[i];
            if (SuffixIndex::text(id) && id != ids[i+1] &&
                std::isfinite(path.sibling_logp[i]) && path.sibling_logp[i] > mass) {
                mass = path.sibling_logp[i];
                slot = i;
            }
        }
        return slot;
    }

    int accepted(const int* target_argmax) const {
        if (!target_argmax || rows < 1 || rows > block) throw std::invalid_argument("argmax");
        int a = 0;
        while (a+1 < rows && target_argmax[a] == ids[a+1]) ++a;
        return a;
    }

    // The transaction must be the one opened with this plan's ids/rows.
    int verify(Cache& cache, SuffixIndex& history, const int* target_argmax) const {
        if (!cache.pending(ids,rows) || cache.size() != history.size())
            throw std::logic_error("cache/suffix mismatch");
        int a = accepted(target_argmax);
        if (unsigned(target_argmax[a]) >= vocab) throw std::invalid_argument("target token");
        cache.verify(a);
        history.append(ids,a+1);
        return a;
    }
};

struct Injection {
    int first = 0, count = 0, order = 0; // order zero denotes an in-draft echo
    int name_tokens = 0;
};

// B1 only. An injected suffix is a new candidate, never an extension
// scored by LC after changing its predecessor. Keep greedy intact for
// calibration and stop the candidate at the end of the copied text.
inline Injection inject_span(HybridPlan& plan, const SuffixIndex& history,
                             const Proposal& d, int cap, std::string_view tags = {}) {
    if (!plan.drafted || d.beam > 1 || plan.rows < 2) return {};
    if (plan.rows > cap || cap > block) throw std::invalid_argument("span budget");
    const int last = std::min(plan.rows,cap-1);
    for (int i = 2; i <= last; ++i) {
        if (!SuffixIndex::text(d.ids[i-1])) break;
        if (i == plan.rows || d.confidence[i-1] < .65f) {
            auto m = history.span(plan.ids,i);
            // Don't overwrite a confident disagreement. Charge at most
            // three extra rows, and only one for a weak (two-ID) seed.
            int budget = std::min(cap,plan.rows+(m.order == 2 ? 1 : 3));
            int n = std::min(m.n,budget-i);
            int same = 0;
            while (same < n && m.ids[same] == d.ids[i-1+same]) ++same;
            if (same < n && (m.order < 3 || !SuffixIndex::text(d.ids[i-1+same]) ||
                             d.confidence[i-1+same] >= .65f)) n = same;
            if (i+n > plan.rows || same < n) {
                std::copy_n(m.ids,n,plan.ids+i);
                plan.rows = i+n;
                return {i,n,m.order};
            }
        }

        // A confidence trough just before a repeated high-confidence
        // operand can be a changed line leader. Try its previous leader
        // once; the target supplies the operand (or the correction).
        if (i >= queries || d.confidence[i-1] >= .9f || d.confidence[i] < .95f ||
            d.confidence[i-2] < .95f || !SuffixIndex::text(d.ids[i])) continue;
        for (int j = i-2; j >= 1; --j) {
            if (plan.ids[j+1] == d.ids[i] && plan.ids[j] != d.ids[i-1] &&
                d.confidence[j-1] >= .95f && d.confidence[j] >= .95f) {
                plan.ids[i] = plan.ids[j];
                // At a repeated return, a recursive call is another
                // candidate. Never substitute for a target prediction.
                int name = 0;
                if (tags.size() == SuffixIndex::text_ids && SuffixIndex::text(plan.ids[i]) &&
                    tags[plan.ids[i]] == 'R')
                    name = history.declaration(tags,plan.ids+i+1,cap-i-1);
                plan.rows = i+1+name;
                return {i,1+name,0,name};
            }
        }
    }
    return {};
}

// Greedy only. Seed history with the same committed prompt as cache.
// auto p = hybrid(history, anchor, cost, [&](int a){ return d.propose(a,h,cache); }, limit);
// cache.begin(p.ids,p.rows); ... run real target, get per-row argmax y ...
// int a = p.verify(cache,history,y);
// Emit y[0..a]; y[a] is the correction/bonus (next pending anchor). Stop on
// EOS. Limit by remaining KV/output/gap budget; use 1 for target-only.
template<class Draft, class Prior = HybridPrior>
HybridPlan hybrid(const SuffixIndex& history, int anchor, const VerifyCost& cost,
                  Draft&& draft, int limit = block, const Prior& prior = {}) {
    if (anchor < 0 || anchor >= vocab || limit < 1)
        throw std::invalid_argument("hybrid input");
    HybridPlan out;
    out.ids[0] = anchor;
    if (limit == 1 || !SuffixIndex::text(anchor)) return out;
    auto m = history.lookup(anchor);
    out.order = m.order;
    out.shared = m.shared;
    int q = std::min(limit,block)-1;
    double conditional[block-1];
    if (m.order >= 6 && m.shared >= 3 && prior.suffix > 0 && prior.suffix <= 1) {
        q = std::min(q,m.shared);
        std::copy_n(m.ids,q,out.ids+1);
        std::fill_n(conditional,q,prior.suffix);
    } else {
        // Upper bound before paying for DFly: even perfect acceptance
        // cannot justify widening at this forecast price.
        constexpr double perfect[block-1] = {1,1,1,1,1,1,1};
        if (cost.select(perfect,q,cost.draft_ms) == 1) return out;
        auto d = draft(anchor);  // Proposal from DFly::propose, one lazy call
        out.drafted = true;
        for (int i = 0; i < q; ++i) {
            float w = d.confidence[i];  // w_conf sigmoid, not calibrated survival
            if (!(w >= 0 && w <= 1)) throw std::runtime_error("invalid draft confidence");
            if (!SuffixIndex::text(d.ids[i])) {
                q = i;
                break;
            }
            // Only contiguous agreement is evidence. Never splice an LC chain.
            bool same = i == out.agreement && i < m.n && m.ids[i] == d.ids[i];
            out.agreement += same;
            out.ids[i+1] = d.ids[i];
            conditional[i] = prior(i,w,same);
        }
        out.rows = cost.select(conditional,q);
        out.rerank(d);
        return out;
    }
    out.rows = cost.select(conditional,q);
    return out;
}

}  // namespace hy4::runtime
