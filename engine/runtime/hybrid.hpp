#pragma once

#include "proposal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace hy4::runtime {

enum class Piece : unsigned char { other, word, han, attached, snake, name };
inline bool prose(Piece p) { return p == Piece::word || p == Piece::han; }

struct SuffixMatch {
    int order = 0, count = 0;  // longest key and number of matching sources
    int n = 0, shared = 0;     // newest continuation; common prefix if count >= 2
    int ids[block-1]{};
};

// Link occurrences by their final token. A lookup can include a tentative
// draft prefix in the key, never in the source. Bound work on common tokens
// without evicting a rare identifier near the beginning of a long prompt.
class SuffixIndex {
    struct Entry { int id, prev; };
    std::vector<Entry> tokens_;
    std::array<int,16384> head_{};
    static unsigned bucket(int id) { return unsigned(id)%16384; }
public:
    static bool text(int id) { return unsigned(id) < 120000; }
    int size() const { return int(tokens_.size()); }

    void reset(const int* prompt, int n) {
        head_.fill(0);
        tokens_.clear();
        append(prompt,n);
    }

    void append(const int* ids, int n) {
        if (n < 0 || n > 1048576-size() || (n && !ids))
            throw std::invalid_argument("suffix history");
        for (int i = 0; i < n; ++i) {
            int& end = head_[bucket(ids[i])];
            tokens_.push_back({ids[i],end});
            end = size();  // 1-based: zero ends the list
        }
    }

    SuffixMatch span(const int* key, int n) const {
        SuffixMatch m;
        const int last = key[n-1];
        if (!text(last)) return m;
        int probes = 32;
        for (int end = head_[bucket(last)]; end && probes--; end = tokens_[end-1].prev) {
            if (end == size() || !text(tokens_[end].id)) continue;
            int k = 0;
            while (k < 24 && end > k) {
                int id = tokens_[end-1-k].id;
                if (!text(id) || id != (k < n ? key[n-1-k] : tokens_[size()+n-1-k].id)) break;
                ++k;
            }
            if (!k || k < m.order) continue;
            if (k > m.order) {
                m.order = k;
                m.count = 1;
                m.n = 0;
                while (m.n < queries && end+m.n < size() && text(tokens_[end+m.n].id)) {
                    m.ids[m.n] = tokens_[end+m.n].id;
                    ++m.n;
                }
                m.shared = m.n;
            } else {
                ++m.count;
                int j = 0;
                while (j < m.shared && end+j < size() && tokens_[end+j].id == m.ids[j]) ++j;
                m.shared = j;
            }
        }
        if (m.count < 2) m.shared = 0;
        return m;
    }

    SuffixMatch lookup(int anchor) const {
        auto m = span(&anchor,1);
        return m.order >= 3 ? m : SuffixMatch{};
    }
};

// Entry i forecasts ALL i+1 verifier rows (including rejects). Replace with
// causal prefix estimates from prior routes/timings, never this round's oracle.
// lambda = sum(commits)/sum(wall ms) on replay; already-paid draft is common.
struct VerifyCost {
    double tokens_per_ms, bytes_per_ms = 46.4443e6;  // L1 DDR proxy, not wall
    double cold_bytes[block]{}, other_ms[block]{};
    double wall_ms[block]{};  // includes overlapped cold work
    double committed = 0, elapsed_ms = 0;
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

    double verify(int i) const {
        return wall_ms[i] > 0 ? wall_ms[i] : other_ms[i]+cold_bytes[i]/bytes_per_ms;
    }

    // Compare entire runs, not the average of a fast and a slow round.
    double rate(double reward, double ms) const {
        return (committed+reward)/(elapsed_ms+ms);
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

// Per request. The next call has no logits yet: use only the completed
// draft's first-slot confidence and its realized bonus. A skipped call
// supplies no label. Probe again after a short, bounded dry spell.
struct SpanGate {
    double bonus = 1, confidence = 1;
    int misses = 0, skipped = 0;

    void observe(int extra, float w, double logp, bool first_hit) {
        bonus = .5*bonus + .5*std::min(extra,3);
        confidence = .5*confidence + .5*std::sqrt(w*std::exp(std::min(0.,logp)));
        misses = first_hit ? 0 : misses+1;
        skipped = 0;
    }

    bool skip(const VerifyCost& cost, const SuffixMatch& m) {
        if (misses < 2 || m.order >= 3 || skipped >= std::min(3,misses-1)) return false;
        // Relative to an undrafted anchor, charge the launch and the
        // first extra verifier row, not the whole K2 pass again.
        double premium = cost.draft_ms + std::max(0.,cost.verify(1)-cost.verify(0));
        if ((bonus+.25*confidence)*cost.verify(0) >= premium) return false;
        ++skipped;
        return true;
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
    bool gated = false;
    int injected = 0;            // verifier rows supplied by a history span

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

// Stop at the end of the identifier, not the end of the source line.
// One ambiguous token such as "_in" needs corroboration before copying.
inline int identifier(const Piece* pieces, int last, const SuffixMatch& s) {
    if (!pieces || !s.n || pieces[last] == Piece::other || pieces[last] == Piece::han)
        return 0;
    int n = 0, limit = s.count > 1 ? s.shared : s.n;
    bool snake = pieces[last] == Piece::snake;
    while (n < limit) {
        auto p = pieces[s.ids[n]];
        if (p != Piece::attached && p != Piece::snake) break;
        snake |= p == Piece::snake;
        ++n;
    }
    return snake || s.order >= 2 || s.shared ? n : 0;
}

// Hy4.1 end-think, tool_call(s) and argument delimiters. These are
// ordinary, verifiable rows, not EOS, media placeholders or padding.
// Keep them out of the suffix copier and the relaxed prose policy.
inline bool protocol(int id) {
    return id == 120030 || (id >= 120033 && id <= 120036) ||
           (id >= 120040 && id <= 120043);
}

// Score the best LC path at *each* depth, not a truncation of the
// depth-seven winner. Beam prefixes may differ. Prefix survival is a
// tempered joint probability, not a product of unrelated beam winners.
template<class Draft, class Prior>
HybridPlan span_plan(const SuffixIndex& history, int anchor, const VerifyCost& cost,
                     Draft&& draft, int limit, bool bypass, const Piece* pieces,
                     const Prior& prior, SpanGate* gate = nullptr) {
    HybridPlan out;
    out.ids[0] = anchor;
    if (limit == 1 || !(SuffixIndex::text(anchor) || protocol(anchor))) return out;
    auto m = history.span(out.ids,1);
    out.order = m.order;
    out.shared = m.shared;
    int copy = m.count == 1 && m.order >= 6 ? m.n : m.order >= 3 ? m.shared : 0;
    if (copy < 3) copy = identifier(pieces,anchor,m);
    if (bypass && copy >= 3) {
        out.injected = std::min(copy,limit-1);
        std::copy_n(m.ids,out.injected,out.ids+1);
        out.rows += out.injected;
        return out;
    }

    if (gate && !copy && !protocol(anchor) && gate->skip(cost,m)) {
        out.gated = true;
        return out;
    }
    auto d = draft(anchor);
    out.drafted = true;
    auto rate = [&](int q, double reward) {
        return cost.rate(reward,cost.draft_ms+cost.verify(q));
    };
    double best = rate(0,1), reward = 1;
    for (int q = 1; q < limit; ++q) {
        const auto& path = d.winner[q-1];
        int id = path.ids[q-1];
        if (!(SuffixIndex::text(id) || (d.beam == 1 && protocol(id))) || !std::isfinite(path.logp)) break;
        // Discount saturated LC peaks after actual misses in the same
        // confidence band, including the label at a clipped boundary.
        // On free-form text, saturated confidence often survives a wrong
        // first token. Charge the full empirical prior before buying its tail.
        double survival = std::exp((d.prose ? 1.75 : 1.2)*path.logp);
        bool agrees = m.order >= 2;
        for (int j = 0; j < q; ++j) {
            agrees = agrees && j < m.n && path.ids[j] == m.ids[j];
            double p = prior(j,path.confidence[j],agrees);
            survival *= d.prose ? p : std::sqrt(p);
        }
        reward += survival;
        double score = rate(q,reward);
        if (score > best) {
            best = score;
            out.rows = q+1;
            std::copy_n(path.ids,q,out.ids+1);
        }
    }

    // Look up continuations even *inside* an LC proposal. Two matching
    // pieces can recover a split identifier. On disagreement discard the
    // entire dependent LC tail; no sibling ever enters a linear KV cache.
    for (int i = 0; i < out.rows && i+1 < limit; ++i) {
        auto s = i ? history.span(out.ids,i+1) : m;
        if (!s.n) continue;
        if (i+1 < out.rows && out.ids[i+1] == s.ids[0]) {
            ++out.agreement;
            continue;
        }
        int n = s.count > 1 ? s.shared : s.n;
        int name = identifier(pieces,out.ids[i],s);
        if (!n || (!name && s.order < 2)) continue;
        bool consensus = s.count > 1 && s.order >= 3;
        bool strong = s.order >= 5 || consensus || name;
        if (name && s.order < 5 && !consensus) n = name;
        bool extend = i+1 == out.rows;
        if (!strong && !(extend && i && (s.order >= 3 || s.shared))) continue;
        if (!extend) {
            float prev = i ? d.winner[i-1].logp : 0;
            if (d.winner[i].logp-prev > (consensus || name ? -.35f : -1.2f)) continue;
        }
        out.order = s.order;
        out.shared = s.shared;
        out.injected = std::min({n,limit-1-i,strong ? queries : 1});
        std::copy_n(s.ids,out.injected,out.ids+i+1);
        out.rows = i+1+out.injected;
        break;
    }
    return out;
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
