#pragma once

#include "state.hpp"
#include "../kernels/moe.hpp"
#include "../runtime/hybrid.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace hy4::target {

constexpr int eos = 120025;
static_assert(max_batch == runtime::block);

// CLI evidence is captured before a rewind or another append can replace top1.
struct AppendTrace {
    int id, position, device;
    uint64_t epoch;
    bool sibling;
    std::vector<int> ids, argmax;
};

struct Round {
    int position, anchor, committed;
    runtime::Chain draft{}, pre_norm{}, greedy{};
    int beam = 1, budget = 1, leaf_slot = -1, sibling = -1;
    bool leaf_hit = false, clipped_hit = false;
    float veto_confidence = 0;
    bool drafted = false, audited = false, bypassed = false;
    int suffix_order = 0, shared = 0, agreement = 0;
    int proposed_rows = 1, pruned_rows = 0, injected = 0, relaxed = 0;
    std::array<float,runtime::queries> logp{};
    double screen_us = 0;
    std::vector<int> predictions;
    std::vector<AppendTrace> appends;
    StepStats stats;
    double forecast_bytes = 0, price = 0, draft_us = 0, readback_us = 0, verify_us, wall_us;
};

// greedy() is also used for prompt tiles. Mark only a speculative main
// append, never prefill, serial decode, a sibling or a standalone API call.
// The pointer is borrowed only by the synchronous target/routing thread.
struct VerifyBlock {
    inline static thread_local Round* current = nullptr;
    Round* previous = current;
    explicit VerifyBlock(Round& r) { current = &r; }
    VerifyBlock(const VerifyBlock&) = delete;
    VerifyBlock& operator=(const VerifyBlock&) = delete;
    ~VerifyBlock() { current = previous; }
    static Round* active(const StepStats* stats) {
        return current && stats == &current->stats ? current : nullptr;
    }
};

struct Generation {
    std::vector<int> tokens;
    std::vector<Round> rounds;
    double prefill_us = 0, decode_us = 0;
    int bulk_rows = 0, bulk_chunks = 0;
    size_t panel_bytes = sizeof(Expert);
    bool cancelled = false;
};

std::vector<runtime::Piece> word_classes(const std::string& model);

using Draft = std::function<runtime::Proposal(int,const runtime::TargetPrefix&,double*)>;
struct Options {
    bool adaptive = true, pre_norm = false, audit = false, cascade = false, leaf_swap = false;
    // Called only after a complete append and rewind. Empty span = prefill
    // checkpoint. Return false to drain without publishing this request's tip.
    std::function<bool(const int*,int)> progress;
    bool trace_appends = false;
    bool span = false;
    float margin = 0;
    const runtime::Piece* words = nullptr;
    bool online_width = false;
    bool bypass = false;
};

inline runtime::TargetPrefix prefix(const Capture& c, bool pre_norm = false) {
    auto h = pre_norm ? c.collapsed : c.hidden;
    if (!h || c.k < 1 || c.k > max_batch || c.length < c.k)
        throw std::logic_error("no committed target row");
    runtime::TargetPrefix p{h+(c.k-1)*runtime::width,c.length,{},{}};
    p.lease = c.lease;
    p.device = c.device;
    p.rope_delta = c.rope_delta;
    for (size_t i = 0; i < runtime::shared_layers.size(); ++i) {
        int l = runtime::shared_layers[i];
        p.kv[i] = c.kv[l];
        p.selected[i] = c.selected[l];
    }
    p.validate();
    return p;
}

// The confidence head is not a calibrated conditional acceptance rate.
// Shrink a conservative prior toward recent outcomes within each band.
// Train only on target predictions along the greedy proposal's own prefix.
struct OnlinePrior {
    double suffix = .95;
    double hits[3]{}, seen[3]{};
    static int band(float w) { return w < .65f ? 0 : w < .95f ? 1 : 2; }
    double operator()(int, float w, bool agrees) const {
        int b = band(w);
        double p = (6.*w*w+hits[b])/(6.+seen[b]);
        return agrees ? std::max(p,.9) : p;
    }
    void observe(const Round& r) {
        if (!r.drafted || r.injected || r.relaxed) return;
        // The final committed prediction is a valid label even when width
        // was clipped. Never train on predictions after the first mismatch.
        for (int i = 0; i < std::min(r.committed,runtime::queries); ++i) {
            int b = band(r.greedy.confidence[i]);
            bool hit = r.greedy.ids[i] == r.predictions[i];
            hits[b] = .9*hits[b]+hit;
            seen[b] = .9*seen[b]+1;
            if (!hit) break;
        }
    }
};

// Per request, before paying for DFly. Estimate *extra* tokens delivered
// per call (a draft narrowed to K1 also costs time). Two misses after
// AL=2 reduce the EWMA to 0.25. Never learn misses from skipped calls.
struct DraftGate {
    double bonus = 1;
    int remaining = 0, delay = 4;

    void observe(const Round& r) {
        if (!r.drafted) return;
        bonus = .5*bonus + .5*(r.committed-1);
        if (r.committed > 1) delay = 4;
        if (bonus <= .25) {
            remaining = delay;
            delay = std::min(16,2*delay);
        }
    }

    bool skip(const runtime::SuffixIndex& history, int anchor) {
        if (!remaining || !runtime::SuffixIndex::text(anchor)) return false;
        --remaining;
        // The hybrid planner can verify a repeated suffix without DFly.
        auto match = history.lookup(anchor);
        return match.order < 6 || match.shared < 3;
    }
};

// Seed from short HOT runs. These are forecasts, not a calibrated latency
// model. Learn unique host panels per *attempted* extra row, including rejects.
// Estimate opportunity cost from committed throughput, excluding prefill.
struct Forecast {
    double one = 300, extra = 200, price = .017, draft_ms = 4;
    void panels(size_t jobs, double rows) {
        if (rows == 1) one = .75*one + .25*jobs;
        else extra = .75*extra + .25*std::clamp((jobs-one)/(rows-1),0.,double(routes*41));
    }
    OnlinePrior prior;
    double panel_ms = .14, fixed_ms = 40;
    void timing(const StepStats& s, double rows, double us) {
        if (s.cold_jobs && s.cpu_us > 0)
            panel_ms = .75*panel_ms + .25*s.cpu_us/(1000*s.cold_jobs);
        if (us > s.cpu_us)
            fixed_ms = .75*fixed_ms + .25*std::max(1.,(us-s.cpu_us)/1000-4*(rows-1));
    }
    runtime::VerifyCost cost(size_t panel_bytes, bool online = false) const {
        runtime::VerifyCost c(price,1);
        c.maximize_rate = online;
        if (online) c.bytes_per_ms = panel_bytes/panel_ms;
        c.draft_ms = draft_ms;
        for (int i = 0; i < max_batch; ++i) {
            c.cold_bytes[i] = (one+i*extra)*panel_bytes;
            c.other_ms[i] = online ? fixed_ms+4*i : 6*i;
        }
        return c;
    }
    void observe(const Round& r, bool online) {
        // A vetoed row still paid for 10 of 41 MoEs. Do not charge its
        // panels to the K1 anchor when an entire suffix was cut.
        double rows = r.predictions.size()+r.pruned_rows*(10./41);
        panels(r.stats.cold_jobs,rows);
        if (online) {
            prior.observe(r);
            // A sibling is a separate append, not another packed row.
            if (!r.leaf_hit) timing(r.stats,rows,r.verify_us);
        }
        if (r.drafted) draft_ms = .75*draft_ms + .25*r.draft_us/1000;
        if (r.wall_us > 0)
            price = .75*price + .25*std::clamp(1000*r.committed/r.wall_us,.001,.1);
    }
};

// Backend has already matched and retained a strict prefix of prompt. Replay
// at least one row so the last logits, capture and recall are always fresh.
template<class Backend>
Generation drive(Backend& target, const std::vector<int>& prompt, int count,
                 const Draft& draft, const Options& opt) try {
    if (prompt.empty() || count <= 0 || size_t(target.length()) >= prompt.size() ||
        (opt.audit && !draft) || (opt.margin > 0 && !opt.words))
        throw std::invalid_argument("expected uncached prompt tail and positive count");
    using Clock = std::chrono::steady_clock;
    auto us = [](Clock::time_point start) {
        return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    };
    Generation result{};
    result.panel_bytes = target.cold_panel_bytes();
    auto& output = result.tokens;
    output.reserve(count);
    result.rounds.reserve(count-1);
    // Require one final prediction per live row, including rejected rows.
    // Only an explicitly screened suffix may be absent.
    int append_id = 0;
    auto greedy = [&](std::vector<int> ids, StepStats& stats, Round* round = nullptr,
                      bool sibling = false) {
        std::vector<int> top;
        if (round && !sibling && opt.margin > 0 && round->drafted && ids.size() > 1 &&
            std::any_of(ids.begin()+1,ids.end(),[&](int id){ return runtime::prose(opt.words[id]); })) {
            // One target pass. Keep true argmax for traces, separate from
            // a single optional near-tie on the live path.
            auto logits = target.append(ids,nullptr,{},&stats);
            top.assign(stats.top1.begin(),stats.top1.begin()+ids.size());
            int j = 0;
            while (j+1 < int(ids.size()) && ids[j+1] == top[j]) ++j;
            if (j+1 < int(ids.size())) {
                int id = ids[j+1], best = top[j];
                const float* row = logits.data()+j*runtime::vocab;
                if (runtime::prose(opt.words[id]) && opt.words[id] == opt.words[best] &&
                    row[best]-row[id] <= opt.margin &&
                    std::count_if(row,row+runtime::vocab,[&](float x){ return x > row[id]; }) <= 1)
                    round->relaxed = 1;
            }
        } else top = target.greedy(ids,&stats);
        if (round && !sibling && round->pruned_rows) {
            int live = round->proposed_rows-round->pruned_rows;
            if (live < 1 || live > int(ids.size()) || target.length() != round->position+live)
                throw std::logic_error("invalid screened prefix");
            ids.resize(live);
        }
        if (top.size() != ids.size() || std::any_of(top.begin(),top.end(),
                [](int id){ return unsigned(id) >= runtime::vocab; }))
            throw std::runtime_error("invalid target predictions");
        if (opt.trace_appends && round) {
            auto c = target.capture();
            c.lease.validate();
            if (c.k != int(ids.size()) || c.length != target.length())
                throw std::logic_error("inconsistent append capture");
            round->appends.push_back({++append_id,c.length-c.k,c.device,c.lease.version,sibling,
                                      ids,top});
        }
        return top;
    };
    auto publish = [&](int n) {
        if (opt.progress && !opt.progress(output.data()+output.size()-n,n)) {
            target.rewind(0);
            result.cancelled = true;
        }
        return !result.cancelled;
    };
    Forecast forecast;
    DraftGate gate;
    float veto_confidence = .90f;
    auto started = Clock::now();
    // One producer for every physical row. A full bulk tip includes its own
    // post-norm capture and recall; never rewind a ring to replay that row.
    const int chunk = target.chunk_size();
    while (chunk && size_t(target.length()) < prompt.size()) {
        auto i = prompt.begin()+target.length();
        int n = std::min(chunk,int(prompt.end()-i));
        int end = target.length()+n;
        bool final = size_t(end) == prompt.size();
        auto logits = target.prefill({i,i+n},final);
        if (target.length() != end || logits.size() != size_t(final ? runtime::vocab : 0))
            throw std::logic_error("incomplete prefill block");
        result.bulk_rows += n;
        ++result.bulk_chunks;
        if (final) output.push_back(best(logits.data()));
        if (!publish(final ? 1 : 0)) return result;
    }
    for (size_t i = target.length(); i < prompt.size(); i += max_batch) {
        auto end = std::min(prompt.size(),i+max_batch);
        StepStats stats;
        auto begin = Clock::now();
        auto ids = greedy({prompt.begin()+i,prompt.begin()+end},stats);
        forecast.panels(stats.cold_jobs,int(end-i));
        if (opt.online_width) forecast.timing(stats,int(end-i),us(begin));
        if (end == prompt.size()) output.push_back(ids.back());
        if (!publish(int(output.size()))) return result;
    }
    runtime::SuffixIndex history;
    history.reset(prompt.data(),int(prompt.size()));
    result.prefill_us = us(started);
    started = Clock::now();
    while (int(output.size()) < count && output.back() != eos) {
        auto begin = Clock::now();
        auto& r = result.rounds.emplace_back();
        r.position = target.length();
        r.anchor = output.back();
        int cap = std::min(max_batch,count-int(output.size()));
        auto cost = forecast.cost(result.panel_bytes,opt.online_width);
        runtime::Proposal proposal{};
        auto propose = [&](int anchor) {
            auto t = Clock::now();
            r.drafted = true;
            proposal = draft(anchor,prefix(target.capture(),!opt.audit && opt.pre_norm),&r.readback_us);
            r.greedy = r.draft = proposal;
            r.beam = std::max(1,proposal.beam);
            for (int i = 0; i < runtime::queries; ++i) r.logp[i] = proposal.winner[i].logp;
            r.draft_us = us(t);
            return proposal;
        };
        runtime::HybridPlan plan;
        plan.ids[0] = r.anchor;
        if (opt.audit) {
            // Identical serial anchor, KV, position, precision and selection.
            // No width censoring, and no extra target forward.
            propose(r.anchor);
            auto pre = draft(r.anchor,prefix(target.capture(),true),nullptr);
            r.pre_norm = pre;
            if (r.beam > 1) {
                r.draft = proposal.winner[runtime::queries-1];
                r.pre_norm = pre.winner[runtime::queries-1];
            }
            r.audited = true;
        } else if (draft && opt.span && opt.adaptive && !opt.cascade) {
            plan = runtime::span_plan(history,r.anchor,cost,propose,cap,opt.bypass,opt.words,
                                      forecast.prior);
            r.injected = plan.injected;
            r.bypassed = r.injected && !r.drafted;
        } else if (draft && opt.adaptive && !opt.cascade) {
            r.bypassed = opt.online_width && opt.bypass && cap > 1 && gate.skip(history,r.anchor);
            if (!r.bypassed) {
                plan = opt.online_width
                    ? runtime::hybrid(history,r.anchor,cost,propose,cap,forecast.prior)
                    : runtime::hybrid(history,r.anchor,cost,propose,cap);
            }
        } else if (draft && cap > 1) {
            auto d = propose(r.anchor);
            for (int i = 0; i < cap-1; ++i) {
                int id = d.ids[i];
                if (unsigned(id) >= runtime::vocab || id == eos || id == runtime::pad ||
                    id == 120120 || id == 120124) break;
                plan.ids[plan.rows++] = id;
            }
            plan.rerank(d);
        }
        r.budget = plan.rows;
        if (!r.drafted && plan.rows > 1)
            std::copy(plan.ids+1,plan.ids+plan.rows,r.draft.ids);
        if (plan.rows > 1 && r.beam > 1 && !r.injected) {
            r.draft = proposal.winner[plan.rows-2];
            if (opt.leaf_swap) r.leaf_slot = plan.swap_leaf(proposal);
            if (r.leaf_slot >= 0) {
                r.sibling = proposal.winner[plan.rows-2].sibling[r.leaf_slot];
                --plan.rows;  // reserve the last row for a sibling, never V+1
            }
        }
        r.suffix_order = plan.order;
        r.shared = plan.shared;
        r.agreement = plan.agreement;
        r.price = cost.tokens_per_ms;
        r.proposed_rows = plan.rows;
        r.veto_confidence = veto_confidence;
        if (opt.cascade && plan.rows > 1) {
            // The screen sees a read-only proposal. It may only shorten the
            // exact append, never write history or supply a committed token.
            auto t = Clock::now();
            int rows = target.screen(plan.ids,plan.rows);
            r.screen_us = us(t);
            if (rows < 1 || rows > plan.rows || target.length() != r.position)
                throw std::logic_error("invalid speculative screen");
            r.pruned_rows = plan.rows-rows;
            plan.rows = rows;
        }
        r.forecast_bytes = cost.cold_bytes[plan.rows-1];
        auto verify = Clock::now();
        {
            VerifyBlock block(r);
            r.predictions = greedy({plan.ids,plan.ids+plan.rows},r.stats,&r);
        }
        plan.rows = int(r.predictions.size());

        // Proposals exclude EOS. The last emitted argmax (correction or
        // bonus) is the next pending anchor, not a cached input this round.
        r.committed = 1+plan.accepted(r.predictions.data());
        if (r.relaxed) {
            ++r.committed;
            while (r.committed < plan.rows && plan.ids[r.committed] == r.predictions[r.committed-1])
                ++r.committed;
        }
        r.clipped_hit = r.pruned_rows && r.committed == plan.rows &&
                        r.predictions.back() == plan.ids[plan.rows];
        // Only a full match up to and including the challenged token
        // proves a false veto. Back off within this request, not globally.
        if (r.clipped_hit) veto_confidence *= .75f;
        if (r.committed < plan.rows) target.rewind(r.position+r.committed);
        // Lazy, ancestor-only verification: never present a sibling to
        // linear SWA, DSA or Engram as a descendant of the rejected branch.
        // A dead sibling costs no row. A hit uses exactly the reserved row.
        if (r.leaf_slot >= 0 && r.leaf_slot < plan.rows-1 &&
            r.leaf_slot == r.committed-1 && r.predictions[r.leaf_slot] == r.sibling) {
            auto sibling = greedy({r.sibling},r.stats,&r,true);
            r.leaf_hit = true;
            plan.ids[r.committed] = r.sibling;
            r.predictions.insert(r.predictions.begin()+r.committed,sibling.front());
            ++r.committed;
        }
        r.verify_us = us(verify);
        history.append(plan.ids,r.committed);
        output.insert(output.end(),plan.ids+1,plan.ids+r.committed);
        output.push_back(r.predictions[r.committed-1]);
        if (target.length() != int(prompt.size()+output.size()-1) || target.length() != history.size())
            throw std::logic_error("broken speculative prefix");
        r.wall_us = us(begin);
        forecast.observe(r,opt.online_width);
        if (opt.online_width && opt.bypass) gate.observe(r);
        if (!publish(r.committed)) break;
    }
    result.decode_us = us(started);
    if (const char* flag = std::getenv("HY4_BLOCK_STATS"); flag && std::string(flag) == "1") {
        size_t panels = 0, screened = 0, cut = 0, hits = 0;
        double screen = 0, cpu = 0, waits = 0;
        for (const auto& r : result.rounds) {
            panels += r.stats.cold_jobs;
            cpu += r.stats.cpu_us;
            waits += r.stats.wait_us;
            screened += r.screen_us > 0;
            screen += r.screen_us;
            cut += r.pruned_rows;
            hits += r.clipped_hit;
        }
        std::fprintf(stderr,"hy4 block: panels=%zu cpu_ms=%.1f wait_ms=%.1f screens=%zu "
                     "screen_ms=%.1f cut_rows=%zu clipped_hits=%zu\n",
                     panels,cpu/1000,waits/1000,screened,screen/1000,cut,hits);
    }
    return result;
} catch (...) {
    // A failed draft, ACK callback, or output validation is not a reusable
    // commit, even if the last kernel itself completed successfully.
    target.rewind(0);
    throw;
}

} // namespace hy4::target
