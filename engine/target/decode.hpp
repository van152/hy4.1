#pragma once

#include "state.hpp"
#include "sampling.hpp"
#include "peer_gap.hpp"
#include "engram_batch.hpp"
#include "../prefill/history.hpp"
#include <cstdlib>
#include <cstring>
#include "../kernels/moe.hpp"
#include "../runtime/hybrid.hpp"
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>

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
    bool leaf_hit = false, rescued = false;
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

struct PhraseScore {
    float gap, nll;
    int rank;
};

// Only the first deviation can be rescued. Charge its log-odds gap
// plus uncertainty. One very strong hit can repay a near tie; otherwise
// require a longer run. Never count the unproposed bonus row.
inline bool rescue(const runtime::HybridPlan& plan, const Round& r, int j,
                   const PhraseScore* scores, const runtime::Piece* words, const uint8_t* groups) {
    if (j+2 >= plan.rows) return false;
    int id = plan.ids[j+1], best = r.predictions[j];
    if (!groups[id] || groups[id] != groups[best] ||
        !runtime::prose(words[id]) || words[id] != words[best]) return false;
    auto s = scores[j];
    if (s.rank < 1 || s.rank > 3 || !(s.gap <= 1.5f && s.nll <= 2.3f)) return false;
    float debt = s.gap+.25f*s.nll;
    for (int t = j+1; t+1 < plan.rows; ++t) {
        if (plan.ids[t+1] != r.predictions[t] || scores[t].nll > 1.f) break;
        debt -= .85f-scores[t].nll;
        if (debt <= 0 && (t >= j+2 || (s.rank <= 2 && scores[t].nll < .15f))) return true;
    }
    return false;
}

struct DecodePolicy {
    float cold = 0, tail = 0, row_ms = 4;
    float local = .12f, peer = .035f;
    bool fast = false, phrase = false;
    int unrestricted = 12;
    float reuse = 0;
    bool agent = false, all_widths = false;
    float auto_prune = 0;
    runtime::DraftMode draft_mode = runtime::DraftMode::standard;
    int wide_warmup = 6;
    bool agent_heat = false;
    bool pace_vii = false;
    bool agent_io = false, agent_reuse = false;

    // A turn may end reasoning in the middle of a verified block. Adjust
    // subsequent routing only, never on a rejected draft or the prompt.
    void committed(const int* ids, int n) {
        constexpr int end_think = 120030;
        if (!agent_heat || std::find(ids,ids+n,end_think) == ids+n) return;
        local = .11f; peer = .05f; cold = .28f; tail = .32f;
        unrestricted = 12; reuse = 0;
        agent_heat = false;
    }
};

// The launcher owns one synchronous decode at a time. Routing and score
// requests belong to the turn, not the model (which can change profiles).
struct DecodeScope {
    inline static thread_local DecodeScope* current = nullptr;
    DecodeScope* previous = current;
    DecodePolicy policy;
    PhraseScore* scoring = nullptr;
    const SampleBatch* sampling = nullptr;
    std::unique_ptr<PeerGap> peer_gap;
    std::unique_ptr<EngramBatch> reads;
    EngramBatch* engram_batch() {
        if (!policy.agent_io) return nullptr;
        if (!reads) {
            reads = std::make_unique<EngramBatch>();
            if (policy.agent_reuse && tile.prompt) reads->prompt_size = tile.prompt->size();
        }
        return reads.get();
    }
    prefill::PromptTile tile;
    double router_us = 0, peer_us = 0;
    explicit DecodeScope(DecodePolicy p) : policy(p) { current = this; }
    ~DecodeScope() { current = previous; }
    DecodeScope(const DecodeScope&) = delete;
};

struct Generation {
    double router_us = 0, peer_us = 0;
    std::vector<int> tokens;
    std::vector<Round> rounds;
    double prefill_us = 0, decode_us = 0;
    int bulk_rows = 0, bulk_chunks = 0;
    int phrase_checks = 0;
    size_t panel_bytes = sizeof(Expert);
    unsigned vii_markers = 0;
    unsigned io_bulk = 0, io_short = 0;
    size_t gathered = 0, reused = 0;
    double prompt_io_wait_us = 0;
    bool cancelled = false;
    bool think_capped = false;
};

std::vector<runtime::Piece> word_classes(const std::string& model);

using Draft = std::function<runtime::Proposal(int,const runtime::TargetPrefix&,double*)>;
struct Options {
    DecodePolicy policy;
    Sampling sampling;
    int think_limit = 0;
    runtime::DraftPath draft_path = runtime::DraftPath::direct;
    bool adaptive = true, pre_norm = false, audit = false, cascade = false, leaf_swap = false;
    // Called only after a complete append and rewind. Empty span = prefill
    // checkpoint. Return false to drain without publishing this request's tip.
    std::function<bool(const int*,int)> progress;
    bool retain_prompt = false;
    bool trace_appends = false;
    bool span = false;
    float margin = 0;
    const runtime::Piece* words = nullptr;
    const uint8_t* groups = nullptr;
    bool online_width = false;
    bool bypass = false;
    bool wall_width = false;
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

// A verifier sample covers the whole critical path. Shared projections,
// local work, the VII return and CPU panels overlap differently per layer;
// summing their counters (or subtracting cpu_us) misprices the next row.
struct VerifyWall {
    // oak-direct, Q8 1250/4150, graph construction excluded. K>=5
    // now uses matrix projections on every fast text workload.
    static constexpr double seed[max_batch] = {31,34.5,39,44,47,50,53,57};
    double scale = 1;
    double residual[max_batch]{};
    bool slow = false;

    double estimate(int i) const {
        return seed[i]*scale*(1+residual[i]);
    }
    void observe(const Round& r) {
        // Ignore multi-append siblings and one-time graph construction.
        // Both still count in committed throughput.
        if (r.leaf_hit || r.stats.graph_build_us || !(r.verify_us > 0)) return;
        int i = int(r.predictions.size())-1;
        double ratio = r.verify_us/(1000*seed[i]);
        // Transfer context/placement changes to unseen K, but keep a
        // correction for a width's own graph and projection kernels.
        // A single AIO stall should not reprice all widths. Let consecutive
        // slow samples track a real slowdown at the original EMA rate.
        double delta = ratio/scale-1-residual[i];
        double error = std::clamp(delta,-.4,slow ? .4 : .08);
        slow = delta > .08;
        scale *= 1+.15*error;
        residual[i] = std::clamp(.95*residual[i]+.15*error,-.25,.25);
    }
};

// Seed from short HOT runs. These are forecasts, not a calibrated latency
// model. Learn unique host panels per *attempted* extra row, including rejects.
// Estimate opportunity cost from committed throughput, excluding prefill.
struct Forecast {
    // A timing-dependent K change can switch projection arithmetic and route reuse.
    // On Agent turns learn panel counts and hits, but keep the cost clocks fixed.
    bool clock_free = false;
    double one = 300, extra = 200, price = .017, draft_ms = 4;
    void panels(size_t jobs, int rows) {
        if (rows == 1) one = .75*one + .25*jobs;
        else extra = .75*extra + .25*std::clamp((jobs-one)/(rows-1),0.,double(routes*41));
    }
    OnlinePrior prior;
    double panel_ms = .14, fixed_ms = 40, row_ms = 4;
    void timing(const StepStats& s, int rows, double us) {
        if (clock_free || s.graph_build_us) return;
        if (s.cold_jobs && s.cpu_us > 0)
            panel_ms = .75*panel_ms + .25*s.cpu_us/(1000*s.cold_jobs);
        if (us > s.cpu_us)
            fixed_ms = .75*fixed_ms + .25*std::max(1.,(us-s.cpu_us)/1000-row_ms*(rows-1));
    }
    runtime::VerifyCost cost(size_t panel_bytes, bool online = false) const {
        runtime::VerifyCost c(price,1);
        c.maximize_rate = online;
        if (online) c.bytes_per_ms = panel_bytes/panel_ms;
        c.draft_ms = draft_ms;
        for (int i = 0; i < max_batch; ++i) {
            c.cold_bytes[i] = (one+i*extra)*panel_bytes;
            c.other_ms[i] = online ? fixed_ms+row_ms*i : 6*i;
        }
        return c;
    }
    void observe(const Round& r, bool online) {
        panels(r.stats.cold_jobs,int(r.predictions.size()));
        if (online) {
            prior.observe(r);
            // A sibling is a separate append, not another packed row.
            if (!r.leaf_hit) timing(r.stats,int(r.predictions.size()),r.verify_us);
        }
        if (clock_free) return;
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
    const auto& sampling = opt.sampling;
    if (opt.think_limit && (!sampling.active() || opt.think_limit < 0 || opt.think_limit >= count ||
                            prompt.back() != 120029))
        throw std::invalid_argument("invalid reasoning budget");
    if (!sampling.valid() || (sampling.active() && (opt.audit || opt.trace_appends)))
        throw std::invalid_argument("invalid sampling or incompatible greedy audit");
    output.reserve(count);
    result.rounds.reserve(count-1);
    // Every backend must classify all exact rows before commit, even
    // rejected suffixes. Never let a short packet reach plan.accepted().
    int append_id = 0;
    auto greedy = [&](const std::vector<int>& ids, StepStats& stats, Round* round = nullptr,
                      bool sibling = false) {
        std::vector<int> top;
        if (!sampling.active() && round && !sibling && opt.margin > 0 && round->drafted && ids.size() > 1 &&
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
            if (!opt.retain_prompt) target.rewind(0);
            result.cancelled = true;
        }
        return !result.cancelled;
    };
    DecodeScope scope(opt.policy);
    Forecast forecast;
    forecast.clock_free = opt.policy.agent;
    forecast.row_ms = opt.policy.row_ms;
    // Bulk prefill supplies no decode samples. Keep the wide Agent
    // prior, but don't charge 200 extra CPU panels for the first draft.
    if (opt.policy.agent && target.chunk_size()) forecast.extra = 45;
    DraftGate gate;
    VerifyWall wall;
    runtime::SpanGate feedback;
    auto started = Clock::now();
    // One producer for every physical row. A full bulk tip includes its own
    // post-norm capture and recall; never rewind a ring to replay that row.
    const int chunk = target.chunk_size();
    if (chunk && opt.policy.agent_heat) {
        const char* flag = std::getenv("HY4_AGENT_PIPE");
        if (flag && std::strcmp(flag,"0") && std::strcmp(flag,"1"))
            throw std::invalid_argument("HY4_AGENT_PIPE: 0 | 1");
        if (!flag || *flag == '1') scope.tile.prompt = &prompt;
    }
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
        if (final) output.push_back(sample_first(logits.data(),sampling,sampling.draw(0)));
        if (!publish(final ? 1 : 0)) return result;
    }
    scope.tile = {};
    for (size_t i = target.length(); i < prompt.size(); i += max_batch) {
        auto end = std::min(prompt.size(),i+max_batch);
        StepStats stats;
        auto begin = Clock::now();
        std::vector<int> ids;
        if (sampling.active() && end == prompt.size()) {
            auto logits = target.append({prompt.begin()+i,prompt.begin()+end},nullptr,{},&stats);
            if (logits.size() != runtime::vocab*(end-i)) throw std::logic_error("missing prefill logits");
            ids.push_back(sample_first(logits.data()+runtime::vocab*(end-i-1),sampling,sampling.draw(0)));
        } else ids = greedy({prompt.begin()+i,prompt.begin()+end},stats);
        forecast.panels(stats.cold_jobs,int(end-i));
        if (opt.online_width) forecast.timing(stats,int(end-i),us(begin));
        if (end == prompt.size()) output.push_back(ids.back());
        if (!publish(int(output.size()))) return result;
    }
    scope.policy.committed(output.data(),int(output.size()));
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
        if (opt.wall_width) {
            cost.committed = output.size()-1;  // token one belongs to prefill
            cost.elapsed_ms = std::chrono::duration<double,std::milli>(begin-started).count();
            for (int i = 0; i < max_batch; ++i) cost.wall_ms[i] = wall.estimate(i);
        }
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
                                      forecast.prior,opt.wall_width && opt.bypass ? &feedback : nullptr);
            r.injected = plan.injected;
            r.bypassed = plan.gated || (r.injected && !r.drafted);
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
        // A greedy boundary at a synonym would leave no following row
        // with which to verify the phrase. Buy at most two rows when LC
        // already puts most of the next token's mass on one continuation.
        const bool prose = !sampling.active() && opt.policy.phrase && opt.groups && opt.words &&
                           opt.margin == 0 && opt.span && r.beam == 1;
        if (prose && r.drafted && !r.injected) {
            for (int i = std::max(1,plan.rows-1); i <= plan.rows && i+1 < cap; ++i) {
                int id = proposal.ids[i-1], next = proposal.ids[i];
                if (!runtime::SuffixIndex::text(id) || !runtime::SuffixIndex::text(next) ||
                    !opt.groups[id] || !(r.logp[i]-r.logp[i-1] >= -.35f)) continue;
                plan.ids[i] = id;
                plan.ids[i+1] = next;
                plan.rows = i+2;
                break;
            }
        }
        r.budget = plan.rows;
        if (!r.drafted && plan.rows > 1)
            std::copy(plan.ids+1,plan.ids+plan.rows,r.draft.ids);
        if (plan.rows > 1 && r.beam > 1 && !r.injected) {
            r.draft = proposal.winner[plan.rows-2];
            if (opt.leaf_swap && !sampling.active()) r.leaf_slot = plan.swap_leaf(proposal);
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
        scope.router_us = scope.peer_us = 0;
        auto verify = Clock::now();
        PhraseScore scores[max_batch]{};
        bool phrase = prose && plan.rows >= 3 &&
                      std::any_of(plan.ids+1,plan.ids+plan.rows-1,[&](int id){ return opt.groups[id]; });
        result.phrase_checks += phrase;
        scope.scoring = phrase ? scores : nullptr;
        // Deterministic draft = point mass. Draw from the target at each
        // hypothetical prefix; equality accepts, the first mismatch is the
        // correction. Draws past it are discarded, not consumed.
        std::optional<SampleBatch> batch;
        if (sampling.active()) scope.sampling = &batch.emplace(sampling,output,plan.ids,plan.rows);
        r.predictions = greedy({plan.ids,plan.ids+plan.rows},r.stats,&r);
        scope.sampling = nullptr;
        scope.scoring = nullptr;

        // Proposals exclude EOS. The last emitted token (correction or
        // bonus) is the next pending anchor, not a cached input this round.
        r.committed = 1+plan.accepted(r.predictions.data());
        // Budget is an explicit constraint on the *live* target path.
        // Never edit an already-published block, or let a rejected suffix
        // close reasoning. The closing token is the next pending anchor.
        if (opt.think_limit) {
            constexpr int close = 120030;
            int j = opt.think_limit-int(output.size());
            if (j >= 0 && j < r.committed && r.predictions[j] != eos &&
                std::find(output.begin(),output.end(),close) == output.end() &&
                std::find(r.predictions.begin(),r.predictions.begin()+j+1,close) == r.predictions.begin()+j+1) {
                r.predictions[j] = close;
                r.committed = j+1;
                result.think_capped = true;
            }
        }
        if (phrase && rescue(plan,r,r.committed-1,scores,opt.words,opt.groups)) {
            r.rescued = true;
            r.relaxed = 1;
        }
        if (r.relaxed) {
            ++r.committed;
            while (r.committed < plan.rows && plan.ids[r.committed] == r.predictions[r.committed-1])
                ++r.committed;
        }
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
        result.router_us += scope.router_us;
        result.peer_us += scope.peer_us;
        history.append(plan.ids,r.committed);
        output.insert(output.end(),plan.ids+1,plan.ids+r.committed);
        output.push_back(r.predictions[r.committed-1]);
        if (target.length() != int(prompt.size()+output.size()-1) || target.length() != history.size())
            throw std::logic_error("broken speculative prefix");
        scope.policy.committed(output.data()+output.size()-r.committed,r.committed);
        r.wall_us = us(begin);
        forecast.observe(r,opt.online_width);
        if (opt.wall_width) {
            wall.observe(r);
            if (opt.bypass && r.drafted && !r.injected && !r.relaxed && !r.leaf_hit)
                feedback.observe(r.committed-1,r.greedy.confidence[0],r.logp[0],
                                 r.greedy.ids[0] == r.predictions[0]);
        } else if (opt.online_width && opt.bypass) gate.observe(r);
        if (!publish(r.committed)) break;
    }
    if (scope.peer_gap) result.vii_markers = scope.peer_gap->finish();
    if (scope.reads) {
        result.io_bulk = scope.reads->bulk.load();
        result.io_short = scope.reads->short_rows.load(); // includes small prompt tails
        result.gathered = scope.reads->gathered;
        result.reused = scope.reads->reused;
        result.prompt_io_wait_us = scope.reads->wait_us;
        scope.reads.reset();
    }
    result.decode_us = us(started);
    return result;
} catch (...) {
    // A failed draft, ACK callback, or output validation is not a reusable
    // commit, even if the last kernel itself completed successfully.
    target.rewind(0);
    throw;
}

} // namespace hy4::target
