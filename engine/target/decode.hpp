#pragma once

#include "state.hpp"
#include "../kernels/moe.hpp"
#include "../runtime/hybrid.hpp"
#include <chrono>
#include <functional>
#include <memory>
#include <string_view>

#if __has_include(<jansson.h>)
#include <jansson.h>
#else
extern "C" {
struct json_t;
struct json_error_t;
json_t* json_load_file(const char*, size_t, json_error_t*);
void json_delete(json_t*);
json_t* json_object_get(const json_t*, const char*);
int json_unpack(json_t*, const char*, ...);
}
#endif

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

inline bool phrase_candidate(int id, const runtime::Piece* words, const uint8_t* groups) {
    return words[id].form != runtime::Piece::polarity &&
           (words[id].form >= runtime::Piece::period || groups[id]);
}

// One disagreement per append. Near-ties may use the target's correction
// on the proposed prefix; larger gaps need exact, low-surprisal successors.
inline bool rescue(const runtime::HybridPlan& plan, const Round& r, int j,
                   const PhraseScore* scores, const runtime::Piece* words, const uint8_t* groups) {
    if (j+1 >= plan.rows) return false;
    int id = plan.ids[j+1], best = r.predictions[j];
    using runtime::Piece;
    auto a = words[id], b = words[best];
    auto prev = words[plan.ids[j]], next = words[r.predictions[j+1]];
    if (!phrase_candidate(id,words,groups) || !phrase_candidate(best,words,groups) ||
        prev.form == Piece::polarity || next.form == Piece::polarity) return false;
    bool same = a.form && a.form == b.form;
    if (!same && (!groups[id] || groups[id] != groups[best])) return false;
    if (same && (a.form == Piece::period || a.form == Piece::colon)) {
        // Preserve the Chinese mark; only the trailing line breaks vary.
        if (prev != Piece::han || (next != Piece::han && next.form != Piece::line &&
                                   next.form != Piece::emphasis)) return false;
    } else if (same && a.form == Piece::stop) {
        // A dot in an identifier or decimal must not count as prose.
        if (prev != Piece::word || next.form != Piece::line ||
            j+2 >= plan.rows || plan.ids[j+2] != r.predictions[j+1]) return false;
    } else if (same && a.form == Piece::particle) {
        if (prev != Piece::han || (next.form != Piece::period && next.form != Piece::pause)) return false;
    } else if (a == Piece::other) {
        if (!same || b != Piece::other || !runtime::prose(prev) || prev != next) return false;
    } else if (!runtime::prose(a) || a != b || prev != a || next != a) return false;
    auto s = scores[j];
    if (s.rank < 1 || s.rank > 3 || !(s.gap <= 1.5f && s.nll <= 2.3f)) return false;
    bool tie = s.rank <= 2 && s.gap <= .4f && s.nll <= 1.6f;
    float debt = s.gap+.15f*s.nll;
    for (int t = j+1; t+1 < plan.rows; ++t) {
        if (plan.ids[t+1] != r.predictions[t] || !(scores[t].nll <= 1.f)) break;
        debt -= 1.2f-scores[t].nll;
        if (debt <= 0) return true;
    }
    return tie;
}

struct DecodePolicy {
    float cold = 0, tail = 0, row_ms = 4;
    float local = .12f, peer = .035f;
    bool fast = false, phrase = false;
    int unrestricted = 12;
    float reuse = 0;
};

// The launcher owns one synchronous decode at a time. Routing and score
// requests belong to the turn, not the model (which can change profiles).
struct DecodeScope {
    inline static thread_local DecodeScope* current = nullptr;
    DecodeScope* previous = current;
    DecodePolicy policy;
    PhraseScore* scoring = nullptr;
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
    bool cancelled = false;
};

std::vector<runtime::Piece> word_classes(const std::string& model);

// Supplement the CLI's word classes with small, closed sets of whole
// ByteLevel pieces. Resolve spellings against the active checkpoint.
inline std::vector<runtime::Piece> word_classes(const char* path) {
    std::string model(path);
    auto words = word_classes(model);
    std::unique_ptr<json_t,decltype(&json_delete)> doc(
        json_load_file((model+"/tokenizer.json").c_str(),0,nullptr),json_delete);
    auto tok = doc ? json_object_get(doc.get(),"model") : nullptr;
    auto vocab = tok ? json_object_get(tok,"vocab") : nullptr;
    if (!vocab) throw std::runtime_error("missing tokenizer vocabulary");

    unsigned char group = runtime::Piece::first_alias;
    auto add = [&](std::initializer_list<std::string_view> forms, unsigned char tag = 0) {
        if (!tag) tag = group++;
        for (auto s : forms) {
            std::string key;
            for (unsigned char b : s) {
                int c = b < 33 ? b+256 : b == 173 ? 323 : b >= 127 && b <= 160 ? b+162 : b;
                if (c < 128) key += char(c);
                else {
                    key += char(0xc0 | (c>>6));
                    key += char(0x80 | (c&63));
                }
            }
            int id;
            auto entry = json_object_get(vocab,key.c_str());
            if (entry && !json_unpack(entry,"i",&id) && runtime::SuffixIndex::text(id))
                words[id].form = tag;
        }
    };
    add({"不","没","没有","未","非","无","别","并非","不是","不能","不会","不过",
         " not"," never"," no"," cannot"," without"," neither"," nor","n't"},runtime::Piece::polarity);
    add({"\n","\n\n"},runtime::Piece::line);
    add({"**"},runtime::Piece::emphasis);
    add({"，","；"},runtime::Piece::pause);
    add({"。","。\n","。\n\n"},runtime::Piece::period);
    add({"！","！\n","！\n\n"});
    add({"：","：\n","：\n\n"},runtime::Piece::colon);
    add({" —"," –"});
    add({".",".\n",".\n\n"},runtime::Piece::stop);
    add({"呀","啊"},runtime::Piece::particle);
    add({"与","和","及","以及"});
    add({"来说","而言"});
    add({"我们","咱们"});
    add({"特别是","尤其是"});
    add({"正好","刚好","恰好"});
    add({"叫作","称作","称为","叫做"});
    add({"也叫","又称"});
    add({"举个例子","比如说","例如","比如"});
    add({"换句话说","也就是说","就是说"});
    add({"但是","但","然而"});
    add({"接下来","随后","接着","然后"});
    add({"现在","如今"});
    add({" especially"," particularly"});
    add({" tiny"," small"});
    add({" normally"," typically"," usually"," generally"});
    return words;
}

using Draft = std::function<runtime::Proposal(int,const runtime::TargetPrefix&,double*)>;
struct Options {
    DecodePolicy policy;
    bool adaptive = true, pre_norm = false, audit = false, cascade = false, leaf_swap = false;
    // Called only after a complete append and rewind. Empty span = prefill
    // checkpoint. Return false to drain without publishing this request's tip.
    std::function<bool(const int*,int)> progress;
    bool trace_appends = false;
    bool span = false;
    float margin = 0;
    const runtime::Piece* words = nullptr;
    const uint8_t* groups = nullptr;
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
            if (!runtime::SuffixIndex::text(r.greedy.ids[i])) break;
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
    void panels(size_t jobs, int rows) {
        if (rows == 1) one = .75*one + .25*jobs;
        else extra = .75*extra + .25*std::clamp((jobs-one)/(rows-1),0.,double(routes*41));
    }
    OnlinePrior prior;
    double panel_ms = .14, fixed_ms = 40, row_ms = 4;
    void timing(const StepStats& s, int rows, double us) {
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
    // Every backend must classify all exact rows before commit, even
    // rejected suffixes. Never let a short packet reach plan.accepted().
    int append_id = 0;
    auto greedy = [&](const std::vector<int>& ids, StepStats& stats, Round* round = nullptr,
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
    DecodeScope scope(opt.policy);
    // Q8 short text workers: row_ms prices an extra row higher for ZH.
    // Keep the more expensive profile local and shorten its serial LC tail.
    const bool compact = opt.policy.fast && opt.policy.phrase && opt.policy.reuse > 0 &&
                         opt.span && opt.adaptive && !opt.audit && !opt.cascade &&
                         opt.margin == 0 && !target.chunk_size();
    int slots = runtime::queries;
    if (compact) {
        auto& p = scope.policy;
        if (p.row_ms > 4) {
            slots = 5;
            p.cold = .30f;
            p.tail = .34f;
            p.local = .15f;
            p.peer = .01f;
        } else {
            slots = 6;
            p.cold = p.tail = .34f;
            p.local = .135f;
            p.unrestricted = 8;
            p.reuse = .025f;
        }
    }
    static unsigned test_index = 0;
    int test = 0;
    if (const char* tests = getenv("HY4_TEST_POLICY")) test = tests[test_index++]-'0';
    auto original = scope.policy;
    if (test == 1 || test == 2) {
        auto& p=scope.policy;
        p.cold = .24f; p.tail = .28f; p.local = .1f; p.peer = .03f;
        p.unrestricted = 12; p.reuse = 0;
    }
    if (test == 3 || test == 4) {
        auto& p=scope.policy;
        p.cold = .18f; p.tail = .22f; p.local = .065f; p.peer = .02f;
        p.unrestricted = 12; p.reuse = 0;
    }
    if (test == 5 || test == 6) scope.policy = {};
    if (test == 7 || test == 8) {
        auto& p=scope.policy;
        p.cold = .29f; p.tail = .33f; p.local = .12f; p.peer = .035f;
        p.unrestricted = 12; p.reuse = 0;
    }
    Forecast forecast;
    forecast.row_ms = opt.policy.row_ms;
    DraftGate gate;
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
    if (test%2 || test == 9) scope.policy = original;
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
            runtime::DraftWindow window(compact ? std::min(slots,cap-1) : runtime::queries);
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
        const bool prose = opt.policy.phrase && opt.groups && opt.words &&
                           opt.margin == 0 && opt.span && r.beam == 1;
        if (compact && r.drafted && r.beam == 1 && !r.injected)
            plan.prose_width(proposal,cap);
        else if (prose && r.drafted && !r.injected) {
            for (int i = std::max(1,plan.rows-1); i <= plan.rows && i+1 < cap; ++i) {
                int id = proposal.ids[i-1], next = proposal.ids[i];
                if (!runtime::SuffixIndex::text(id) || !runtime::SuffixIndex::text(next) ||
                    !phrase_candidate(id,opt.words,opt.groups) || !(r.logp[i]-r.logp[i-1] >= -.35f)) continue;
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
        bool phrase = prose && plan.rows >= 2 &&
                      std::any_of(plan.ids+1,plan.ids+plan.rows,[&](int id){ return phrase_candidate(id,opt.words,opt.groups); });
        result.phrase_checks += phrase;
        scope.scoring = phrase ? scores : nullptr;
        r.predictions = greedy({plan.ids,plan.ids+plan.rows},r.stats,&r);
        scope.scoring = nullptr;

        // Proposals exclude EOS. The last emitted argmax (correction or
        // bonus) is the next pending anchor, not a cached input this round.
        r.committed = 1+plan.accepted(r.predictions.data());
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
        r.wall_us = us(begin);
        forecast.observe(r,opt.online_width);
        if (opt.online_width && opt.bypass) gate.observe(r);
        if (!publish(r.committed)) break;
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
