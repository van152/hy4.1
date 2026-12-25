#include "spec.hpp"
#include "runtime.hpp"
#include <cmath>

namespace hy4::target {
namespace {
constexpr int eos = 120025;

int best(const float* row) {
    auto p = std::max_element(row,row+vocab);
    if (!std::isfinite(*p)) throw std::runtime_error("nonfinite target");
    return int(p-row);
}

// Ratio of unique host panel bytes per committed row to the L4 K1 mean.
// Count rejected work too. Do not use the current round's future routes.
struct Policy {
    double pressure = 1;
    int window = 4, misses = 0, cooldown = 0;
    bool try_draft() {
        if (!cooldown) return true;
        --cooldown;
        return false;
    }
    void feedback(const Round& r) {
        observe(r.stats,r.committed);
        if (!r.drafted) return;
        int k = int(r.predictions.size());
        if (k == 1) return; // confidence-censored: no observed rejection
        window = r.committed == k ? std::min(max_batch,k+2) : r.committed+1;
        if (r.committed > 1) misses = 0;
        else if (++misses == 2) {
            cooldown = 4;
            misses = 0;
        }
    }
    void observe(const StepStats& stats, int rows) {
        constexpr double base = (11470./24)*sizeof(Expert);
        pressure = .5*pressure + .5*(stats.cold_jobs*sizeof(Expert)/(rows*base));
    }
    int width(const runtime::Proposal& p, int cap, bool adaptive) const {
        // Confidence is an uncalibrated score, not a survival probability.
        // Demand more evidence for expensive cold tails and distant slots.
        if (adaptive) cap = std::min(cap,window);
        int k = 1;
        for (; k < cap; ++k) {
            int id = p.ids[k-1];
            if (id < 0 || id >= vocab || id == eos || id == 120002 ||
                id == 120120 || id == 120124) break;
            double floor = std::clamp(.52+.18*pressure+.02*(k-1),.55,.90);
            if (adaptive && !(p.confidence[k-1] >= floor)) break;
        }
        return k;
    }
};

runtime::TargetPrefix prefix(const Capture& c) {
    runtime::TargetPrefix p{c.collapsed+(c.k-1)*width,c.length,{},{}};
    for (size_t i = 0; i < runtime::shared_layers.size(); ++i) {
        int l = runtime::shared_layers[i];
        p.kv[i] = c.kv[l];
        p.selected[i] = c.selected[l];
    }
    return p;
}
} // namespace

Generation generate(Target& target, const vector<int>& prompt, int count,
                    runtime::DFly* draft, bool adaptive) {
    if (prompt.empty() || count <= 0 || target.length())
        throw std::invalid_argument("expected fresh target, prompt and positive count");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    auto queue = draft ? std::make_unique<Queue>(0) : nullptr;
    Generation result{};
    auto& output = result.tokens;
    output.reserve(count);
    result.rounds.reserve(count-1);
    Policy policy;
    auto started = Clock::now();
    for (size_t i = 0; i < prompt.size(); i += max_batch) {
        auto end = std::min(prompt.size(),i+max_batch);
        StepStats stats;
        auto logits = target.append({prompt.begin()+i,prompt.begin()+end},nullptr,{},&stats);
        policy.observe(stats,int(end-i));
        if (end == prompt.size()) output.push_back(best(logits.data()+logits.size()-vocab));
    }
    result.prefill_us = elapsed(started);
    started = Clock::now();
    while (int(output.size()) < count && output.back() != eos) {
        auto begin = Clock::now();
        auto& r = result.rounds.emplace_back();
        r.position = target.length();
        r.anchor = output.back();
        r.pressure = policy.pressure;
        int cap = std::min(max_batch,count-int(output.size()));
        vector<int> inputs{r.anchor};
        if (draft && cap > 1 && (!adaptive || policy.try_draft())) {
            r.drafted = true;
            r.draft = draft->propose(r.anchor,prefix(target.capture()),queue->s,&r.readback_us);
            int k = policy.width(r.draft,cap,adaptive);
            inputs.insert(inputs.end(),r.draft.ids,r.draft.ids+k-1);
            r.draft_us = elapsed(begin);
        }
        auto verify = Clock::now();
        auto logits = target.append(inputs,nullptr,{},&r.stats);
        for (size_t j = 0; j < inputs.size(); ++j)
            r.predictions.push_back(best(logits.data()+j*vocab));
        r.verify_us = elapsed(verify);

        // Every emitted token is a target argmax, even on rejection. The
        // last is a correction or bonus, not a row to cache this round.
        r.committed = 0;
        for (int id : r.predictions) {
            output.push_back(id);
            ++r.committed;
            if (id == eos || r.committed == int(inputs.size()) || inputs[r.committed] != id)
                break;
        }
        if (r.committed < int(inputs.size())) target.rewind(r.position+r.committed);
        if (target.length() != int(prompt.size()+output.size()-1))
            throw std::logic_error("broken speculative prefix");
        policy.feedback(r);
        r.wall_us = elapsed(begin);
    }
    result.decode_us = elapsed(started);
    return result;
}
} // namespace hy4::target
