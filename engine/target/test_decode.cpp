// c++ -std=c++17 -O2 -Wall -Wextra test_decode.cpp -o build/test_decode
#include "../server/worker.hpp"
#include "../runtime/lc_beam.hpp"
#include "../kernels/cold_mixedbit.hpp"
#include <cstring>
#include "layout.hpp"
#include <iostream>
#include <numeric>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace hy4;
using namespace hy4::target;

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Fake {
    std::vector<int> ids;
    int k = 0;
    int dropped = 0, extra_jobs = 200;
    bool chat = false;
    std::vector<float> hidden = std::vector<float>(max_batch*runtime::width*2);
    float taps[runtime::layers]{};
    int selected[runtime::layers]{};

    std::shared_ptr<uint64_t> epoch = std::make_shared<uint64_t>(1);
    int device = 0, screen_calls = 0, next_rows = 0, exact_rows = 0;
    unsigned reject_mask = 0;
    int screen(const int* inputs, int rows) {
        check(k && rows > 1 && rows <= max_batch && !next_rows,"bad screen");
        check(inputs[0] == next(ids.back()),"wrong pending anchor");
        ++*epoch;
        ++screen_calls;
        k = 0; // the borrowed capture has been overwritten by the scratch pass
        next_rows = screen_width(reject_mask,rows);
        return next_rows;
    }

    Image image;
    void set_image(Image next) {
        check(!length() && next.height && !next.features.empty(),"bad image handoff");
        image = std::move(next);
    }
    int chunk = 0, bulk_rows = 0, terminal = 0;
    bool poison_tip = false;
    int chunk_size() const { return chunk; }
    size_t panel_bytes = sizeof(Expert);
    size_t cold_panel_bytes() const { return panel_bytes; }
    std::vector<float> prefill(const std::vector<int>& block, bool final) {
        check(!block.empty() && int(block.size()) <= chunk,"bad chunk");
        ids.insert(ids.end(),block.begin(),block.end());
        ++*epoch;
        bulk_rows += int(block.size());
        k = final;
        if (!final) return {};
        ++terminal;
        std::vector<float> logits(runtime::vocab);
        logits[chat ? greeting(block.back()) : next(block.back())] = 1.f;
        if (poison_tip) logits.back() = NAN;
        return logits;
    }
    int length() const { return int(ids.size()); }
    bool reusable(int) const { return true; }
    void rewind(int n) {
        check(n >= 0 && n <= length(),"invalid rewind");
        ++*epoch;
        dropped += length()-n;
        k = std::max(0,k-(length()-n));
        ids.resize(n);
        if (!n) image = {};
    }
    Capture capture() {
        Capture c{hidden.data(),hidden.data()+runtime::width*max_batch,{},length(),k};
        c.device = device;
        c.lease = {epoch,*epoch};
        for (int l = 0; l < runtime::layers; ++l) {
            c.kv[l] = {taps+l,KVFormat::fp32,length()};
            if (length() > runtime::topk) c.selected[l] = selected+l;
        }
        c.rope_delta = image.delta();
        return c;
    }
    static int next(int id) { return id == 15 ? 1 : id+1; }
    static int greeting(int id) {
        // Hy generation prefix -> close thinking if needed -> Hello, world!
        switch (id) {
            case 120029: return 120030;
            case 120030: return 12433;
            case 12433: return 11;
            case 11: return 3048;
            case 3048: return 0;
            default: return eos;
        }
    }
    std::vector<int> greedy(std::vector<int> block, StepStats* stats) {
        ++*epoch;
        k = int(block.size());
        if (next_rows) {
            check(k == next_rows,"exact append must see only the surviving prefix");
            exact_rows += k;
            next_rows = 0;
        }
        check(k > 0 && k <= max_batch,"bad width");
        std::vector<int> rows(k);
        for (int i = 0; i < k; ++i) {
            ids.push_back(block[i]);
            int id = chat ? greeting(block[i]) : next(block[i]);
            rows[i] = id;
        }
        stats->cold_jobs += 300+extra_jobs*(k-1);
        std::copy(rows.begin(),rows.end(),stats->top1.begin());
        return rows;
    }
};

void hot_routes() {
    std::array<ExpertView,experts> local{};
    uint32_t sentinel[1][dim/8]{};
    std::array<Job,max_batch*routes> jobs{};
    std::array<int,experts> ids;
    float scores[experts];
    for (int mode : {1,2,0}) {
        for (int e = 0; e < experts; ++e)
            local[e].gu = mode == 1 || (mode == 2 && e%3) ? sentinel : nullptr;
        for (int b = 0; b < max_batch; ++b) {
            for (int e = 0; e < experts; ++e) scores[e] = (b*e*7)%91;
            std::iota(ids.begin(),ids.end(),0);
            std::stable_sort(ids.begin(),ids.end(),[&](int x,int y){return scores[x]>scores[y];});
            for (int e = experts; e-- > 0;) screen_route(scores,e,b,local.data(),jobs.data());
            for (int k = 0; k < routes; ++k) {
                int r = b*routes+k;
                const Job& j = jobs[r];
                check(j.expert==ids[k] && j.route[0]==r && j.count==int(local[ids[k]].gu!=nullptr),
                      "top-16 tie, nonlocal expert or stale job");
            }
        }
    }
}

// Independent reference expands all children (not just top B), then sorts.
// Row offsets deliberately make ranking raw logits across parents wrong.
template<int B>
void beam_checks() {
    using namespace runtime;
    BeamPath paths[2][B]{};
    std::vector<BeamPath> oracle(1);
    Proposal d{};
    d.beam = B;
    Chain greedy{};
    for (int slot = 0; slot < queries; ++slot) {
        lc::Children rows[B]{};
        std::vector<BeamPath> all;
        for (int p = 0; p < int(oracle.size()); ++p) {
            int prev = slot ? paths[1-slot%2][p].ids[slot-1] : 0;
            check(!slot || prev == oracle[p].ids[slot-1],"stale LC parent");
            const float bias = prev == 1 ? -1000.f : 1000.f;
            float logits[6]{};
            for (int j = 0; j < 6; ++j) {
                float weight = !slot ? (j == 0 ? 6 : j == 1 ? 5 : 1) :
                               slot == 1 ? (prev == 1 && j == 3 ? 100 : 1) :
                               float(1+((j+2*prev+slot)%5));
                logits[j] = bias+std::log(weight);
            }
            float peak = *std::max_element(logits,logits+6);
            float sum = 0;
            for (float x : logits) sum += std::exp(x-peak);
            std::array<int,6> order{0,1,2,3,4,5};
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[a]>logits[b];});
            rows[p].confidence = .5f+prev*.0625f;
            for (int j = 0; j < B; ++j) {
                rows[p].id[j] = order[j];
                rows[p].logp[j] = (logits[order[j]]-peak)-std::log(sum);
            }
            for (int j = 0; j < 6; ++j) {
                auto path = oracle[p];
                path.ids[slot] = j;
                path.confidence[slot] = rows[p].confidence;
                path.logp += (logits[j]-peak)-std::log(sum);
                all.push_back(path);
            }
            if (B == 1) {
                greedy.ids[slot] = int(std::max_element(logits,logits+6)-logits);
                greedy.confidence[slot] = rows[0].confidence;
            }
        }
        std::stable_sort(all.begin(),all.end(),[](const auto& a,const auto& b){return a.logp>b.logp;});
        all.resize(B);
        oracle = all;
        auto next = paths[slot%2];
        lc::advance<B>(slot,paths[1-slot%2],rows,next);
        for (int j = 0; j < B; ++j) {
            check(!std::memcmp(&next[j],&oracle[j],sizeof(Chain)) &&
                  next[j].logp == oracle[j].logp,"joint beam vs full expansion");
        }
        d.winner[slot] = next[0];
        if (B == 1) check(!std::memcmp(&greedy,next,sizeof greedy),"B1 greedy bits");
        if (B > 1 && slot == 1)
            check(next[0].ids[0] == 1 && next[0].ids[1] == 3 &&
                  next[0].sibling[0] == 0 && next[0].confidence[1] == .5625f,
                  "weaker first token must win after normalized lookahead");
    }
    if (B == 1) return;
    std::fill_n(d.confidence,queries,1.f);
    SuffixIndex history;
    VerifyCost cheap(1,1);
    for (int v = 2; v <= block; ++v) {
        auto plan = hybrid(history,10,cheap,[&](int){return d;},v);
        check(plan.rows == v && std::equal(plan.ids+1,plan.ids+v,d.winner[v-2].ids),
              "winner at exact width, not truncated deepest winner");
    }

    Options full;
    full.adaptive = false;
    full.trace_appends = true;
    for (int hit = 0; hit <= queries; ++hit) {
        Fake f;
        Draft draft = [&](int a,const TargetPrefix&,double*) {
            Proposal p{};
            p.beam = B;
            for (int j = 0; j < queries; ++j) {
                p.ids[j] = 99;
                p.confidence[j] = 1;
                a = Fake::next(a);
                for (int k = j; k < queries; ++k) {
                    p.winner[k].ids[j] = j == hit ? 77 : a;
                    p.winner[k].confidence[j] = .75f;
                }
            }
            return p;
        };
        if (hit%2) f.panel_bytes = cold::example_bytes;
        auto out = drive(f,{1},9,draft,full);
        check(out.tokens == std::vector<int>({2,3,4,5,6,7,8,9,10}) &&
              f.ids == std::vector<int>({1,2,3,4,5,6,7,8,9}),"beam reject/retry cache");
        auto& r = out.rounds.front();
        check(r.committed == hit+1 && r.predictions.size() == block && r.budget == block &&
              r.stats.cold_jobs == 1700,"same verifier budget");
        check(r.forecast_bytes == 1700*f.panel_bytes,"wrong cold panel byte forecast");
        check(r.appends.size() == 1 && r.appends[0].ids.size() == block &&
              r.appends[0].argmax == r.predictions && !r.appends[0].sibling,"one K8 main append");
    }

    full.leaf_swap = true;
    for (int fork : {0,1}) for (int mode : {0,1,2}) {
        Fake f;
        Draft draft = [&](int a,const TargetPrefix&,double*) {
            Proposal p{};
            p.beam = B;
            auto& path = p.winner[2]; // V=4
            path.logp = -3;
            path.sibling[0] = path.sibling[1] = -1;
            path.sibling[fork] = mode == 1 ? 88 : a+fork+1;
            path.sibling_logp[fork] = mode == 2 ? -4.f : -2.f;
            for (int j = 0; j < queries; ++j) {
                p.ids[j] = ++a;
                for (int k = j; k < queries; ++k) p.winner[k].ids[j] = a;
            }
            path.ids[fork] = 77;
            return p;
        };
        auto g = drive(f,{1},5,draft,full);
        auto& r = g.rounds.front();
        check(g.tokens == std::vector<int>({2,3,4,5,6}) && f.ids == std::vector<int>({1,2,3,4,5}),
              "sibling must see only its ancestors");
        check(r.budget == 4 && r.leaf_slot == (mode == 2 ? -1 : fork) && r.leaf_hit == (mode == 0)
              && r.committed == fork+1+(mode == 0) && r.predictions.size() == (mode == 1 ? 3u : 4u)
              && r.stats.cold_jobs == (mode == 0 ? 1000u : mode == 1 ? 700u : 900u),
              "swapped reach, charged split counters, no V+1");
        check(r.appends.size() == 1u+r.leaf_hit && r.appends[0].id == 1 &&
              r.appends[0].position == 1 && r.appends[0].ids[fork+1] == 77 &&
              r.appends[0].argmax[fork+1] == 78,"retain main argmax before sibling insertion");
        if (r.leaf_hit) {
            auto& s = r.appends[1];
            check(s.id == 2 && s.sibling && s.position == 2+fork && s.epoch == r.appends[0].epoch+2 &&
                  s.ids == std::vector<int>{3+fork} && s.argmax == std::vector<int>{4+fork},
                  "independent sibling append after rewind");
        }
        Options screened = full;
        screened.cascade = true;
        for (int device : {0,1}) for (int keep : {1,2,3,4}) {
            Fake side;
            side.device = device;
            side.chunk = 1;
            side.reject_mask = 1u<<(keep-1);
            auto run = drive(side,{1},5,draft,screened);
            const auto& first = run.rounds.front();
            check(run.tokens == g.tokens && side.ids == f.ids && side.terminal == 1 &&
                  side.screen_calls && !side.next_rows,"cascade beam or handoff divergence");
            check(first.pruned_rows == std::max(0,first.proposed_rows-keep) &&
                  int(first.predictions.size()) == first.proposed_rows-first.pruned_rows+first.leaf_hit &&
                  int(first.predictions.size()) <= first.budget &&
                  first.leaf_hit == (mode == 0 && keep > fork+1) &&
                  first.appends.size() == 1u+first.leaf_hit,"cascade sibling budget");
        }
    }
}

void finite_checks() {
    try {
        screen_width(screen_invalid | 1u,max_batch);
        throw std::logic_error("nonfinite proxy treated as ordinary pruning");
    } catch (const std::runtime_error&) {}
    std::vector<float> rows(2*runtime::vocab);
    rows[2] = rows[4] = 2;
    check(best(rows.data()) == 2,"stable lowest ID");
    for (float bad : {NAN,INFINITY,-INFINITY}) {
        for (int i : {0,3,runtime::vocab-1,runtime::vocab+2}) {
            rows[i] = bad;
            bool failed = false;
            try { StepStats{}.classify(rows.data(),2); }
            catch (const std::runtime_error&) { failed = true; }
            check(failed,"partial nonfinite bypass");
            rows[i] = 0;
        }
    }
}

void cascade_checks() {
    for (int n = 1; n <= max_batch; ++n)
        for (unsigned m = 0; m < 128; ++m) {
            int keep = 1;
            while (keep < n && !(m & (1u<<(keep-1)))) ++keep;
            check(screen_width(m,n) == keep,"noncontiguous screen prefix");
        }
    Fake ref;
    auto serial = drive(ref,{1},19,{},{});
    // All combinations of proxy cutoff and first true target disagreement.
    // A false negative costs only width; a false positive must still rewind.
    int rollbacks = 0, pruned = 0;
    for (int keep = 1; keep <= max_batch; ++keep)
        for (int wrong = 1; wrong <= max_batch; ++wrong) {
            Fake f;
            f.device = 1;
            f.reject_mask = 1u<<(keep-1);
            Options opt;
            opt.cascade = true;
            auto got = drive(f,{1},19,[&](int anchor,const runtime::TargetPrefix& p,double*) {
                check(p.device == 1 && p.length == f.length() && f.k &&
                      p.hidden == f.capture().hidden+(f.k-1)*runtime::width,"proxy leaked into DFly");
                runtime::Proposal d{};
                for (int j = 1; j < max_batch; ++j) {
                    anchor = Fake::next(anchor);
                    d.ids[j-1] = j == wrong ? 111 : anchor;
                }
                return d;
            },opt);
            check(f.screen_calls && !f.next_rows && f.exact_rows,"missing cascade stage");
            check(got.tokens == serial.tokens && f.ids == ref.ids,"cascade greedy or history mismatch");
            const auto& r = got.rounds.front();
            check(r.proposed_rows == max_batch && int(r.predictions.size()) == keep &&
                  r.committed == std::min(keep,wrong),"wrong cutoff, rejection or bonus");
            check(r.stats.cold_jobs == size_t(300+200*(keep-1)),"charged a pruned panel");
            pruned += max_batch-keep;
            rollbacks += f.dropped > 0;
        }
    check(rollbacks == 28 && pruned == 224,"missing rollback/trim coverage");
    Fake f;
    Options opt;
    opt.cascade = true;
    auto draft = [](int a,const runtime::TargetPrefix&,double*) {
        runtime::Proposal d{};
        for (int& id : d.ids) id = ++a;
        return d;
    };
    auto stopped = drive(f,{eos-4},10,draft,opt);
    check(stopped.tokens.back()==eos && f.ids.back()==eos-1 && f.screen_calls==1,
          "cascade EOS not scored by exact target");
    f.rewind(0);
    opt.progress = [](const int*,int n) { return n < 2; };
    auto cancel = drive(f,{1},9,draft,opt);
    check(cancel.cancelled && f.length()==0,"cascade cancellation");
    std::cout << "cascade 64 cases, " << rollbacks << " rollback cases, " << pruned
              << " first-round rows pruned PASS\n";
}

void run() {
    hot_routes();
    cascade_checks();
    finite_checks();
    beam_checks<1>();
    beam_checks<2>();
    beam_checks<4>();
    Fake f;
    int calls = 0;
    bool wrong = true;
    Draft draft = [&](int anchor, const runtime::TargetPrefix& p, double*) {
        ++calls;
        auto c = f.capture();
        check(p.length == f.length() && p.hidden == c.hidden+(c.k-1)*runtime::width,
              "must feed last committed POST-norm row");
        check(anchor == Fake::next(f.ids.back()),"stale anchor");
        constexpr int layers[] = {25,29,33,37,41};
        for (int i = 0; i < 5; ++i)
            check(p.kv[i].data == f.taps+layers[i] && p.selected[i] == c.selected[layers[i]],"bad tap");
        runtime::Proposal d{};
        for (int i = 0; i < 7; ++i) {
            d.ids[i] = anchor = Fake::next(anchor);
            d.confidence[i] = 1;
        }
        if (wrong) d.ids[calls%3] = 99;
        return d;
    };
    std::vector<int> prompt(2047,23);
    auto reference = drive(f,prompt,19,{},{});
    f.rewind(0);
    f.dropped = 0;
    Options full;
    full.adaptive = false;
    auto g = drive(f,prompt,19,draft,full);
    check(g.tokens == reference.tokens,"serial equivalence after rejection");
    check(f.dropped > 0,"must reject a speculative tail");
    check(calls >= 2,"must draft on both sides of the sparse boundary");
    check(f.length() == 2065 && f.ids.back() == g.tokens[17],"bonus must lag");
    auto c = f.capture();
    check(prefix(c,true).hidden == c.collapsed+(c.k-1)*runtime::width,"A/B switch");
    auto version = std::make_shared<uint64_t>(1);
    c.lease = {version,1};
    auto stale = prefix(c);
    ++*version;
    try { stale.validate(); throw std::runtime_error("stale capture accepted"); }
    catch (const std::invalid_argument&) {}
    c.lease = {};
    c.selected[33] = nullptr;
    try { prefix(c); throw std::runtime_error("accepted missing sparse tap"); }
    catch (const std::invalid_argument&) {}
    f.rewind(0);
    prompt.clear();
    for (int i = 0; i < 37; ++i) prompt.push_back(i%15+1);
    calls = 0;
    auto suffix = drive(f,prompt,7,draft,{});
    check(!calls && suffix.rounds.at(0).shared == 7 && suffix.tokens.back() == 14,"suffix bypass");
    f.rewind(0);
    auto end = drive(f,{eos-1},8,draft,{});
    check(end.tokens == std::vector<int>{eos} && end.rounds.empty(),"prefill EOS");
    f.rewind(0);
    wrong = false;
    auto greedy = drive(f,{1},10,draft,full);
    check(greedy.rounds.front().committed == 8 && greedy.rounds.back().committed == 1,"K8 and cap");
    f.rewind(0);
    auto stop = drive(f,{eos-3},8,draft,full);
    check(stop.tokens == std::vector<int>({eos-2,eos-1,eos}) && f.ids.back() == eos-1,
          "verifier EOS must stop and remain outside the cache");

    // Hold the proposal fixed; vary only previously observed host panels or
    // w_conf. A two-row cap isolates the marginal cost of the first slot.
    auto adaptive_width = [&](int extra, float confidence) {
        f.rewind(0);
        f.extra_jobs = extra;
        std::vector<int> ids;
        for (int i = 25; i <= 48; ++i) ids.push_back(i);
        auto out = drive(f,ids,3,[&](int a, const runtime::TargetPrefix& p, double* t) {
            auto d = draft(a,p,t);
            d.confidence[0] = confidence;
            return d;
        },{});
        check(out.tokens == std::vector<int>({49,50,51}) && out.rounds[0].drafted,
              "adaptive output or missing confidence");
        return out.rounds[0].predictions.size();
    };
    check(adaptive_width(200,.68f) == 2 && adaptive_width(650,.68f) == 1 &&
          adaptive_width(200,.1f) == 1 && adaptive_width(650,.95f) == 2,
          "width must respond to confidence and cold bytes");
    f.extra_jobs = 200;

    Forecast forecast;
    forecast.price = .001; // a bad round must not make all rows look cheap
    auto rate = forecast.cost(sizeof(Expert),true);
    double uncertain[] = {.35,.35,.35,.35,.35,.35,.35};
    double certain[] = {1,1,1,1,1,1,1};
    check(rate.select(uncertain,7) == 1 && rate.select(certain,7) == 8 &&
          forecast.cost(sizeof(Expert)).select(uncertain,7) > 1,"online width price feedback");
    rate.other_ms[0] = 0;
    rate.cold_bytes[0] = 0;
    check(rate.select(certain,7) == 1,"invalid rate divisor");

    Round sample{};
    sample.drafted = true;
    sample.predictions = {2,3,4,5};
    sample.committed = 2;
    sample.greedy = {{2,99,4,5},{1,.8f,.2f,.2f}};
    forecast.prior.observe(sample);
    check(forecast.prior.seen[0] == 0 && forecast.prior.seen[1] == 1 &&
          forecast.prior.hits[1] == 0 && forecast.prior.hits[2] == 1,
          "trained on rejected tail or missed correction");
    sample.committed = 1;
    sample.greedy.ids[0] = 99;
    sample.greedy.confidence[0] = .2f;
    forecast.prior.observe(sample);
    check(forecast.prior.seen[0] == 1 && forecast.prior.hits[0] == 0,"censored first label");
    f.rewind(0);
    Options online;
    online.online_width = true;
    wrong = true;
    auto tuned = drive(f,std::vector<int>(2047,23),19,draft,online);
    check(tuned.tokens == reference.tokens && f.length() == 2065,"online width changed tokens");
    wrong = false;
    f.rewind(0);
    f.chunk = 127;
    auto bulk = drive(f,std::vector<int>(2047,23),10,draft,full);
    check(std::equal(bulk.tokens.begin(),bulk.tokens.end(),reference.tokens.begin()),"chunk parity");
    check(f.bulk_rows == 2047 && f.terminal == 1 && bulk.tokens.size() == 10 && f.length() == 2056,"bulk handoff");
    f.rewind(0);
    Options cancel;
    cancel.progress = [](const int*,int n) { check(!n,"expected prefill ACK"); return false; };
    auto cancelled = drive(f,std::vector<int>(128,23),2,draft,cancel);
    check(cancelled.cancelled && !f.length(),"chunk cancellation did not drain");
    for (int n : {1,2,511,512,513,519,520,2047,2048,2050,4097}) {
        for (int chunk : {1,8,127,1024}) {
            f.chunk = chunk;
            f.bulk_rows = f.terminal = 0;
            int checkpoints = 0;
            full.progress = [&](const int*,int size) {
                if (!size) ++checkpoints;
                return true;
            };
            auto out = drive(f,std::vector<int>(n,23),9,draft,full);
            check(out.bulk_rows == n && out.bulk_chunks == checkpoints+1 &&
                  f.bulk_rows == n && f.terminal == 1 && checkpoints == (n-1)/chunk,
                  "prefill replayed or missed rows");
            check(f.length() == n+8 && out.rounds.size() == 1 && out.rounds[0].committed == 8 &&
                  out.tokens.front() == 24 && out.tokens.back() == 32,"wrong first verify block");
            f.rewind(0);
        }
    }
    std::cout << "L9->L10 44 handoffs PASS\n";
    full.progress = {};
    f.poison_tip = true;
    try {
        drive(f,{1,2},4,draft,full);
        throw std::logic_error("accepted a partial NaN in the final bulk logits");
    } catch (const std::runtime_error&) {
        check(!f.length(),"bad bulk tip remained published");
    }
    f.poison_tip = false;
    // The image occupies 8 physical positions but advances M-RoPE by 4.
    f.set_image({2,2,4,std::vector<float>(8*runtime::width)});
    f.chunk = 3;
    int visual_drafts = 0;
    auto image_out = drive(f,{5,120118,120120,120120,120120,120120,120120,120120,120120,120120,
                              120119,23},9,[&](int a,const runtime::TargetPrefix& p,double* t) {
        check(p.length == 12 && p.rope_delta == -4 && p.kv[0].capacity == 12,"image prefix");
        ++visual_drafts;
        return draft(a,p,t);
    },full);
    check(visual_drafts == 1 && image_out.tokens.size() == 9 && f.length() == 20,"image verify");
    f.rewind(0);
    check(!f.image.delta(),"image offset survived cold reset");
    try {
        drive(f,{1,2},9,[](int,const runtime::TargetPrefix&,double*) -> runtime::Proposal {
            throw std::domain_error("draft failure");
        },full);
        throw std::runtime_error("swallowed draft failure");
    } catch (const std::domain_error&) { check(!f.length(),"failed draft retained tip"); }
    f.chunk = 0;
    Options audit;
    audit.audit = true;
    auto compare = drive(f,{1},4,[&](int, const runtime::TargetPrefix& p, double*) {
        runtime::Proposal d{};
        d.ids[0] = p.hidden == f.capture().hidden ? 1 : 2;
        return d;
    },audit);
    check(compare.rounds.size() == 3 && compare.rounds.back().draft.ids[0] == 1 &&
          compare.rounds.back().pre_norm.ids[0] == 2,"paired audit");
    f.rewind(0);
    std::istringstream in("2 0 1 2\ngo\ngo\n1 1 1 2 3 4\ngo\n1 1 1 2 3 4\ngo\n"
                          "1 1 1 2 9\ncancel\n1 1 1 2 9\ngo\n"
                          "1 0 1 2 3 4 5 6 7 8 9\ncancel\n");
    std::ostringstream out;
    server::serve(f,128,[&](const auto& p, int n, const Options& o) {
        return drive(f,p,n,draft,o);
    },in,out);
    check(out.str() == "ready 128\nbegin 0\nblock 3\nblock 4\ndone 3\n"
                       "begin 3\nblock 5\ndone 4\nbegin 3\nblock 5\ndone 4\n"
                       "begin 2\nblock 10\ndone 0\nbegin 0\nblock 10\ndone 3\n"
                       "begin 0\nblock\ndone 0\n" && !f.length(),"worker prefix or cancel");

    int morphs = 0;
    auto change = [&](const std::string& name) {
        if (f.length()) throw ProfileFatal();
        ++morphs;
        if (name == "math") throw std::runtime_error("rolled back");
        return MorphResult{1,{30,150}};
    };
    auto turn = [&](const auto& p, int n, const Options& o) { return drive(f,p,n,{},o); };
    std::istringstream turns("1 0 1 2\ngo\nprofile zh 0\n1 1 1 2 3\ngo\nprofile math 1\n"
                             "1 1 1 2 3\ngo\n");
    std::ostringstream log;
    server::serve(f,128,turn,turns,log,change);
    check(log.str() == "ready 128\nbegin 0\nblock 3\ndone 2\nprofile zh 1 30 150\n"
                       "begin 0\nblock 4\ndone 3\nprofile-error math 1\n"
                       "begin 0\nblock 4\ndone 3\n" && morphs == 2,"idle profile");
    for (auto invalid : {"profile ../bad 0\n","profile code 1\n","profile code 0 extra\n"}) {
        std::istringstream input(invalid);
        try {
            server::serve(f,128,turn,input,log,change);
            throw std::runtime_error("invalid profile command accepted");
        } catch (const std::invalid_argument&) {}
    }
    std::istringstream busy("1 0 1 2\nprofile code 0\n");
    try {
        server::serve(f,128,turn,busy,log,change);
        throw std::runtime_error("profile accepted as ACK");
    } catch (const std::invalid_argument&) {}
    check(morphs == 2,"morphed mid-turn");
}
} // namespace

int main(int argc, char** argv) try {
    const char* profile = profile_option(argc,argv);
    if (argc == 4 && std::string(argv[2]) == "serve") {
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);
#endif
        Fake f;
        f.chat = true;
        f.chunk = 16;
        int cap = std::stoi(argv[3]);
        std::cout << "{\"capacity\":" << cap << ",\"chunk\":" << f.chunk;
        if (profile) std::cout << ",\"profile\":\"" << profile
                               << "\",\"profile_epoch\":0,\"expert_slots\":[1265,4339,15388]";
        std::cout << ",\"full_prefill\":true,\"vision\":true}" << std::endl;
        uint64_t epoch = 0;
        Draft draft = [](int anchor, const runtime::TargetPrefix&, double*) {
            runtime::Proposal d{};
            for (int i = 0; i < 7; ++i) {
                d.ids[i] = anchor = Fake::greeting(anchor);
                d.confidence[i] = 1;
            }
            return d;
        };
        server::serve(f,cap,[&](const auto& p, int n, const Options& o) {
            return drive(f,p,n,draft,o);
        },std::cin,std::cout,[&](const std::string&) {
            if (!profile || f.length()) throw std::logic_error("not idle");
            return MorphResult{++epoch,{3,5}};
        });
        return 0;
    }
    run();
    std::cout << "finite, B1/2/4, swap, greedy, prefix, audit, rollback, worker PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
