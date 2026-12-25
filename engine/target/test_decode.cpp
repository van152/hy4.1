// c++ -std=c++17 -O2 -Wall -Wextra test_decode.cpp -o build/test_decode
#include "../server/worker.hpp"
#include "layout.hpp"
#include <iostream>
#include <numeric>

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

    int device = 0, screen_calls = 0, next_rows = 0, exact_rows = 0;
    unsigned reject_mask = 0;
    int screen(const int* inputs, int rows) {
        check(k && rows > 1 && rows <= max_batch && !next_rows,"bad screen");
        check(inputs[0] == next(ids.back()),"wrong pending anchor");
        ++screen_calls;
        k = 0; // the borrowed capture has been overwritten by the scratch pass
        next_rows = screen_width(reject_mask,rows);
        return next_rows;
    }

    int chunk = 0, bulk_rows = 0;
    int chunk_size() const { return chunk; }
    void prefill(const std::vector<int>& block) {
        check(!block.empty() && int(block.size()) <= chunk,"bad chunk");
        ids.insert(ids.end(),block.begin(),block.end());
        bulk_rows += int(block.size());
        k = 0;
    }
    int length() const { return int(ids.size()); }
    bool reusable(int) const { return true; }
    void rewind(int n) {
        check(n >= 0 && n <= length(),"invalid rewind");
        dropped += length()-n;
        k = std::max(0,k-(length()-n));
        ids.resize(n);
    }
    Capture capture() {
        Capture c{hidden.data(),hidden.data()+runtime::width*max_batch,{},length(),k};
        c.device = device;
        for (int l = 0; l < runtime::layers; ++l) {
            c.kv[l] = {taps+l,KVFormat::fp32,length()};
            if (length() > runtime::topk) c.selected[l] = selected+l;
        }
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
    std::vector<float> append(std::vector<int> block, void*, int, StepStats* stats) {
        k = int(block.size());
        if (next_rows) {
            check(k == next_rows,"exact append must see only the surviving prefix");
            exact_rows += k;
            next_rows = 0;
        }
        check(k > 0 && k <= max_batch,"bad width");
        std::vector<float> rows(k*runtime::vocab);
        for (int i = 0; i < k; ++i) {
            ids.push_back(block[i]);
            int id = chat ? greeting(block[i]) : next(block[i]);
            rows[i*runtime::vocab+id] = 1;
        }
        stats->cold_jobs = 300+extra_jobs*(k-1);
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
    f.rewind(0);
    f.chunk = 127;
    auto bulk = drive(f,std::vector<int>(2047,23),10,draft,full);
    check(std::equal(bulk.tokens.begin(),bulk.tokens.end(),reference.tokens.begin()),"chunk parity");
    check(f.bulk_rows == 2046 && bulk.tokens.size() == 10 && f.length() == 2056,"bulk handoff");
    f.rewind(0);
    Options cancel;
    cancel.progress = [](const int*,int n) { check(!n,"expected prefill ACK"); return false; };
    auto cancelled = drive(f,prompt,2,draft,cancel);
    check(cancelled.cancelled && !f.length(),"chunk cancellation did not drain");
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
    std::istringstream turns("1 0 1 2\ngo\nprofile zh\n1 1 1 2 3\ngo\nprofile math\n"
                             "1 1 1 2 3\ngo\nprofile ../bad\n");
    std::ostringstream log;
    server::serve(f,128,turn,turns,log,change);
    check(log.str() == "ready 128\nbegin 0\nblock 3\ndone 2\nprofile zh 1 30 150\n"
                       "begin 0\nblock 4\ndone 3\nprofile-error\n"
                       "begin 0\nblock 4\ndone 3\nprofile-error\n" && morphs == 2,"idle profile");
    std::istringstream busy("1 0 1 2\nprofile code\n");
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
        Fake f;
        f.chat = true;
        f.chunk = 16;
        int cap = std::stoi(argv[3]);
        std::cout << "{\"capacity\":" << cap << ",\"chunk\":" << f.chunk;
        if (profile) std::cout << ",\"profile\":\"" << profile << "\",\"profile_epoch\":0";
        std::cout << "}" << std::endl;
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
    std::cout << "greedy, prefix, audit, rollback, worker PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
