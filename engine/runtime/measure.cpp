#include "dfly.hpp"
#include "engram.hpp"
#include "hybrid.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>

using namespace hy4;
using namespace hy4::runtime;
namespace {
using Clock = std::chrono::steady_clock;
double us(Clock::time_point t) { return std::chrono::duration<double,std::micro>(Clock::now()-t).count(); }
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F>
void rejects(F fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("bad input accepted");
}
void report(const char* name, std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    std::cout << name << " n=" << samples.size() << " us p50/p95/p99";
    for (double f : {.50,.95,.99}) std::cout << ' ' << samples[size_t(std::ceil(f*samples.size()))-1];
    std::cout << std::endl;
}

void stage(Cache& c, int n, int tag, const int* plan = nullptr) {
    int ids[block];
    if (plan) std::copy_n(plan,n,ids);
    else std::iota(ids,ids+n,tag+c.size());
    c.begin(ids,n);
    for (int l = 0; l < layers; ++l) {
        for (int j = 0; j < n; ++j) {
            auto w = c.append(l);
            check(w.position == c.size()+j && bool(w.token_key) == dsa(l),"append");
            check(bool(w.seal) == (dsa(l) && w.position%4 == 3),"group seal");
            auto v = BF(ids[j]+l);
            std::fill_n(w.kv,kv_dim,v);
            if (w.token_key) std::fill_n(w.token_key,index_dim,v);
            if (w.seal) std::fill_n(w.seal,index_dim,v);
            if (w.selected) std::fill_n(w.selected,topk,ids[j]);
        }
    }
}

void hybrid_cache_check() {
    int prompt[] = {1,2,3,4,5,6,7,8,20,21,22,23,24,25,26,
                    1,2,3,4,5,6,7,8,20,21,22,23,24,25,26,1,2,3,4,5,6,7};
    for (int a = 0; a < block; ++a) {
        Cache cache(64,host);
        SuffixIndex s;
        int length = int(std::size(prompt));
        while (cache.size() < length) {
            int n = std::min(block,length-cache.size());
            stage(cache,n,0,prompt+cache.size());
            cache.commit(n);
        }
        s.reset(prompt,length);
        auto plan = hybrid(s,8,VerifyCost(1,1),[](int) -> Proposal {
            throw std::runtime_error("unexpected DFly launch");
        });
        check(plan.rows == block && !plan.drafted,"bypass width");
        int y[] = {20,21,22,23,24,25,26,77};
        y[a] = 77;
        stage(cache,plan.rows,0,plan.ids);
        cache.commit(0);
        rejects([&]{ plan.verify(cache,s,y); });
        check(s.size() == length,"abort moved suffix");
        stage(cache,plan.rows,0,plan.ids);
        auto wrong = plan;
        wrong.ids[1]++;
        rejects([&]{ wrong.verify(cache,s,y); });
        y[a] = -1;
        rejects([&]{ plan.verify(cache,s,y); });
        check(cache.active() && cache.size() == length && s.size() == length,"bad verify committed");
        y[a] = 77;
        check(plan.verify(cache,s,y) == a && cache.size() == length+a+1 &&
              cache.size() == s.size() && cache.history().prev == plan.ids[a] &&
              cache.view(25).selected[0] == plan.ids[a],"hybrid commit");
    }
    std::cout << "hybrid cache PASS abort and 0..7 accepts" << std::endl;
}

void cache_check() {
    hybrid_cache_check();
    int out[topk], ranked[511];
    std::iota(ranked,ranked+511,0);
    check(expand(0,nullptr,0,out) == 1 && out[0] == 0 && out[1] == -1,"first group");
    check(expand(2047,ranked,511,out) == 2048 && out[2047] == 2047,"full selection");
    check(expand(2048,ranked,511,out) == 2045 && out[2044] == 2048 && out[2045] == -1,"own group");
    rejects([&]{ expand(3,ranked,1,out); });
    int dup[] = {0,0};
    rejects([&]{ expand(8,dup,2,out); });
    rejects([]{ cache_bytes(1048577); });
    int cases = 0;
    for (int rem = 0; rem < group; ++rem) {
        for (int accepted = 0; accepted <= queries; ++accepted) {
            Cache c(600,host);
            int start = 516+rem;
            while (c.size() < start) {
                int n = std::min(block,start-c.size());
                stage(c,n,0);
                c.commit(n);
            }
            stage(c,block,1000);
            for (int j = 0; j <= block; ++j) {
                auto a = c.view(25,j);
                int last = start+j-1;
                check(a.selectable() == last/4 && a.selected[0] == last+(j ? 1000 : 0),
                      "causal target selection");
                for (int k = last-3; k <= last; ++k)
                    check(*a.token_key(k) == k+25+(k >= start ? 1000 : 0),"causal pool");
                auto s = c.view(2,j);
                check(s.first() == last-511 && s.row(s.first())[0] == s.first()+2,"causal ring");
                rejects([&]{ s.row(last+1); });
            }
            c.commit(0);
            stage(c,block,2000);
            rejects([&]{ c.verify(8); });
            c.verify(accepted);
            rejects([&]{ c.view(1,1); });
            int end = start+accepted+1;
            auto id = [&](int i) { return i < start ? i : i+2000; };
            check(c.size() == end && c.history().prev == id(end-1) &&
                  c.history().prev2 == id(end-2),"token history rollback");
            for (int l = 0; l < layers; ++l) {
                auto a = c.view(l);
                check(a.first() == (dsa(l) ? 0 : end-window) && a.end == end,"visible range");
                rejects([&]{ a.row(a.first()-1); });
                rejects([&]{ a.row(end); });
                for (int i = a.first(); i < end; ++i)
                    check(a.row(i)[kv_dim-1] == id(i)+l,"wrapped KV");
                if (!dsa(l)) continue;
                check(a.sealed() == end/4 && a.tail() == end%4,"partial group");
                for (int i = 0; i < a.sealed(); ++i)
                    check(a.groups[i*index_dim] == id(4*i+3)+l,"compressed key");
                for (int i = end-4; i < end; ++i)
                    check(*a.token_key(i) == id(i)+l,"token key");
                if (a.selected) check(a.selected[0] == id(end-1),"DFly capture");
            }
            stage(c,8,3000);
            c.commit(0);
            for (int l : shared_layers)
                check(c.view(l).selected[0] == id(end-1),"repeated rejection");
            int t = 1;
            c.begin(&t,1);
            c.append(1);
            rejects([&]{ c.commit(1); });
            c.commit(0);
            ++cases;
        }
    }
    std::cout << "cache PASS " << cases << " cases x 42 layers, full reject + verify + abort" << std::endl;
}

int requested_ctx() {
    const char* s = std::getenv("MAX_CTX");
    if (!s) return 0;
    int ctx = 0;
    auto end = s+std::strlen(s);
    auto parsed = std::from_chars(s,end,ctx);
    if (parsed.ec != std::errc{} || parsed.ptr != end || ctx < 1 || ctx > 1048576)
        throw std::invalid_argument("MAX_CTX must be an integer in [1,1048576]");
    return ctx;
}

void plans(const Catalog& cat, int requested) {
    std::cout << "RAM available " << available_ram()/MiB << " MiB\n";
    auto sizes = requested ? std::vector<int>{requested} : std::vector<int>{4096,32768,131072};
    for (auto ctx : sizes) {
        auto bytes = cache_bytes(ctx);
        auto b = RuntimeBudget{ctx}.loader();
        auto p = plan_placement(cat,b);
        std::cout << "ctx " << ctx << " cache " << bytes.total() << " mla " << bytes.mla
                  << " index " << bytes.index << " gpu_reserve " << b.gpu_reserve[0] << ' '
                  << b.gpu_reserve[1] << " experts " << p.gpu_experts[0] << ' ' << p.gpu_experts[1]
                  << ' ' << experts-p.gpu_experts[0]-p.gpu_experts[1]
                  << " payload " << p.gpu_bytes[0] << ' ' << p.gpu_bytes[1] << ' ' << p.host_bytes
                  << std::endl;
        check(p.host_bytes+b.host_reserve+32*MiB+8*page <= 57*GiB,"RAM");
    }
    auto b = RuntimeBudget{}.loader();
    b.host_limit = GiB;
    rejects([&]{ plan_placement(cat,b); });
    rejects([&]{ plan_placement(cat,RuntimeBudget{1048576}.loader()); });
}

void fixtures(const Catalog& c, Engram& e) {
    const int ids[] = {120000,pad,120120,120124,17,61,345,60};
    const size_t rows[] = {4258903,8690649,2399484,6924139};
    const size_t off[] = {817709528,1668604760,460701080,1329434840};
    const BF words[][4] = {{0x3e2a,0xbf59,0xbd92,0x3f8b},{0x3ecf,0xbfe4,0x3f91,0xbf1d},
                           {0x3f0d,0xbd6d,0x3a59,0x3e84},{0xbdcf,0xbdff,0xbe6c,0xbe44}};
    e.prefetch({},ids,block);
    for (int i = 0; i < 4; ++i) {
        int l = engram_layers[i];
        auto hashes = e.hash(l,ids[0],{});
        const auto& table = c.tables().at(l);
        auto& batch = e.rows(l);
        check(batch.live == 0xf1 && hashes[0].row == rows[i],"R1 hash");
        check(c.at(table.name).offset + row_bytes*hashes[0].row == off[i],"R1 offset");
        check(!std::memcmp(batch.data[0].data(),words[i],8),"R1 row bytes");
        if (!i) check(table.starts[8]+hashes[8].row == 91716212,"trigram");
        auto single = e.hash(l,17,{120124,120120});
        EngramReader reader(c);
        Row ref[heads];
        reader.gather(single.data(),ref,heads);
        check(!std::memcmp(ref,&batch.data[4*heads],sizeof ref),"masked history");
    }
    std::cout << "Engram R1 PASS four rows, trigram, visual masks" << std::endl;
}

BF sample(unsigned i) {
    auto v = float(int((i*1664525u+1013904223u)>>24)-128)/128.f;
    unsigned u;
    std::memcpy(&u,&v,sizeof u);
    return BF(u>>16);
}

template<class T>
void dump(const std::string& path, const T* device, size_t count) {
    std::vector<T> h(count);
    HY4_HIP(hipMemcpy(h.data(),device,count*sizeof(T),hipMemcpyDeviceToHost));
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<char*>(h.data()),h.size()*sizeof(T));
    check(bool(out),"write dump");
}

void engram_measure(const Catalog& cat) {
    Engram e(cat);
    fixtures(cat,e);
    Weights w(cat);
    EngramProjection proj(w);
    constexpr int elements = block*4*width;
    std::vector<BF> h(elements);
    for (int i = 0; i < elements; ++i) h[i] = sample(i*729);
    DeviceBuffer<BF> x(elements);
    for (int l : engram_layers) {
        HY4_HIP(hipMemcpy(x.ptr,h.data(),elements*2,hipMemcpyHostToDevice));
        const auto& rows = e.rows(l);
        std::ofstream raw("build/rows-"+std::to_string(l)+".bin",std::ios::binary);
        raw.write(reinterpret_cast<const char*>(rows.data.data()),sizeof rows.data);
        check(bool(raw),"row dump");
        proj.apply(rows,x.ptr);
        dump("build/engram-"+std::to_string(l)+".bin",x.ptr,elements);
    }
    std::vector<double> dispatch, ready, combined;
    for (int it = -5; it < 100; ++it) {
        int token = 211+it;
        auto t = Clock::now();
        e.prefetch({token+1,token+2},&token,1);
        double sent = us(t);
        for (int l : engram_layers) (void)e.rows(l);
        double io = us(t);
        e.prefetch({token+9,token+7},&token,1);
        for (int l : engram_layers) proj.apply(e.rows(l),x.ptr);
        HY4_HIP(hipDeviceSynchronize());
        if (it >= 0) {
            dispatch.push_back(sent);
            ready.push_back(io);
            combined.push_back(us(t)-io);
        }
    }
    report("hash+submit",dispatch);
    report("hash+64 rows ready",ready);
    report("hash+AIO+4 projections",combined);
}

// Standalone fixture: real weights, deterministic synthetic target state.
// The last captured selection is reversed by group, with holes at short ctx.
void synthetic_prefix(Cache& c, int n) {
    int ids[block]{};
    std::vector<BF> data(n*kv_dim);
    std::vector<int> indices(topk,-1);
    for (int j = 0; j < std::min(n,topk); ++j)
        indices[n < 1024 ? 2*j : j] = n-4-4*(j/4)+j%4;
    while (c.size() < n) {
        c.begin(ids,block);
        for (int l = 0; l < layers; ++l) {
            for (int j = 0; j < block; ++j) {
                auto w = c.append(l);
                if (!w.position) {
                    HY4_HIP(hipMemset(w.kv,0,c.view(l).capacity*kv_dim*2));
                    if (w.token_key) HY4_HIP(hipMemset(w.token_key,0,12*index_dim*2));
                    if (w.selected) {
                        HY4_HIP(hipMemset(w.selected,255,(block+1)*topk*sizeof(int)));
                        for (int i = 0; i < n*kv_dim; ++i) data[i] = sample(i*157u+l*993u);
                        HY4_HIP(hipMemcpy(w.kv,data.data(),data.size()*2,hipMemcpyHostToDevice));
                    }
                }
                if (w.position == n-1 && w.selected)
                    HY4_HIP(hipMemcpy(w.selected,indices.data(),topk*sizeof(int),hipMemcpyHostToDevice));
                if (w.position == 3 && w.seal) HY4_HIP(hipMemset(w.seal,0,n/4*index_dim*2));
            }
        }
        c.commit(block);
    }
}

// Poison every speculative selection with a one-past-end index. It must
// never be observed after abort, and must raise after commit.
void poison(Cache& c) {
    int ids[block]{};
    int bad = c.size()+block;
    c.begin(ids,block);
    for (int l = 0; l < layers; ++l) {
        for (int j = 0; j < block; ++j) {
            auto w = c.append(l);
            HY4_HIP(hipMemsetAsync(w.kv,0,kv_dim*2));
            if (w.token_key) HY4_HIP(hipMemsetAsync(w.token_key,0,index_dim*2));
            if (w.seal) HY4_HIP(hipMemsetAsync(w.seal,0,index_dim*2));
            if (w.selected) {
                HY4_HIP(hipMemsetAsync(w.selected,255,topk*sizeof(int)));
                HY4_HIP(hipMemcpy(w.selected,&bad,sizeof bad,hipMemcpyHostToDevice));
            }
        }
    }
}

void show(const Proposal& p) {
    std::cout << " tokens";
    for (int i : p.ids) {
        check(i >= 0 && i < vocab,"draft token");
        std::cout << ' ' << i;
    }
    std::cout << " confidence";
    for (float x : p.confidence) {
        check(x >= 0 && x <= 1,"confidence");
        std::cout << ' ' << x;
    }
    std::cout << std::endl;
}

// Separate event-instrumented passes; wall samples below never record events.
void profile(DFly& draft, const BF* h, Cache& cache) {
    static hipEvent_t events[64];
    static const char* names[64];
    static int count;
    auto mark = [](const char* name, hipStream_t s) {
        check(count < 64,"profile capacity");
        names[count] = name;
        HY4_HIP(hipEventRecord(events[count++],s));
    };
    for (auto& e : events) HY4_HIP(hipEventCreate(&e));
    std::map<std::string,double> totals;
    constexpr int passes = 8;
    for (int k = 0; k < passes; ++k) {
        count = 0;
        mark("start",nullptr);
        draft.propose(120000,h,cache,nullptr,-1,mark);
        for (int i = 1; i < count; ++i) {
            float ms;
            HY4_HIP(hipEventElapsedTime(&ms,events[i-1],events[i]));
            totals[names[i]] += ms*1000/passes;
        }
    }
    for (auto e : events) HY4_HIP(hipEventDestroy(e));
    std::cout << "profile mean us:";
    for (auto& [name,t] : totals) std::cout << ' ' << name << '=' << t;
    std::cout << std::endl;
}

// Fixed inputs only. No graph can be replayed after the target advances
// without rebinding the anchor, selected views, position and target pointer.
void graph_measure(DFly& d, const BF* h, Cache& c, const Proposal& p) {
    hipStream_t s;
    hipGraph_t graph;
    hipGraphExec_t exec;
    HY4_HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    HY4_HIP(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));
    d.enqueue(120000,h,c,s);
    HY4_HIP(hipStreamEndCapture(s,&graph));
    HY4_HIP(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    std::vector<double> times;
    for (int i = -3; i < 32; ++i) {
        auto start = Clock::now();
        HY4_HIP(hipGraphLaunch(exec,s));
        auto next = d.collect(s);
        double t = us(start);
        check(!std::memcmp(&next,&p,sizeof p),"graph != eager");
        if (i >= 0) times.push_back(t);
    }
    report("fixed graph through D2H",times);
    HY4_HIP(hipGraphExecDestroy(exec));
    HY4_HIP(hipGraphDestroy(graph));
    HY4_HIP(hipStreamDestroy(s));
}

// The synthetic cache commits zero IDs. A text anchor forces a miss;
// exercise the real confidence head without mixing this into wall timing.
void hybrid_smoke(DFly& draft, const BF* h, const Cache& cache) {
    SuffixIndex s;
    std::vector<int> prompt(cache.size(),0);
    s.reset(prompt.data(),cache.size());
    Proposal actual{};
    int calls = 0;
    auto propose = [&](int a) {
        ++calls;
        return actual = draft.propose(a,h,cache);
    };
    auto p = hybrid(s,17,VerifyCost(.02,.60,.65),propose);
    check(p.drafted && calls == 1 && !p.order && p.ids[0] == 17 &&
          std::equal(p.ids+1,p.ids+p.rows,actual.ids),"DFly hybrid prefix");
    auto cold = hybrid(s,17,VerifyCost(.1,0),propose);
    check(calls == 1 && !cold.drafted && cold.rows == 1,"cold prefilter");
    std::cout << "hybrid DFly miss rows " << p.rows << " cold-only " << cold.rows << std::endl;
}

// Synthetic prefix, real weights. Compare the *entire* corrected control
// surface, not just the argmax. Never include this in draft timings.
void beam_check(Weights& w, DFly& greedy, const BF* h, const Cache& c) {
    const auto ref = greedy.propose(120000,h,c);
    std::vector<BF> logits(queries*vocab), actual(logits.size());
    auto read = [](DFly& d, std::vector<BF>& out) {
        HY4_HIP(hipMemcpy(out.data(),d.logits(),out.size()*sizeof(BF),hipMemcpyDeviceToHost));
    };
    read(greedy,logits);
    auto value = [&](int i) {
        uint32_t bits = uint32_t(logits[i])<<16;
        float x;
        std::memcpy(&x,&bits,sizeof x);
        return x;
    };
    // Independent full-vocabulary denominator; exclude specials only from
    // selection. Slot zero has a single parent for every beam width.
    int first = -1, second = -1;
    for (int i = 0; i < vocab; ++i) {
        if (!SuffixIndex::text(i)) continue;
        if (first < 0 || value(i) > value(first)) {
            second = first;
            first = i;
        } else if (second < 0 || value(i) > value(second)) second = i;
    }
    double sum = 0;
    for (int i = 0; i < vocab; ++i) sum += std::exp(double(value(i))-value(ref.ids[0]));
    double logp = double(value(first))-value(ref.ids[0])-std::log(sum);
    for (int b : {2,4}) {
        DFly trial(w,Activations::dynamic_fp8,b);
        const auto p = trial.propose(120000,h,c);
        read(trial,actual);
        check(p.beam == b && logits == actual &&
              !std::memcmp(p.ids,ref.ids,sizeof p.ids) &&
              !std::memcmp(p.confidence,ref.confidence,sizeof p.confidence),"greedy control changed");
        const auto& root = p.winner[0];
        check(root.ids[0] == first && root.sibling[0] == second &&
              std::abs(root.logp-logp) < 1.e-4,"LC shortlist or logsumexp");
        for (int v = 2; v <= block; ++v) {
            HybridPlan plan;
            plan.rows = v;
            plan.rerank(p);
            check(p.winner[v-2].logp <= (v == 2 ? 0.f : p.winner[v-3].logp),
                  "increasing beam mass");
        }
        auto repeat = trial.propose(120000,h,c);
        check(!std::memcmp(&repeat,&p,sizeof p),"nondeterministic beam");
        std::cout << "LC control exact ctx=" << c.size() << " B=" << b
                  << " logits=" << logits.size() << " ids+confidence=" << queries << '\n';
    }
}

void dfly_measure(const Catalog& cat, bool beam_only = false) {
    int device;
    HY4_HIP(hipGetDevice(&device));
    hipDeviceProp_t props{};
    HY4_HIP(hipGetDeviceProperties(&props,device));
    std::cout << "GPU" << device << ' ' << props.gcnArchName << std::endl;
    Weights w(cat);
    DFly draft(w), control(w,Activations::bf16);
    std::cout << "resident DFly + embedding bytes " << w.bytes() << std::endl;
    DeviceBuffer<BF> hidden(width);
    std::vector<BF> h(width);
    for (int i = 0; i < width; ++i) h[i] = sample(i*729);
    HY4_HIP(hipMemcpy(hidden.ptr,h.data(),width*2,hipMemcpyHostToDevice));
    for (int n : {64,2048}) {
        Cache c(n+block,device);
        synthetic_prefix(c,n);
        if (beam_only) {
            beam_check(w,draft,hidden.ptr,c);
            check(c.size() == n && !c.active(),"beam modified target state");
            continue;
        }
        for (DFly* d : {&draft,&control}) {
            if (n > 64 && d == &control) continue;
            std::string name = d == &draft ? "A8" : "A16";
            auto p = d->propose(120000,hidden.ptr,c);
            std::cout << "draft " << name << " ctx " << n;
            show(p);
            {
                if (n != 64) name += "-"+std::to_string(n);
                dump(std::string("build/hidden-")+name+".bin",d->normalized_hidden(),queries*width);
                dump(std::string("build/logits-")+name+".bin",d->logits(),queries*vocab);
                std::vector<BF> logits(queries*vocab);
                HY4_HIP(hipMemcpy(logits.data(),d->logits(),logits.size()*2,hipMemcpyDeviceToHost));
                auto ordered = [](BF v) { return v & 0x8000 ? -int(v & 0x7fff) : int(v); };
                for (int i = 0; i < queries; ++i) {
                    auto row = logits.begin()+i*vocab;
                    auto best = std::max_element(row,row+vocab,[&](BF a, BF b) {
                        return ordered(a) < ordered(b);
                    });
                    check(best-row == p.ids[i],"incorrect greedy LC argmax");
                }
                std::ofstream out(std::string("build/conf-")+name+".bin",std::ios::binary);
                out.write(reinterpret_cast<const char*>(p.confidence),sizeof p.confidence);
                check(bool(out),"confidence dump");
            }
            std::vector<double> times;
            for (int i = -3; i < 32; ++i) {
                auto start = Clock::now();
                auto next = d->propose(120000,hidden.ptr,c);
                double t = us(start);
                check(!std::memcmp(&next,&p,sizeof p),"nondeterministic draft");
                if (i >= 0) times.push_back(t);
            }
            report("fuse through D2H",times);
            if (d == &draft) {
                profile(*d,hidden.ptr,c);
                graph_measure(*d,hidden.ptr,c,p);
            }
        }
        check(c.size() == n && !c.active(),"draft modified target state");
        for (int l : shared_layers) {
            std::vector<BF> kv(n*kv_dim);
            HY4_HIP(hipMemcpy(kv.data(),c.view(l).kv,kv.size()*2,hipMemcpyDeviceToHost));
            for (int i = 0; i < n*kv_dim; ++i)
                check(kv[i] == sample(i*157u+l*993u),"draft wrote target KV");
        }
        hybrid_smoke(draft,hidden.ptr,c);
        auto before = draft.propose(120000,hidden.ptr,c);
        poison(c);
        rejects([&]{ draft.propose(120000,hidden.ptr,c); });
        c.commit(0);
        auto replay = draft.propose(120000,hidden.ptr,c);
        check(!std::memcmp(&before,&replay,sizeof replay),"rejected selection leaked");
        poison(c);
        c.verify(7);
        rejects([&]{ draft.propose(120000,hidden.ptr,c); });
        std::cout << "GPU rollback replay and invalid selection PASS" << std::endl;
    }
}

void live_load(const Catalog& cat, int requested) {
    RuntimeBudget b{requested ? requested : 131072};
    std::cout << "load max_ctx " << b.max_ctx << " cache " << cache_bytes(b.max_ctx).total() << std::endl;
    auto t = Clock::now();
    Model m(cat,b.loader());
    auto p = m.placement();
    std::cout << "load seconds " << us(t)/1.e6 << " experts " << p.gpu_experts[0] << ' '
              << p.gpu_experts[1] << " host bytes " << p.host_bytes << std::endl;
    Cache c(b.max_ctx);
    Weights w(cat,&m);
    DFly d(w);
    Engram e(cat);
    EngramProjection proj(w);
    int token = 120000;
    e.prefetch({},&token,1);
    DeviceBuffer<BF> h(4*width);
    HY4_HIP(hipMemset(h.ptr,0,4*width*2));
    proj.apply(e.rows(1),h.ptr);
    show(d.propose(token,h.ptr,c));
    for (int i : {0,1}) {
        auto info = gpu_info(i);
        std::cout << "GPU" << i << " used/free " << info.used << ' ' << info.total-info.used << std::endl;
        check(info.total-info.used >= b.safety_per_gpu+b.workspace[i],"workspace");
    }
    std::cout << "available RAM " << available_ram() << " bytes" << std::endl;
    check(available_ram() >= b.host_reserve,"RAM after load");
}

}  // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    if (argc == 2 && std::string(argv[1]) == "cache") { cache_check(); return 0; }
    std::string mode = argc > 1 ? argv[1] : "";
    bool second = argc == 4 && mode == "dfly" && std::string(argv[3]) == "1";
    if (argc != 3 && !second) throw std::invalid_argument("use run_l3.sh or run_l6.sh");
    HY4_HIP(hipSetDevice(second ? 1 : 0));
    Catalog c(argv[2]);
    if (mode == "plan") plans(c,requested_ctx());
    else if (mode == "dfly" || mode == "beam") dfly_measure(c,mode == "beam");
    else if (mode == "engram") engram_measure(c);
    else if (mode == "load") live_load(c,requested_ctx());
    else throw std::invalid_argument("mode");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "L3: " << e.what() << '\n';
    return 1;
}
