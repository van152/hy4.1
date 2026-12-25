// CPU only: c++ -std=c++17 -O3 -Wall -Wextra bench_hybrid.cpp -o bench_hybrid
#include "hybrid.hpp"

#include <chrono>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

using namespace hy4::runtime;
namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Same result fields as DFly::propose, without HIP headers or libraries.
struct Mock : Proposal {
    Mock() : Proposal{} {
        std::iota(ids,ids+queries,20);
        std::fill_n(confidence,queries,1.f);
    }
};

void lookup_checks() {
    SuffixIndex s;
    check(!s.lookup(1).n,"empty");
    int overlap[] = {1,2,3,4,1,2};
    s.reset(overlap,6);
    auto m = s.lookup(3);
    check(m.order == 3 && m.n == 3 && std::equal(m.ids,m.ids+3,overlap+3),
          "committed overlap, not pending anchor");
    int collision[] = {10,51,30,44,11,20};  // 10*31+51 == 11*31+20
    s.reset(collision,6);
    check(!s.lookup(30).n && !s.lookup(3).n,"hash collision / reset");
    for (int stop : {-1,pad,120009,120025,120120,120124,vocab}) {
        int ids[] = {1,2,3,42,stop,8,1,2};
        s.reset(ids,8);
        check(s.lookup(3).n == 1 && !s.lookup(stop).n,"sentinel fence");
    }

    constexpr int n = SuffixIndex::capacity+17;
    std::vector<int> long_prompt(n);
    std::iota(long_prompt.begin(),long_prompt.end(),0);
    long_prompt[n-2] = 17;
    long_prompt[n-1] = 18;
    s.reset(long_prompt.data(),n);
    m = s.lookup(19);
    check(s.size() == n && m.n == 7 && m.ids[0] == 20,"prefill tail");
    s.append(long_prompt.data()+17,2);
    check(!s.lookup(19).n,"ring expiry");
}

void price_checks() {
    VerifyCost cold(.02,.60,.65), flat(.02,0), copied(.02,.60,1);
    check(std::abs(cold.cold_bytes[3]/1e9-1.941) < .001 &&
          flat.cold_bytes[7] > 4294967296. && copied.cold_bytes[0] == copied.cold_bytes[7],
          "R2 cold union");
    VerifyCost cost(1,1);
    double a[] = {.5,.5};
    cost.other_ms[1] = .5;
    check(cost.select(a,1) == 1,"tie narrow");
    cost.other_ms[1] = cost.other_ms[2] = .625;
    check(cost.select(a,2) == 3,"recover after negative marginal");
    cost.other_ms[2] = .875;
    check(cost.select(a,2) == 1,"conditional product, not sum");
    cost.other_ms[2] = std::numeric_limits<double>::quiet_NaN();
    check(cost.select(a,2) == 1,"invalid forecast");
}

void hybrid_checks() {
    int prompt[] = {1,2,3,4,5,6,7,8,20,21,22,23,24,25,26,
                    1,2,3,4,5,6,7,8,20,21,22,23,24,25,26,
                    1,2,3,4,5,6,7};
    SuffixIndex s;
    s.reset(prompt,37);
    VerifyCost cheap(1,1), priced(1,1), cold(1,.60);
    Mock d;
    int calls = 0;
    auto draft = [&](int a) { check(a == 8,"anchor"); ++calls; return d; };
    auto p = hybrid(s,8,cheap,draft);
    check(!calls && !p.drafted && p.rows == 8 && p.order == 8 && p.shared == 7 &&
          std::equal(p.ids,p.ids+8,prompt+7),"suffix bypass");
    check(hybrid(s,8,cold,draft).rows == 1 && !calls,"price suffix too");
    check(hybrid(s,8,cheap,draft,block,HybridPrior{0}).drafted && calls == 1,
          "disable bypass");
    prompt[8] = 99;
    s.reset(prompt,37);
    p = hybrid(s,8,cheap,draft);
    check(calls == 2 && p.drafted && !p.shared && p.agreement == 7,"conflicting sources");

    s.reset(prompt+15,22);  // one complete historical continuation
    for (int i = 0; i < block; ++i) priced.other_ms[i] = .90*i;
    d.ids[1] = 77;
    p = hybrid(s,8,priced,draft);
    check(p.agreement == 1 && p.rows == 2 && hybrid(s,8,cheap,draft).ids[2] == 77,
          "prefix agreement only, no splice");
    s.reset(prompt,7);
    check(hybrid(s,8,priced,draft).rows == 1,"no agreement boost");
    d = Mock{};
    for (int i = 0; i < block; ++i) priced.other_ms[i] = .25*i;
    check(hybrid(s,8,priced,draft).rows == 8,"high w_conf");
    d.confidence[0] = 0;
    p = hybrid(s,8,priced,draft);
    check(p.drafted && p.rows == 1,"low w_conf after paid draft");
    d.confidence[0] = 1;
    p = hybrid(s,8,cold,draft);
    check(p.rows == 1 && !p.drafted,"cold penalty should avoid even a perfect draft");
    VerifyCost startup(1,1);
    startup.draft_ms = 7;
    check(!hybrid(s,8,startup,draft).drafted,"draft cannot pay for itself");
    startup.draft_ms = 6;
    check(hybrid(s,8,startup,draft).rows == 8,"do not charge a sunk draft twice");
    d.confidence[3] = std::numeric_limits<float>::quiet_NaN();
    bool rejected = false;
    try { (void)hybrid(s,8,cheap,draft); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected,"nonfinite confidence must fail");
    d.confidence[3] = 1;
    d.ids[2] = 120025;
    int eos[] = {20,21,120025};
    p = hybrid(s,8,cheap,draft);
    check(p.rows == 3 && p.accepted(eos) == 2,"EOS as target bonus");

    d = Mock{};
    for (int a = 0; a < block; ++a) {
        s.reset(prompt,7);
        int before = calls;
        p = hybrid(s,8,cheap,draft,a+1);
        check(p.rows == a+1 && calls == before+(a != 0),"remaining budget");
        p = hybrid(s,8,cheap,draft);  // retry after abort; no history change
        int y[] = {20,21,22,23,24,25,26,77};
        y[a] = 77;  // correction or all-accepted bonus, later matches irrelevant
        check(p.accepted(y) == a && s.size() == 7 && !s.lookup(8).n,"greedy prefix");
        s.append(p.ids,a+1);  // mirror Cache::verify(a)
        check(s.size() == 8+a,"anchor lag");
        s.append(prompt,7);
        auto m = s.lookup(8);
        check(m.n == 7 && std::equal(m.ids,m.ids+a,y) && (a == 7 || m.ids[a] == 1),
              "no rejected tokens or pending bonus in history");
    }
}

using Clock = std::chrono::steady_clock;
double us(Clock::time_point t) {
    return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
}
void report(const char* name, std::vector<double>& v) {
    check(!v.empty(),"missing benchmark samples");
    std::sort(v.begin(),v.end());
    std::cout << name << " n=" << v.size() << " us p50/p95";
    for (double f : {.50,.95}) std::cout << ' ' << v[size_t(std::ceil(f*v.size()))-1];
    std::cout << '\n';
}

void bench() {
    constexpr int w = SuffixIndex::capacity;
    SuffixIndex s;
    std::vector<int> stream(3*w);
    for (int i = 0; i < 3*w; ++i) stream[i] = i < 2*w ? i%1021 : i;
    std::vector<double> build, update, hit, miss, plan;
    VerifyCost cost(.02,.60,.65);
    int sum = 0;
    for (int i = 0; i < 64; ++i) {
        auto t = Clock::now();
        s.reset(stream.data(),w);
        build.push_back(us(t));
        sum += s.lookup(stream[w]).order;
    }
    for (int i = w; i < 3*w; ++i) {
        auto t = Clock::now();
        auto m = s.lookup(stream[i]);
        double elapsed = us(t);
        (m.n ? hit : miss).push_back(elapsed);
        sum += m.order+m.shared+m.ids[0];
        t = Clock::now();
        auto p = hybrid(s,stream[i],cost,[](int){ return Mock{}; });
        plan.push_back(us(t));
        sum += p.rows+p.ids[p.rows-1];
        t = Clock::now();
        s.append(&stream[i],1);
        update.push_back(us(t));
    }
    std::cout << "window=" << w << " index_B=" << sizeof(s) << " checksum=" << sum << '\n';
    report("initial_reset+build",build);
    report("incremental_1",update);
    report("lookup_hit",hit);
    report("lookup_miss",miss);
    report("warm_lookup+policy_mock",plan);
}
}  // namespace

int main() {
    try {
        lookup_checks();
        price_checks();
        hybrid_checks();
        std::cout << "hybrid greedy CPU checks PASS\n";
        bench();
    } catch (const std::exception& e) {
        std::cerr << "hybrid: " << e.what() << '\n';
        return 1;
    }
}
