// CPU only: c++ -std=c++17 -O2 engine/server/test_spec.cpp -o engine/target/build/test_spec
#include "worker.hpp"
#include "../target/layout.hpp"
#include <iostream>

using namespace hy4;
using namespace hy4::target;
using std::vector;

namespace {
#define require(expr) do { if (!(expr)) throw std::logic_error(#expr); } while (false)

// Monotone target, first two draft calls wrong even at high confidence.
struct Sequence {
    int k = 0;
    vector<int> ids;
    float post[runtime::width*max_batch]{};
    int length() const { return int(ids.size()); }
    bool reusable(int) const { return true; }
    void rewind(int n) {
        k = std::max(0,k-(length()-n));
        ids.resize(n);
    }
    int chunk_size() const { return 0; }
    size_t cold_panel_bytes() const { return sizeof(Expert); }
    void set_image(Image) { throw std::logic_error("image in text mode"); }
    int screen(const int*,int) { throw std::logic_error("screen"); }
    vector<float> prefill(const vector<int>&,bool) { throw std::logic_error("bulk"); }
    Capture capture() {
        Capture c{nullptr,post,{},length(),k};
        for (int l : runtime::shared_layers)
            c.kv[l] = {post,KVFormat::q8_0_v1,512};
        return c;
    }
    vector<int> greedy(vector<int> block, StepStats* stats) {
        k = int(block.size());
        stats->cold_jobs = 300+200*(k-1);
        ids.insert(ids.end(),block.begin(),block.end());
        for (int& id : block) ++id;
        return block;
    }
};

void drive_test() {
    Sequence f;
    const vector<int> prompt{1,2,3};
    auto ref = drive(f,prompt,31,{},{});
    auto tip = f.ids;
    for (bool bypass : {false,true}) for (bool bad : {true,false}) {
        f.rewind(0);
        Options opt;
        opt.online_width = true;
        opt.bypass = bypass;
        vector<int> seen;
        auto draft = [&](int a,const runtime::TargetPrefix& p,double*) {
            require(p.length == f.length() && p.hidden == f.post+(f.k-1)*runtime::width);
            require(p.kv.front().format == KVFormat::q8_0_v1 && a == f.ids.back()+1);
            seen.push_back(a);
            runtime::Proposal d{};
            for (int i=0;i<runtime::queries;++i) {
                d.ids[i] = ++a;
                d.confidence[i] = 1;
            }
            if (bad && seen.size() <= 2) d.ids[0] = 99;
            return d;
        };
        auto g = drive(f,prompt,31,draft,opt);
        require(g.tokens == ref.tokens && f.ids == tip);
        int skipped = 0;
        for (const auto& r : g.rounds) if (r.bypassed) {
            ++skipped;
            require(!r.drafted && r.committed == 1 && r.predictions.size() == 1);
        }
        require(skipped == (bad && bypass ? 4 : 0));
        if (bad) require(seen.at(2) == (bypass ? 10 : 6));
        require(g.rounds.back().position+g.rounds.back().committed == f.length());
    }
    DraftGate gate;
    Round loss{};
    loss.drafted = true;
    loss.committed = 1;
    gate.observe(loss);
    gate.observe(loss);
    runtime::SuffixIndex index;
    int ids[]{8,9,1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7,8,9,1,2,3,4,5};
    index.reset(ids,int(std::size(ids)));
    require(index.lookup(6).order == 8 && index.lookup(6).shared >= 3);
    require(!gate.skip(index,6)); // strong repeated suffix is still free
    require(gate.skip(index,10));
    while (gate.remaining) require(gate.skip(index,10));
    for (int wait : {8,16,16}) {
        gate.observe(loss);
        for (int i = 0; i < wait; ++i) require(gate.skip(index,10));
        require(!gate.skip(index,10));
    }
    Round hit = loss;
    hit.committed = 2;
    gate.observe(hit);
    require(!gate.skip(index,10) && gate.delay == 4);
}

void worker_test() {
    Sequence f;
    auto generate = [&](const vector<int>& p, int n, Options opt) {
        opt.online_width = opt.bypass = true;
        return drive(f,p,n,[](int a,const runtime::TargetPrefix&,double*) {
            runtime::Proposal d{};
            for (int i=0;i<runtime::queries;++i) {
                d.ids[i] = ++a;
                d.confidence[i] = 1;
            }
            return d;
        },opt);
    };
    bool corrupt = false;
    auto reference = [&](const vector<int>& p, int n) {
        require(!f.length());
        auto y = drive(f,p,n,{},{}).tokens;
        if (corrupt) ++y.back();
        return y;
    };
    std::istringstream commands("6 0 1 2\ngo\ngo\n2 1 1 2\ncancel\n");
    std::ostringstream output;
    server::serve(f,64,generate,commands,output,{},false,reference);
    require(!f.length() && output.str() ==
            "ready 64\nbegin 0\nblock 3\nblock 4 5 6 7 8\ndone 7\nbegin 0\nblock 3\ndone 0\n");
    corrupt = true;
    std::istringstream bad("6 0 1 2\ngo\ngo\n");
    std::ostringstream rejected;
    try {
        server::serve(f,64,generate,bad,rejected,{},false,reference);
        require(false);
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "worker speculative greedy mismatch");
        require(!f.length() && rejected.str() == "ready 64\nbegin 0\nblock 3\n");
    }
    std::istringstream image("image 1 2 4 1 120120\n");
    try {
        server::serve(f,64,generate,image,rejected,{},false);
        require(false);
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()) == "text-only worker");
    }
}

void budget_test() {
    for (int n : {4096,32768}) {
        Budget bf;
        bf.omit_vision = bf.partial_stripes = true;
        int chunk = n == 4096 ? 0 : 128;
        Budget frozen = bf, expanded = bf;
        frozen.reinvest = false;
        Layout{n,chunk,KVFormat::bf16}.reserve(bf,true,true);
        Layout q{n,chunk,KVFormat::q8_0_v1};
        q.reserve(frozen,true,true);
        q.reserve(expanded,true,true);
        require(expanded.extra_host_bytes == 512*MiB && expanded.host_reserve >= 2*GiB);
        require(bf.gpu_reserve == frozen.gpu_reserve);
        require(expanded.kv_credit == size_t(n)*12*480);
        require(bf.gpu_reserve[0]-expanded.gpu_reserve[0] == expanded.kv_credit);
    }
}
} // namespace

int main() {
    drive_test();
    worker_test();
    budget_test();
    std::cout << "causal skip, resume, exact tip, serial audit, text-only and Q8 budget PASS\n";
}
