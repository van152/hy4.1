#include "../server/sessions.hpp"
#include <cstring>
#include <iostream>
#include <numeric>

using namespace hy4;
using namespace hy4::target;
using Tree = runtime::PrefixTree;
using std::vector;

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Execute the production W4 kernel, not a bandwidth or token-count model.
// Two cold ranks per row, with 0, 1 or 2 shared panels. Hot holes stay masked.
void panels() {
    auto weights = std::make_unique<Expert[]>(4);
    uint32_t seed = 19;
    auto fill = [&](auto& packed, auto& scales) {
        for (auto& row : packed) for (auto& w : row) w = seed = seed*1664525u+1013904223u;
        for (auto& row : scales) for (auto& s : row) s = 0x3b80;
    };
    for (int i = 0; i < 4; ++i) {
        fill(weights[i].gu,weights[i].gu_scale);
        fill(weights[i].down,weights[i].down_scale);
    }
    int slots[experts];
    ExpertView table[experts]{};
    std::fill_n(slots,experts,-1);
    for (int i = 0; i < 4; ++i) {
        slots[i] = i;
        auto& w = weights[i];
        table[i] = {w.gu,w.gu_scale,w.down,w.down_scale};
    }
    vector<float> x(2*dim), gains(2*routes), mid(2*routes*dim), part(mid.size());
    vector<float> pair(2*dim), serial(2*dim);
    for (int i = 0; i < 2*dim; ++i) x[i] = (i%71-35)*.013f;
    for (int i = 0; i < 2*routes; ++i) gains[i] = (i+1)*.012f;
    for (int overlap : {0,1,2}) {
        int ids[2*routes];
        std::iota(ids,ids+2*routes,4);
        ids[2] = 0;
        ids[14] = 1;
        ids[routes+3] = 2-overlap;
        ids[routes+11] = 3-overlap;
        auto run = [&](const Plan& p, int offset, float* y) {
            cpu_moe(p,{weights.get(),p.jobs.data(),x.data()+offset*dim,
                       gains.data()+offset*routes,mid.data(),part.data(),y});
        };
        for (int b : {0,1}) run(Plan(1,ids+b*routes,slots),b,serial.data()+b*dim);
        Plan p(2,ids,slots);
        check(int(p.jobs.size()) == 4-overlap && p.offsets[2]-p.offsets[1] == overlap,
              "wrong cold union or padded job");
        // The target uses the loader's four-range ExpertView table.
        cpu_moe(p,{nullptr,p.jobs.data(),x.data(),gains.data(),mid.data(),part.data(),
                   pair.data(),nullptr,table});
        check(!std::memcmp(pair.data(),serial.data(),pair.size()*sizeof(float)),"W4 parity");
        check(std::all_of(pair.begin(),pair.end(),[](float v) { return std::isfinite(v); }) &&
              std::any_of(pair.begin(),pair.end(),[](float v) { return v != 0; }) &&
              !std::equal(pair.begin(),pair.begin()+dim,pair.begin()+dim),"trivial panel output");
        std::cout << "m2=" << overlap << " jobs=4->" << p.jobs.size()
                  << " W4_bytes=" << p.jobs.size()*sizeof(Expert) << " bit_equal=" << pair.size() << '\n';
    }
}

// Deterministic CPU target for exercising both real native serving loops.
// Output depends on the entire ordered history, not just the last token.
struct Fake {
    static constexpr int cap = 256;
    vector<int> ids[2];
    int slot = 0, pairs = 0;
    vector<std::byte> bytes[2][runtime::layers];
    Tree::View view[2];
    Fake() {
        for (int s : {0,1}) for (int l = 0; l < runtime::layers; ++l) {
            auto& data = bytes[s][l];
            data.resize(cap*(1152+512+128));
            auto p = data.data();
            view[s].state[l] = {p,p+cap*1152,p+cap*(1152+128),cap,cap};
        }
    }
    int length() const { return int(ids[slot].size()); }
    int chunk_size() const { return 0; }
    void select(int s) { slot = s; }
    const vector<int>& tokens() const { return ids[slot]; }
    void rewind(int n) { ids[slot].resize(n); }
    void prefill(const vector<int>&) { throw std::logic_error("bulk"); }
    int screen(const int*,int) { throw std::logic_error("screen"); }
    Capture capture() { throw std::logic_error("draft"); }
    Tree::View prefix_view() {
        view[slot].high_water = length();
        return view[slot];
    }
    Tree::Turn restore(Tree& tree, const std::string& domain, const vector<int>& prompt) {
        rewind(0);
        return tree.restore(domain,prompt,prefix_view(),ids[slot]);
    }
    static int predict(const vector<int>& history) {
        if (history.back() == 33) return eos;
        int h = 17;
        for (int t : history) h = (h*31+t)%997;
        return 'A'+h%26;
    }
    vector<float> append(const vector<int>& x, void*, int, StepStats*) {
        vector<float> logits(x.size()*runtime::vocab);
        for (size_t i = 0; i < x.size(); ++i) {
            ids[slot].push_back(x[i]);
            logits[i*runtime::vocab+predict(ids[slot])] = 1;
        }
        return logits;
    }
    std::array<int,2> append_pair(std::array<int,2> anchors) {
        ++pairs;
        for (int i : {0,1}) {
            check(predict(ids[i]) == anchors[i],"pending anchor routed to peer");
            ids[i].push_back(anchors[i]);
        }
        return {predict(ids[0]),predict(ids[1])};
    }
};

void serve(Fake& f, int width, std::istream& in, std::ostream& out) {
    Tree::Layout layout{KVFormat::bf16,Topology::A0};
    vector<std::byte> pool(layout.page_bytes()[0]*6);
    Tree tree(layout,6,{pool.data(),nullptr},[](const vector<Tree::Copy>& ops) {
        for (auto& op : ops) std::memcpy(op.dst,op.src,op.bytes);
    });
    if (width == 2) server::serve_pair(f,tree,Fake::cap,in,out);
    else server::serve_serial(f,tree,Fake::cap,[&](const auto& p, int n, Options opt) {
        return drive(f,p,n,{},opt);
    },in,out);
}

void sessions() {
    Fake f;
    std::istringstream input(
        "start 0 6 repo 1 2 3 4 5 6 7 8 9 10\nstep 1\n"
        "start 1 4 repo 1 2 3\nstep 3\nstep 3\nstep 3\nstep 3\nend 1 1\n"
        "start 1 7 other 33\nstep 3\nend 1 1\nstep 1\nend 0 1\n"
        "start 1 2 repo 1 2 3 4 5 6 7 8 9 10\nstep 2\nend 1 0\n");
    std::ostringstream output;
    serve(f,2,input,output);
    check(f.pairs == 3 && f.ids[1].empty() && f.ids[0].size() == 15,"C2 ticks, cancel or anchor lag");
    check(output.str().find("begin 1 9\n") != std::string::npos,"missing exact hit after rebase");
    auto extract = [](const std::string& text, int slot, int count) {
        std::istringstream lines(text);
        std::string line;
        vector<int> tokens;
        while (int(tokens.size()) < count && std::getline(lines,line)) {
            std::istringstream fields(line);
            std::string op;
            int s, id;
            if (fields >> op >> s >> id && op == "block" && s == slot) tokens.push_back(id);
        }
        check(int(tokens.size()) == count,"missing outputs");
        return tokens;
    };
    for (int i : {0,1}) {
        Fake ref;
        int count = i ? 4 : 6;
        std::string script = i ? "start 0 4 repo 1 2 3\n" :
                                 "start 0 6 repo 1 2 3 4 5 6 7 8 9 10\nstep 1\n";
        for (int j = 0; j < count; ++j) script += "step 1\n";
        std::istringstream serial(script+"end 0 1\n");
        std::ostringstream baseline;
        serve(ref,1,serial,baseline);
        check(extract(baseline.str(),0,count) == extract(output.str(),i,count),"C1/C2 greedy parity");
        if (!i) check(ref.ids[0] == f.ids[0],"C1/C2 history parity");
    }
    std::cout << "C1/C2 exact 10 tokens, 3 paired ticks, refill EOS and cancel PASS\n";
}
}

int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "--worker") {
        int width = std::stoi(argv[2]);
        std::cout << "{\"capacity\":256,\"protocol\":2,\"dfly\":0,\"max_batch\":"
                  << width << "}" << std::endl;
        Fake f;
        serve(f,width,std::cin,std::cout);
        return 0;
    }
    panels();
    sessions();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
