// CPU-only differential test: reconstruct the station/packet routing and
// compare the AVX2 stripe kernel to the original single-token implementation.
#include "plan.hpp"
#include "history.hpp"
#include <string>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>

using namespace hy4;
using namespace hy4::prefill;
namespace {
std::mt19937 rng(9);

void validate(const Schedule& a, const std::vector<int>& ids, int k, const Schedule::Owners& tier) {
    std::vector<int> seen(k*routes), owner(experts,-1);
    auto visit = [&](const Job& job, int e, int station) {
        if (e < 0 || e >= experts || job.count < 1 || job.count > max_batch ||
            (tier[e] < 0 ? station < 2 : station != tier[e]) ||
            (owner[e] != -1 && owner[e] != station)) throw std::logic_error("station");
        owner[e] = station;
        for (int j = 0; j < job.count; ++j) {
            int r = job.route[j];
            if (r < 0 || r >= k*routes || ids[r] != e || seen[r]++ ||
                bool(a.mask[r/routes] & (1u<<(r%routes))) != (station == 2))
                throw std::logic_error("route");
        }
    };
    for (auto& job : a.local.jobs) visit(job,job.expert,0);
    for (int i = 0; i < a.hot_tiles; ++i) visit(a.peer.jobs[i],a.peer.jobs[i].expert,1);
    for (auto& job : a.cpu.jobs) visit(job,job.expert,2);
    int next = a.hot_tiles;
    std::vector<int> panel_seen(experts);
    for (auto& p : a.packets) {
        if (p.start != next || p.count < 1 || p.count > panel) throw std::logic_error("packet");
        for (int j = 0; j < p.count; ++j)
            if (panel_seen.at(p.ids[j])++) throw std::logic_error("panel repeated");
        for (int j = 0; j < p.tiles; ++j) {
            auto& job = a.peer.jobs.at(next++);
            if (job.expert >= p.count || job.expert<0) throw std::logic_error("slot");
            visit(job,p.ids[job.expert],3);
        }
    }
    if (next != int(a.peer.jobs.size()) || std::count(seen.begin(),seen.end(),1) != k*routes)
        throw std::logic_error("missing");
}

void history(int block) {
    std::array<int,window> ring{};
    std::vector<int> tail;
    int groups = 0;
    for (int pos = 0; pos < 32768;) {
        int k = std::min(block,32768-pos);
        Suffix old(pos,pos), incoming(pos+k,k);
        std::vector<int> staged(old.rows+k,-1);
        old.spans([&](int row,int slot,int count) {
            std::copy_n(ring.begin()+slot,count,staged.begin()+row);
        });
        std::iota(staged.begin()+old.rows,staged.end(),pos);
        for (int i = 0; i < int(staged.size()); ++i)
            if (staged[i] != pos-old.rows+i) throw std::logic_error("stale ring row");
        for (int b = 0; b < k;) {
            int n = query_tile(pos+b,k-b,true);
            if (n <= 0 || n > 32 || n > k-b || (pos+b<2048 && pos+b+n>2048))
                throw std::logic_error("mixed sparse tile");
            for (int j = b; j < b+n; ++j) {
                int end = old.rows+j;
                if (staged[end] != pos+j || staged[std::max(0,end-511)] != std::max(0,pos+j-511))
                    throw std::logic_error("SWA eviction");
            }
            b += n;
        }
        incoming.spans([&](int row,int slot,int count) {
            std::copy_n(staged.end()-incoming.rows+row,count,ring.begin()+slot);
        });
        Groups g(pos,k);
        if (g.first != groups || g.carry != int(tail.size())) throw std::logic_error("carry");
        for (int i=0;i<k;++i) tail.push_back(pos+i);
        for (int i=0;i<4*g.completed;++i)
            if (tail.at(i)!=4*groups+i) throw std::logic_error("group gap");
        groups += g.completed;
        tail.erase(tail.begin(),tail.begin()+4*g.completed);
        if (int(tail.size())!=g.tail || g.tail>=4) throw std::logic_error("group tail");
        pos += k;
    }
    if (groups!=8192 || !tail.empty()) throw std::logic_error("incomplete history");
}

// Optional layer-major text trace (k, then k*16 expert IDs) from routes.npz.
void replay() {
    size_t rows = 0, cold = 0, streamed = 0;
    int k;
    while (std::cin>>k) {
        if (k<1 || k>1024) throw std::invalid_argument("length");
        std::vector<int> ids(k*routes);
        for (int& e : ids) if (!(std::cin>>e)) throw std::invalid_argument("short trace");
        Schedule a(k,ids.data(),32,96,Policy::split);
        validate(a,ids,k,Schedule::prefix(32,96));
        rows += k;
        cold += a.cold;
        streamed += a.streamed;
    }
    if (!rows || !std::cin.eof()) throw std::runtime_error("bad trace");
    std::cout << "trace routes=" << rows*routes << " cold=" << cold
              << " scheduled_to_VII=" << streamed << '\n';
}

void compare() {
    constexpr int k = 19, n = 19;
    auto weights = std::make_unique<Expert[]>(n);
    for (int i = 0; i < n; ++i) {
        auto& w = weights[i];
        for (auto& row : w.gu) for (auto& x : row) x = rng();
        for (auto& row : w.down) for (auto& x : row) x = rng();
        for (auto& row : w.gu_scale) for (auto& x : row) x = 0x3a80+rng()%128;
        for (auto& row : w.down_scale) for (auto& x : row) x = 0x3a80+rng()%128;
    }
    std::vector<int> ids(k*routes);
    std::vector<float> x(k*dim), gains(k*routes), mid(k*routes*dim), part(mid.size()),
                       out(k*dim), ref(k*dim);
    for (int t = 0; t < k; ++t)
        for (int j = 0; j < routes; ++j) ids[t*routes+j] = (j+(t<9?0:t))%n;
    for (auto& v : x) v = (int(rng()%201)-100)*.01f;
    for (auto& v : gains) v = (1+rng()%31)*.01f;
    std::vector<ExpertView> views;
    for (int i = 0; i < n; ++i) {
        auto& w = weights[i];
        views.push_back({w.gu,w.gu_scale,w.down,w.down_scale});
    }
    auto verify = [&](int n0, int n1, Policy mode, const char* label) {
        Schedule a(k,ids.data(),n0,n1,mode);
        std::array<int,experts> slots;
        slots.fill(-1);
        for (auto& job : a.cpu.jobs) slots[job.expert] = job.expert;
        // Real residual scratch is reused, not zeroed. Missing routes must
        // never participate, even when every expert has moved to a GPU.
        for (auto buf : {&mid,&part,&out}) std::fill(buf->begin(),buf->end(),NAN);
        MoE m{nullptr,a.cpu.jobs.data(),x.data(),gains.data(),mid.data(),part.data(),
              out.data(),nullptr,views.data()};
        cpu_grouped(m,a.offsets,a.mask.data(),k);
        for (int t = 0; t < k; ++t) {
            Plan p(1,ids.data()+t*routes,slots.data());
            cpu_moe(p,{weights.get(),p.jobs.data(),x.data()+t*dim,gains.data()+t*routes,
                       mid.data(),part.data(),ref.data()+t*dim});
        }
        double max_abs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double diff = std::abs(double(out[i])-ref[i]);
            if (!(diff<=1e-6)) throw std::runtime_error("AVX2 mismatch");
            max_abs = std::max(max_abs,diff);
        }
        bool zero = std::all_of(out.begin(),out.end(),[](float x){return x==0;});
        if (zero != (a.cpu.hits==0) || (mode==Policy::split && (!a.streamed || !a.cpu.hits)))
            throw std::runtime_error("residual coverage");
        std::cout << "AVX2 " << label << " hits=" << a.cpu.hits
                  << " checked=" << out.size() << " max_abs=" << max_abs << '\n';
    };
    verify(0,0,Policy::cpu,"full");
    verify(3,5,Policy::cpu,"resident");
    verify(3,5,Policy::split,"split");
    verify(3,5,Policy::stream,"empty");

    // One job of each exact multiplicity; ragged ranks, all other routes
    // on a peer. Poison the unused scratch so a padded reduction cannot pass.
    std::array<int,experts> slots;
    slots.fill(-1);
    std::iota(slots.begin(),slots.begin()+max_batch,0);
    for (int t = 0; t < max_batch; ++t)
        for (int j = 0; j < routes; ++j)
            ids[t*routes+(j+3*t)%routes] = j >= t && j < max_batch ? j : n+j;
    Plan plan(max_batch,ids.data(),slots.data());
    std::array<int,max_batch> seen{};
    for (auto& job : plan.jobs) ++seen.at(job.count-1);
    for (int count : seen) if (count != 1) throw std::logic_error("missing panel width");
    for (int t = 0; t < max_batch; ++t) {
        Plan one(1,ids.data()+t*routes,slots.data());
        cpu_moe(one,{weights.get(),one.jobs.data(),x.data()+t*dim,gains.data()+t*routes,
                     mid.data(),part.data(),ref.data()+t*dim});
    }
    auto tier = Schedule::prefix(experts,0);
    std::fill_n(tier.begin(),max_batch,-1);
    Schedule a(max_batch,ids.data(),tier,Policy::cpu);
    for (bool grouped : {false,true}) {
        for (auto buf : {&mid,&part,&out}) std::fill(buf->begin(),buf->end(),NAN);
        MoE m{nullptr,grouped ? a.cpu.jobs.data() : plan.jobs.data(),x.data(),gains.data(),
              mid.data(),part.data(),out.data(),nullptr,views.data()};
        if (grouped) cpu_grouped(m,a.offsets,a.mask.data(),max_batch);
        else cpu_moe(plan,m);
        if (!std::equal(ref.begin(),ref.begin()+max_batch*dim,out.begin()))
            throw std::runtime_error("unpadded panel differs from single-row reference");
    }
    std::cout << "AVX2 m=1..8 decode+grouped exact checked=" << 2*max_batch*dim << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="--trace") {
        replay();
        return 0;
    }
    for (int k : {1,3,7,128,256,511,512,513,1023,1024}) history(k);
    std::cout << "history=10x32768\n";
    int cases = 0;
    for (int k : {1,7,8,9,128,256,511,512,1024}) for (int skew : {0,1,2}) {
        std::vector<int> ids(k*routes);
        std::vector<int> pool(experts);
        std::iota(pool.begin(),pool.end(),0);
        for (int t = 0; t < k; ++t) {
            std::shuffle(pool.begin(),pool.end(),rng);
            for (int r = 0; r < routes; ++r)
                ids[t*routes+r] = !skew ? pool[r] : (skew==1 ? r : experts-1-r);
        }
        auto mixed = Schedule::prefix(13+skew,81+skew);
        std::shuffle(mixed.begin(),mixed.end(),rng);
        for (const auto& tier : {Schedule::prefix(32,96),mixed})
            for (auto mode : {Policy::cpu,Policy::stream,Policy::split}) {
                validate(Schedule(k,ids.data(),tier,mode),ids,k,tier);
                ++cases;
            }
    }
    std::cout << "schedules=" << cases << '\n';
    compare();
}
