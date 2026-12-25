// CPU-only: compare the same planner used by Model to profiles.py.
#include "layout.hpp"
#include "../core/expert_morph.hpp"
#include <iostream>
#include <numeric>

namespace {
using namespace hy4;
constexpr int count = moe_layers*experts;
using Slots = std::array<size_t,2>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::logic_error(msg);
}
template<class F> void rejects(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::logic_error("missing rejection");
}

Placement plan(const std::string& path, Topology t, Slots slots, std::string_view name) {
    Budget b;
    b.expert_profile = name;
    b.profile_file = path;
    b.topology = t;
    b.slot_cap = slots;
    Placement p;
    plan_profile(p,b,{16*GiB,16*GiB});
    check(p.gpu_slots == slots,"per-card cap");
    if (t == Topology::B25) check_split(p);
    return p;
}

int owner(const Placement& p, int i) { return p.owner[i/experts][i%experts]; }

void budgets(const std::string& path) {
    Budget b;
    b.profile_file = path;
    b.expert_profile = "code";
    b.slot_cap = {1066,4141};
    b.base_slots = {1066,4141};
    b.kv_credit = 720*MiB;
    Placement p;
    plan_profile(p,b,{1066*expert_bytes-1,16*GiB});
    check(p.gpu_slots == Slots{1065,4141},"one-byte GPU0 shortfall or double credit");
    plan_profile(p,b,{16*GiB,4141*expert_bytes-1});
    check(p.gpu_slots == Slots{1066,4140},"one-byte VII shortfall");
    // With Q8 reinvestment disabled, protect the BF16 room first. A cap
    // below the resulting room must not be reduced by the credit a second time.
    b.reinvest = false;
    auto capped = [&](size_t free) {
        size_t total = free+b.gpu_overhead+b.gpu_reserve[0];
        plan_profile(p,b,{expert_room(b,0,0,total,0,total),16*GiB});
    };
    capped(1066*expert_bytes+b.kv_credit);
    check(p.gpu_slots == b.slot_cap,"discounted an already capped baseline");
    capped(1066*expert_bytes+b.kv_credit-1);
    check(p.gpu_slots == Slots{1065,4141},"spent reserved Q8 bytes");
    b.reinvest = true;
    b.first_layer = 22;
    b.end_layer = 23;
    b.base_slots = {50,160};
    plan_profile(p,b,{16*GiB,16*GiB});
    check(p.gpu_slots == b.base_slots,"slice cap");
    for (int i = 0; i < count; ++i)
        check(owner(p,i) == host || i/experts == 21,"inactive layer");
    b.expert_map = "duplicate";
    rejects([&] { plan_profile(p,b,{16*GiB,16*GiB}); });
    b.expert_map.clear();
    b.expert_order = "duplicate";
    rejects([&] { check_policy(b); });
    b.expert_order.clear();
    b.expert_rank[1] = {};
    rejects([&] { check_policy(b); });
    rejects([] { profile_index("../code"); });
    rejects([&] { profile_order(path+".missing","code"); });
    b = Budget{};
    b.expert_profile = "global";
    b.ring_slots = 2;
    check(loader_workspace(b,b.ring_slots*reader_scratch+page) >= 2*expert_bytes && ram_limit(b) == 57*GiB,"profile scratch");
    b.host_limit = 54*GiB;
    check(ram_limit(b) == 54*GiB,"relaxed host cap");
    b.host_limit = SIZE_MAX;
    b.ring_slots = 8;
    target::Layout{4096,0,KVFormat::fp32}.reserve(b);
    size_t need = (count-5207)*expert_bytes+loader_workspace(b,b.ring_slots*reader_scratch+page);
    check(!ram_fits(ram_limit(b),need,b.host_reserve),"historical slots bypass A0 reserve");
    b.topology = Topology::B25;
    b.ring_slots = 12;
    b.host_reserve = 2*GiB;
    target::Layout{4096,0,KVFormat::bf16}.reserve(b);
    need = (count-2773-2351)*expert_bytes+loader_workspace(b,b.ring_slots*reader_scratch+page);
    check(ram_fits(ram_limit(b),need,b.host_reserve) &&
          !ram_fits(need+b.host_reserve-1,need,b.host_reserve),"B25 guard");
    char bin[] = "target", flag[] = "--profile", code[] = "code", serve[] = "serve";
    char* args[] = {bin,flag,code,serve,nullptr};
    int argc = 4;
    check(target::profile_option(argc,args) == code && argc == 2 && args[1] == serve &&
          !args[2],"--profile");
}

// Real production exchange loop; only the DMA boundary and panel size are
// synthetic. Every part has an independent logical ID and byte pattern.
struct Fixture {
    static constexpr PartBytes sizes{12,4,8,4};
    using Bytes = std::array<std::byte,28>;
    std::vector<Bytes> data{count};
    std::vector<Panel> panels{count};
    std::array<std::byte,56> scratch{};
    static Bytes payload(int i) {
        Bytes b;
        for (size_t j = 0; j < b.size(); ++j)
            b[j] = std::byte(((j%2 ? i : i>>8)+j*37)&255);
        return b;
    }
    Fixture() {
        for (int i = 0; i < count; ++i) {
            data[i] = payload(i);
            size_t offset = 0;
            for (int j = 0; j < 4; ++j) {
                panels[i][j] = data[i].data()+offset;
                offset += sizes[j];
            }
        }
    }

    void run(Placement& live, const Placement& desired, int fail = 0, bool persistent = false) {
        auto old = live;
        auto original = panels;
        auto delta = profile_delta(live,desired);
        int diff = 0, step = 0, binds = 0;
        Slots swapped{};
        std::vector<bool> touched(count);
        for (const auto& x : delta) {
            check(owner(old,x.hot)==x.device && owner(old,x.cold)==host &&
                  !touched[x.hot] && !touched[x.cold],"not a disjoint exchange");
            touched[x.hot] = touched[x.cold] = true;
            ++swapped[x.device];
        }
        for (int i = 0; i < count; ++i) {
            bool change = (owner(old,i)==host) != (owner(desired,i)==host);
            diff += change;
            check(touched[i] == change,"touched a common expert");
        }
        check(diff == int(delta.size())*2,"not minimal");
        auto inject = [&] {
            check(live.profile_epoch == old.profile_epoch &&
                  live.expert_profile == old.expert_profile,"published early");
            ++step;
            if (step == fail || (persistent && step > fail)) throw std::runtime_error("injected");
        };
        auto copy = [&](int d, std::byte* dst, const std::byte* src, size_t n) {
            check(d == 0 || d == 1,"bad device");
            std::memcpy(dst,src,n/2);
            inject(); // partial D2H or partial destructive H2D
            std::memcpy(dst+n/2,src+n/2,n-n/2);
        };
        auto bind = [&] {
            ++binds;
            for (int i = 0; i < count; ++i) {
                auto want = payload(i);
                size_t off = 0;
                for (int j = 0; j < 4; ++j) {
                    check(!std::memcmp(panels[i][j],want.data()+off,sizes[j]),"bad panel bytes");
                    off += sizes[j];
                }
            }
            inject();
        };
        try {
            auto result = exchange_profile(live,panels,sizes,delta,desired.expert_profile,
                                           scratch.data(),scratch.size(),copy,copy,bind);
            check(!fail && binds == 1 && step == 8*int(delta.size())+1 &&
                  live.expert_profile == desired.expert_profile && result.swaps == swapped &&
                  result.epoch == live.profile_epoch && result.epoch == old.profile_epoch+1,
                  "incorrect publication");
        } catch (const ProfileFatal&) {
            if (!persistent) throw;
            return;
        } catch (const std::runtime_error& e) {
            if (persistent || !fail || std::string(e.what()) != "injected") throw;
            check(live.owner == old.owner && live.expert_profile == old.expert_profile &&
                  live.profile_epoch == old.profile_epoch && panels == original &&
                  binds == (fail == int(delta.size())*8+1 ? 2 : 0),"rollback state");
        }
        if (live.topology == Topology::B25) check_split(live);
        for (int i = 0; i < count; ++i) {
            check((owner(live,i)==host) == (owner(fail ? old : desired,i)==host),"wrong residency");
            if (!touched[i]) check(owner(live,i) == owner(old,i) && panels[i] == original[i],
                                    "moved common slot");
            auto want = payload(i);
            check(!std::memcmp(panels[i][0],want.data(),want.size()),"lost source bytes");
        }
    }
};

void replay(const std::string& path, Topology t, Slots slots) {
    std::vector<Placement> maps;
    for (auto name : profile_names) maps.push_back(plan(path,t,slots,name));
    for (const auto& start : maps)
        for (const auto& end : maps) {
            auto live = start;
            Fixture().run(live,end);
        }
    auto live = maps[1];
    auto zh = maps[3];
    auto pairs = profile_delta(live,zh);
    int n = int(pairs.size());
    check(n == (t == Topology::A0 ? 4135 : 4085),"L5 code-zh delta");
    auto gpu0 = std::count_if(pairs.begin(),pairs.end(),[](auto x){return !x.device;});
    std::cout << (t == Topology::A0 ? "A0" : "B25") << " code->zh pairs="
              << gpu0 << "+" << n-gpu0 << " one_way_bytes=" << n*expert_bytes << '\n';
    Fixture machine;
    for (int i : {1,4,5,8,9,13,4*n+5,8*n,8*n+1}) machine.run(live,zh,i);
    machine.run(live,zh);
    machine.run(live,maps[6]);
    machine.run(live,maps[1]);
    machine.run(live,zh,13,true);
    --zh.gpu_slots[0];
    rejects([&]{ profile_delta(live,zh); });
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 6) {
        auto p = plan(argv[1],hy4::target::topology(argv[2]),
                      {std::stoull(argv[3]),std::stoull(argv[4])},argv[5]);
        for (int i = 0; i < count; ++i) std::cout << (owner(p,i)==host ? 2 : owner(p,i));
        std::cout << '\n';
        return 0;
    }
    if (argc != 2) throw std::invalid_argument("test_profiles BANK [A0|B25 N0 N1 PROFILE]");
    budgets(argv[1]);
    replay(argv[1],Topology::A0,{1066,4141});
    replay(argv[1],Topology::B25,{2773,2351});
    std::cout << "98 profile pairs, chain, rollback and fail-stop PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
