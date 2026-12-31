#include "expert_plan.hpp"
#include <cassert>
using namespace hy4;

static void page_policy() {
    Budget b;
    b.expert_profile = "code";
    b.cold_format = ColdFormat::gguf_q;
    assert(!agent_base_pages(b,nullptr));
    b.agent_heat = true;
    assert(agent_base_pages(b,nullptr) && agent_base_pages(b,"0"));
    assert(!agent_base_pages(b,"1"));
    for (const char* bad : {"","00","2","off"}) {
        try { (void)agent_base_pages(b,bad); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    b.expert_profile = "code_zh";
    assert(!agent_base_pages(b,"0"));
    b.expert_profile = "code";
    b.topology = Topology::B25;
    assert(!agent_base_pages(b,"0"));
    b.topology = Topology::A0;
    for (auto format : {ColdFormat::w4,ColdFormat::mixedbit}) {
        b.cold_format = format;
        assert(!agent_base_pages(b,"0"));
    }
}

int main(int argc, char** argv) {
    page_policy();
    assert(argc == 2 || argc == 3);
    Budget b;
    b.profile_file = argv[1];
    b.expert_profile = "code_zh";
    Placement old, now;
    std::array<size_t,moe_layers> w;
    w.fill(expert_bytes);
    for (auto slots : {std::array<size_t,2>{9,23}, {1610,4150}, {1627,5406}}) {
        std::array<size_t,2> room{slots[0]*expert_bytes,slots[1]*expert_bytes};
        plan_profile(old,b,room);
        plan_profile_variable(now,b,room,w);
        assert(now.owner == old.owner);
        assert(now.gpu_slots == old.gpu_slots);
    }
    if (argc == 3) {
        Budget a;
        a.expert_profile = "code";
        a.profile_file = argv[2];
        a.agent_heat = true;
        a.cold_format = ColdFormat::gguf_q;
        plan_profile_variable(now,a,{1162*expert_bytes,5456*expert_bytes},w);
        assert(now.gpu_slots[0] == 1162 && now.gpu_slots[1] == 5456);
        auto ids = profile_order(argv[2],"code",true);
        int key;
        for (int i = 0; i < 6618; ++i) {
            assert(ids >> key);
            assert(now.owner[key/experts][key%experts] != host);
        }
        // Neither the name nor the byte stream can be silently substituted.
        try { profile_order(argv[2],"zh",true); assert(false); }
        catch (const std::invalid_argument&) {}
        try { profile_order(argv[1],"code",true); assert(false); }
        catch (const std::runtime_error&) {}
    }
    // A skewed global order must not substitute colder layers for hot IDs.
    std::ostringstream text;
    for (int i = 0; i < moe_layers*experts; ++i) text << i << " ";
    b.expert_profile.clear();
    b.first_layer = 2; b.end_layer = 4;
    w[1] = 84; w[2] = 110;
    std::istringstream in(text.str());
    plan_hot_variable(in,now,b,{2*84,3*84},w);
    for (int e = 0; e < experts; ++e) {
        assert(now.owner[0][e] == host);
        assert(now.owner[1][e] == (e<2 ? 0 : e<5 ? 1 : host));
        assert(now.owner[2][e] == host);
    }
    b.expert_limit = {1,2};
    std::istringstream limited(text.str());
    plan_hot_variable(limited,now,b,{84+110,2*84+110},w);
    assert(now.gpu_slots[0] == 2 && now.gpu_slots[1] == 3);
    b.expert_rank.clear();
    for (int l = b.first_layer; l < b.end_layer; ++l)
        for (int e = 0; e < experts; ++e) b.expert_rank[l][e] = experts-1-e;
    plan_stripe_variable(now,b,{84+110,2*84+110},w);
    assert(now.owner[1][511] == 0 && now.owner[1][510] == 1);
    assert(now.owner[2][511] == 0 && now.owner[2][510] == 1);
    assert(now.owner[1][0] == host);
    for (auto malformed : {text.str()+"0",std::string("0 0"),std::string("20992")}) {
        std::istringstream bad(malformed);
        try { plan_hot_variable(bad,now,b,{200,300},w); assert(false); }
        catch (const std::invalid_argument&) {}
    }
}
