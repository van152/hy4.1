#include "layout.hpp"
#include "state.hpp"
#include "image.hpp"
#include "../core/expert_plan.hpp"
#include "../prefill/history.hpp"
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>

using namespace hy4;
using target::Layout;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void accuracy() {
    Q8Block block;
    float edge[32]{};
    check(pack_block(block,edge) && !float(block.d),"zero scale");
    for (int q : block.q) check(q == 0,"zero code");
    edge[0] = 127; edge[1] = .5f; edge[2] = -.5f; edge[3] = -127;
    check(pack_block(block,edge) && float(block.d)==1 && block.q[0]==127 &&
          block.q[1]==1 && block.q[2]==-1 && block.q[3]==-127,"ties away");
    edge[1] = edge[2] = edge[3] = 0;
    edge[0] = 127*0x1p-24f;
    check(pack_block(block,edge) && float(block.d)==0x1p-24f,"FP16 subnormal");
    for (float bad : {INFINITY,NAN,1.e-12f,1.e10f}) {
        edge[0] = bad;
        check(!pack_block(block,edge),"invalid scale accepted");
    }
    check(kv_bf(1.f+0x1p-8f)==0x3f80 && kv_bf(1.f+3*0x1p-8f)==0x3f82,"BF16 RNE");

    constexpr int n = 2048;
    std::mt19937 rng(13);
    std::normal_distribution<float> normal;
    std::vector<Q8Row> rows(n);
    std::vector<uint16_t> ref(n*576);
    KVView q8{rows.data(),KVFormat::q8_0_v1,n}, bf{ref.data(),KVFormat::bf16,n};
    double error = 0, norm = 0, peak = 0, logit = 0;
    float query[576];
    for (auto& x : query) x = normal(rng);
    std::vector<double> logits[2];
    for (int i = 0; i < n; ++i) {
        auto& row = rows[i];
        float src[576], ss = 0;
        for (auto& x : src) x = normal(rng);
        for (int d = 0; d < 512; ++d) ss += src[d]*src[d];
        float inv = 1.f/std::sqrt(ss/512+1.e-5f);
        for (int d = 0; d < 512; ++d) src[d] *= inv;
        for (int d = 0; d < 576; ++d) ref[i*576+d] = kv_bf(src[d]);
        for (int g = 0; g < 16; ++g) {
            auto& b = row.block[g];
            check(pack_block(b,src+32*g),"normal block");
            float maximum = 0;
            for (int j = 0; j < 32; ++j)
                maximum = std::max(maximum,std::abs(bf.load(i,g*32+j)));
            float scale = maximum/127.f;
            check(b.d == _Float16(scale),"wrong scale");
            for (int j = 0; j < 32; ++j)
                check(b.q[j] == std::round(bf.load(i,32*g+j)*(1.f/scale)),"wrong code");
        }
        for (int d = 0; d < 64; ++d) row.rope[d] = kv_bf(src[512+d]);
        double a = 0, b = 0;
        for (int d = 0; d < 576; ++d) {
            double x = bf.load(i,d), y = q8.load(i,d);
            if (d >= 512) check(x == y && row.rope[d-512] == ref[i*576+d],"RoPE bits");
            else {
                error += (x-y)*(x-y);
                norm += x*x;
                peak = std::max(peak,std::abs(x-y));
            }
            a += x*query[d]/16;
            b += y*query[d]/16;
        }
        logit = std::max(logit,std::abs(a-b));
        logits[0].push_back(a);
        logits[1].push_back(b);
    }
    double mix[2][512]{};
    for (int k : {0,1}) {
        double denom = 1; // zero-logit sink
        for (double x : logits[k]) denom += std::exp(x);
        for (int i = 0; i < n; ++i) {
            double weight = std::exp(logits[k][i])/denom;
            for (int d = 0; d < 512; ++d) mix[k][d] += weight*(k?q8:bf).load(i,d);
        }
    }
    double delta = 0, energy = 0;
    for (int j = 0; j < 512; ++j) {
        double x = mix[0][j], y = mix[1][j];
        delta += (x-y)*(x-y);
        energy += x*x;
    }
    auto rel = std::sqrt(error/norm), value = std::sqrt(delta/energy);
    std::cout << "Q8 rows=" << n << " latent_rel=" << rel << " max_abs=" << peak
              << " max_logit_delta=" << logit << " mix_rel=" << value << '\n';
    check(rel < .007 && peak < .025 && logit < .06 && value < .04,"Q8 accuracy");
}

void geometry() {
    Layout short_text{512,0,KVFormat::fp32};
    Budget cli;
    cli.omit_vision = true;
    cli.extra_host_bytes = 192*MiB;
    cli.gpu_overhead = 512*MiB;
    Budget worker = cli;
    short_text.reserve(cli);
    short_text.reserve(worker,true);
    check(cli.host_reserve == 2*GiB && cli.extra_host_bytes == 192*MiB &&
          worker.host_reserve == cli.host_reserve &&
          worker.extra_host_bytes == cli.extra_host_bytes+2*GiB,"text vs HTTP/ViT charge");
    check(cli.gpu_reserve[0] == short_text.cache()+896*MiB &&
          worker.gpu_reserve[0] == short_text.cache()+448*MiB &&
          cli.gpu_reserve[1] == worker.gpu_reserve[1],"A0 runtime workspace");
    // A tighter user cap and a larger host floor must survive text planning.
    cli.host_limit = 56*GiB;
    cli.host_reserve = 3*GiB;
    cli.gpu_reserve[0] = 2*GiB;
    short_text.reserve(cli);
    check(cli.host_limit == 56*GiB && cli.host_reserve == 3*GiB &&
          cli.gpu_reserve[0] == 2*GiB,"weakened caller limit");
    for (int n : {32768,131072}) {
        Layout bf{n,128,KVFormat::bf16}, q8{n,128,KVFormat::q8_0_v1};
        Budget a,b;
        bf.reserve(a);
        q8.reserve(b);
        size_t saved = size_t(n)*12*480;
        check(b.kv_credit == saved && a.gpu_reserve[0]-b.gpu_reserve[0] == saved &&
              a.gpu_reserve[1] == b.gpu_reserve[1] && a.host_reserve == b.host_reserve &&
              b.kv_credit/3649536 == (n == 32768 ? 51 : 206),"KV credit");
        bf.reserve(b);
        check(!b.kv_credit && a.gpu_reserve == b.gpu_reserve,"stale Q8 credit");
        std::cout << "n=" << n << " BF16=" << bf.mla() << " Q8=" << q8.mla()
                  << " saved=" << saved << " slots=" << saved/3649536 << '\n';
    }
    check(layer_format(KVFormat::q8_0_v1,false)==KVFormat::bf16,"SWA quantized");
    // A bare 512-row ring loses the oldest committed keys at prepare time.
    // A full rollback must leave even the oldest one intact for a retry.
    auto survives = [](int cap, int chunk) {
        constexpr int n = 32768;
        std::vector<int> rows(cap,-1);
        for (int pos = 0; pos < n;) {
            int count = std::min(n-pos,chunk ? chunk : 8);
            bool stage = count > 8 && pos+count > cap;
            std::vector<int> tmp(stage ? 512+chunk : 0,-1);
            auto& tile = stage ? tmp : rows;
            int mod = int(tile.size());
            if (stage) {
                int old = std::min(512,pos);
                prefill::copy_ring(pos-old,old,cap,mod,[&](int a,int b,int m) {
                    std::copy_n(rows.begin()+a,m,tmp.begin()+b);
                });
            }
            for (int t = pos; t < pos+count; ++t) tile[t%mod] = t;
            for (int t = pos; t < pos+count; ++t) {
                int first = std::max(0,t+1-512);
                for (int j = first; j <= t; ++j)
                    if (tile[causal_slot(t+1,512,mod,j-first)] != j) return false;
            }
            if (stage) {
                int keep = std::min(cap,count);
                prefill::copy_ring(pos+count-keep,keep,mod,cap,[&](int a,int b,int m) {
                    std::copy_n(tmp.begin()+a,m,rows.begin()+b);
                });
            }
            pos += count;
        }
        for (int i = n; i < n+8; ++i) rows[i%cap] = -2;
        for (int rank = 0; rank < 512; ++rank)
            if (rows[causal_slot(n,512,cap,rank)] != n-512+rank) return false;
        return true;
    };
    check(!survives(512,8),"rollback control failed to expose eviction");
    // Feed the production ring geometry with a bulk prefix, then reject
    // every possible suffix of an 8-row verify at wrap and pool boundaries.
    for (int chunk : {0,9,128,511,1024}) {
        Layout l{131072,chunk,KVFormat::q8_0_v1};
        int cap = l.kv_rows(false);
        check(cap == 520 && survives(cap,chunk),"unsafe prefill/decode ring");
        for (int pos : {0,1,2,3,4,511,512,513,cap-1,cap,2047,2048,2050,32767,131064}) {
            std::vector<int> ring(cap,-1), keys(l.key_rows(),-1);
            for (int i = std::max(0,pos-512); i < pos+8; ++i) {
                ring[i%cap] = i;
                keys[i%l.key_rows()] = i;
            }
            for (int width = 1; width <= 8; ++width) {
                // A seven-query screen dirties the speculative tail. Exact
                // verification overwrites only its own (possibly shorter)
                // prefix. Neither proxy nor rejected rows can leak on reuse.
                for (int i = pos; i < pos+7; ++i)
                    ring[i%cap] = keys[i%l.key_rows()] = -2;
                for (int i = pos; i < pos+width; ++i)
                    ring[i%cap] = keys[i%l.key_rows()] = i;
                for (int accepted = 0; accepted <= width; ++accepted) {
                    int end = pos+accepted, first = std::max(0,end-512);
                    for (int i = first; i < end; ++i)
                        check(ring[causal_slot(end,512,cap,i-first)] == i,"evicted live row");
                    check(causal_slot(end,512,cap,end-first) == -1,"unmasked future");
                    prefill::Groups g(end,8);
                    for (int j = 4*g.first; j < end; ++j)
                        check(keys[j%l.key_rows()] == j,"lost unsealed group");
                }
            }
        }
    }
}

void split(const char* path) {
    using namespace target;
    constexpr auto B = Topology::B25;
    check(topology(nullptr)==Topology::A0 && topology("B25")==B && topology("A0")==Topology::A0 &&
          !cascade(nullptr) && !cascade("0") && cascade("1"),"runtime defaults");
    int dsa[2]{}, moe[2]{}, a0 = 0, b25 = 2*bridge_legs;
    for (int l = 0; l < runtime::layers; ++l) {
        int owner = layer_device(B,l);
        check(hot_device(B,"model.layers."+std::to_string(l)+".self_attn.q_a_proj.weight")==owner,
              "misplaced layer");
        dsa[owner] += runtime::dsa(l);
        if (!l) continue;
        ++moe[owner];
        a0 += moe_legs(true);
        b25 += moe_legs(false);
    }
    check(a0==164 && b25==86 && moe[0]==24 && moe[1]==17 && dsa[0]==7 && dsa[1]==5,
          "wrong cut or transfer budget");
    for (int l : runtime::shared_layers)
        check(runtime::dsa(l) && layer_device(B,l)==1,"nonlocal tap");
    for (auto name : {"model.embed_tokens.weight","model.dfly_layers.lm_head.weight",
                      "model.hc_head.hc_head_fn","model.norm.weight","lm_head.weight"})
        check(hot_device(B,name)==1 && hot_device(Topology::A0,name)==0,"tail placement");
    struct Case { int n; KVFormat kv; size_t a,b; };
    for (auto t : {Case{4096,KVFormat::bf16,2773,2351}, Case{4096,KVFormat::q8_0_v1,2777,2354},
                   Case{32768,KVFormat::bf16,2706,2304}, Case{32768,KVFormat::q8_0_v1,2736,2325},
                   Case{131072,KVFormat::bf16,2477,2140}, Case{131072,KVFormat::q8_0_v1,2597,2226}}) {
        Budget b;
        b.topology = B;
        b.ring_slots = 8;
        Layout layout{t.n,t.n>4096?128:0,t.kv};
        layout.reserve(b);
        check(b.slot_cap==std::array<size_t,2>{t.a,t.b},"S+ physical caps");
        // Necessary only: tier_loader.test.cc also charges page tables,
        // runtime, workers, metadata and the actual padded arena.
        auto need = (moe_layers*experts-t.a-t.b)*expert_bytes+b.ring_slots*reader_scratch+page;
        check(ram_fits(b.host_limit,need,b.host_reserve)==(t.n!=131072),"RAM pass/fail");
        std::array<size_t,2> room{};
        for (int d : {0,1}) {
            size_t fixed = d ? 6001994940 : 5124006312;
            size_t total = d ? 17163091968 : 17095983104;
            size_t used = d ? 892379136 : 60018688;
            room[d] = expert_room(b,d,fixed,total,used,total);
            check(room[d]/expert_bytes==b.slot_cap[d],"live room differs from planning snapshot");
            auto fit = fixed+b.gpu_reserve[d]+b.gpu_overhead+b.slot_cap[d]*expert_bytes;
            for (bool hip : {false,true}) {
                auto room_at = [&](size_t free) {
                    return expert_room(b,d,fixed,total,hip ? 0 : total-free,hip ? free : total);
                };
                check(room_at(fit-1)/expert_bytes==b.slot_cap[d]-1 &&
                      room_at(fit)/expert_bytes==b.slot_cap[d] &&
                      room_at(total)/expert_bytes==b.slot_cap[d],"B25 pressure or cap");
            }
        }
        Placement p;
        plan_split(nullptr,p,b,room);
        check_split(p);
        check(p.gpu_slots==b.slot_cap,"partial stripe dropped");
        check_slots(p,room,moe_layers*experts);
        if (!path) std::cout << "B25 " << t.n << ' ' << name(t.kv) << " slots=" << t.a << '/'
                             << t.b << " RAM_lower_bound_fit=" << (t.n!=131072) << '\n';
    }
    Budget b;
    b.topology = B;
    Layout{4096,0,KVFormat::bf16}.reserve(b);
    std::stringstream order;
    if (path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open order");
        order << file.rdbuf();
    } else {
        // Exhaust the VII quota before the first GPU0 ID.
        for (int i = moe_layers*experts; i-- > 0;) order << i << ' ';
    }
    Placement p;
    plan_split(&order,p,b,{2773*expert_bytes,2351*expert_bytes});
    check_split(p);
    check(p.gpu_slots==b.slot_cap,"owner filter failed to fill both cards");
    if (path) {
        for (auto& row : p.owner) {
            for (int id : row) std::cout << (id==host ? 2 : id);
            std::cout << '\n';
        }
    } else {
        for (int l = 0; l < moe_layers; ++l)
            for (int id = 0; id < experts; ++id) {
                int rank = (l < 24 ? 24 : 41)*experts-1-(l*experts+id);
                int owner = l<24 ? 0 : 1;
                check(p.owner[l][id]==(size_t(rank)<b.slot_cap[owner] ? owner : host),"wrong hot ID");
            }
        std::cout << "full-touch legs A0=" << a0 << " B25=" << b25 << " PASS\n";
    }
    // Quotas must still bind if the caller supplies too much room.
    for (int l = 1; l <= moe_layers; ++l)
        for (int e = 0; e < experts; ++e) b.expert_rank[l][e] = experts-1-e;
    plan_split(nullptr,p,b,{16*GiB,16*GiB});
    check_split(p);
    check(p.gpu_slots==b.slot_cap,"unbounded hot rank");
    for (const auto& row : p.owner)
        check(row.front()==host && row.back()!=host,"rank inversion");
    p.owner[0][0] = 1;
    try { check_split(p); throw std::runtime_error("accepted remote B25 map"); }
    catch (const std::invalid_argument&) {}
    b.expert_rank.clear();
    std::istringstream duplicate("1 1");
    try { plan_split(&duplicate,p,b,{0,0}); throw std::runtime_error("duplicate B25 order"); }
    catch (const std::invalid_argument&) {}
    if (!path) {
        b.reinvest = false;
        Layout{4096,0,KVFormat::q8_0_v1}.reserve(b);
        check(b.slot_cap==std::array<size_t,2>{2773,2351},"B25 frozen Q8 baseline");
        try { topology("B26"); throw std::runtime_error("unknown topology"); }
        catch (const std::invalid_argument&) {}
        try { cascade("true"); throw std::runtime_error("unknown cascade"); }
        catch (const std::invalid_argument&) {}
    }
}

void reseal() {
    // Give rejected rows different values from their replacements. Rebuild
    // exactly the keys the production Groups geometry exposes to IndexPool.
    for (int pos : {0,1,2,3,511,512,513,519,520,2047,2048,2050}) {
        for (int accepted = 0; accepted <= 8; ++accepted) {
            std::vector<int> keys(12,-1), ids(pos+16), pool((pos+16)/4,-1);
            auto append = [&](int start,int n,int value) {
                prefill::Groups g(start,n);
                std::vector<int> in(g.carry+n);
                for (int i = 0; i < g.carry; ++i) in[i] = keys[(4*g.first+i)%12];
                for (int i = 0; i < n; ++i)
                    in[g.carry+i] = ids[start+i] = start+i+value;
                for (int i = 0; i < g.completed; ++i)
                    pool[g.first+i] = std::accumulate(in.begin()+4*i,in.begin()+4*i+4,0);
                for (int i = std::max(0,n-12); i < n; ++i)
                    keys[(start+i)%12] = ids[start+i];
            };
            append(0,pos,1);
            append(pos,8,10000);
            int tip = pos+accepted;
            auto h = runtime::before(ids.data(),tip);
            check(h.prev == (tip ? ids[tip-1] : runtime::pad) &&
                  h.prev2 == (tip > 1 ? ids[tip-2] : runtime::pad),"stale Engram history");
            append(tip,8,20000);
            for (int i = 0; i < (tip+8)/4; ++i)
                check(pool[i] == std::accumulate(ids.begin()+i*4,ids.begin()+i*4+4,0),
                      "rejected key survived group re-seal");
        }
    }
}

void vision() {
    target::Image image;
    image.start = 2;
    image.height = 2;
    image.width = 4;
    std::vector<int> ids{5,120118,120120,120120,120120,120120,120120,120120,120120,120120,120119};
    std::vector<float> data(8*runtime::width,.25f);
    auto read = [&] {
        std::istringstream stream(std::string(reinterpret_cast<char*>(data.data()),data.size()*4));
        image.read(stream,ids);
    };
    read();
    check(image.features == data && image.delta() == -4,"image feature framing");
    for (int j = 0; j < 32; ++j) {
        int offset = j >= 30 || !(j%3) ? 0 : j%3 == 1 ? 1 : 3;
        check(image.position(1,j) == 1 && image.position(9,j) == 2+offset &&
              image.position(10,j) == 6 && image.position(11,j) == 7,"M-RoPE");
    }
    auto reject = [&] {
        try { read(); throw std::runtime_error("bad image accepted"); }
        catch (const std::invalid_argument&) {}
    };
    ids[2] = 0;
    reject();
    ids[2] = target::Image::pad;
    data.back() = NAN;
    reject();
    data.pop_back();
    reject();
}

void allocation(const char* path) {
    // Without a trace use an interleaved whole-model permutation.
    std::ostringstream synthetic;
    if (path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open order");
        synthetic << file.rdbuf();
    } else {
        for (int e = 0; e < experts; ++e)
            for (int l = 0; l < moe_layers; ++l) synthetic << l*experts+e << ' ';
    }
    constexpr size_t total = 16*GiB, hot = 10*GiB;
    auto plan = [&](KVFormat f, bool spend, size_t gpu0, size_t vii) {
        Budget budget;
        budget.base_slots = {533,4223};
        budget.reinvest = spend;
        budget.gpu_overhead = 512*MiB;
        Layout{131072,128,KVFormat::bf16}.reserve(budget);
        // Keep physical free bytes constant when changing the cache format.
        size_t free0 = budget.gpu_reserve[0]+budget.gpu_overhead+hot+gpu0*expert_bytes;
        size_t free1 = budget.gpu_reserve[1]+budget.gpu_overhead+vii*expert_bytes;
        check(free0 <= total && free1 <= total,"invalid test budget");
        Layout{131072,128,f}.reserve(budget);
        std::array<size_t,2> room{
            expert_room(budget,0,hot,total,total-free0,total),
            expert_room(budget,1,0,total,0,free1)};
        std::istringstream in(synthetic.str());
        Placement p;
        plan_hot(in,p,budget,room);
        check_slots(p,room,moe_layers*experts);
        return p;
    };
    auto base = plan(KVFormat::bf16,true,600,4300);
    auto fixed = plan(KVFormat::q8_0_v1,false,600,4300);
    auto expanded = plan(KVFormat::q8_0_v1,true,600,4300);
    auto clipped = plan(KVFormat::q8_0_v1,true,531,4219);
    check(base.owner == fixed.owner && base.gpu_slots == std::array<size_t,2>{533,4223},
          "BF16 baseline changed");
    check(clipped.gpu_slots == std::array<size_t,2>{737,4219},"ignored physical headroom");
    size_t counts[3]{};
    for (int l = 0; l < moe_layers; ++l) {
        auto& row = expanded.owner[l];
        for (int e = 0; e < experts; ++e) {
            int id = row[e], old = base.owner[l][e];
            check((id==1)==(old==1) && (old!=0 || id==0),"migrated hot ID");
            ++counts[id+1];
            if (path) std::cout << (id == host ? 2 : id);
        }
        if (path) std::cout << '\n';
    }
    check(counts[1]==739 && counts[2]==4223 && counts[0]==16030,"wrong occupancy");
    Budget b;
    Layout{131072,128,KVFormat::q8_0_v1}.reserve(b);
    b.gpu_overhead = 512*MiB;
    auto rejected = [](auto run) {
        try { run(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (int d : {0,1}) {
        size_t fixed = b.gpu_reserve[d]+b.gpu_overhead+(d ? 0 : hot);
        size_t fit = fixed+expanded.gpu_slots[d]*expert_bytes;
        check(fit <= total,"test device too small");
        for (bool physical : {false,true}) {
            auto available = [&](size_t free) {
                return expert_room(b,d,d ? 0 : hot,total,physical ? total-free : 0,physical ? total : free);
            };
            std::array<size_t,2> room{total,total};
            room[d] = available(fit);
            check_slots(expanded,room,moe_layers*experts);
            room[d] = available(fit-1);
            check(rejected([&] { check_slots(expanded,room,moe_layers*experts); }),
                  "one-byte VRAM overrun");
            check(rejected([&] { available(fixed-1); }),"VRAM reserve underflow");
        }
        check(rejected([&] { expert_room(b,d,hot,total,total+1,total); }),"used > physical");
    }
    // A lower bound only: the full planner also charges page tables, stacks,
    // metadata and padding. The pinned pool scales with slots, not readers.
    size_t need = counts[0]*expert_bytes+b.ring_slots*reader_scratch+page;
    size_t required = need+b.host_reserve;
    check(!ram_fits(57*GiB,need,b.host_reserve) && !ram_fits(required-1,need,b.host_reserve)
          && ram_fits(required,need,b.host_reserve) && !ram_fits(1,need,SIZE_MAX),"RAM guard");
    if (!path) std::cout << "GPU0=533->739 VII=4223 host_lower_bound=" << required << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2) { allocation(argv[1]); return 0; }
    if (argc == 3 && std::string(argv[1])=="b25") { split(argv[2]); return 0; }
    split(nullptr);
    reseal();
    vision();
    geometry();
    allocation(nullptr);
    accuracy();
    std::istringstream bad("0 0");
    Placement p;
    try {
        allocate_hot(bad,p,1,42,1,1,0);
        throw std::runtime_error("duplicate marginal accepted");
    } catch (const std::invalid_argument&) {}
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
