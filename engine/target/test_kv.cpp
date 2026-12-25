#include "layout.hpp"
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
            for (int accepted = 0; accepted <= 8; ++accepted) {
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
            expert_room(budget,1,hot,total,0,free1)};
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
                return expert_room(b,d,hot,total,physical ? total-free : 0,physical ? total : free);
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
