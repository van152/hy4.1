#include "../server/limits.hpp"
#include <cstring>
#include <iostream>
#include <numeric>

using namespace hy4;
using Tree = runtime::PrefixTree;
using std::vector;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class F> void rejects(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("missing guard");
}

// Same physical row sizes as Target. One byte pattern per (layer, position,
// token, channel); the first and last byte catch offset and width mistakes.
struct Live {
    Tree::View view;
    KVFormat format;
    vector<int> history;
    vector<std::byte> data[runtime::layers];
    Live(KVFormat f, int n, bool ring = false) : format(f) {
        for (int i = 0; i < runtime::layers; ++i) {
            bool sparse = runtime::dsa(i);
            int cap = !sparse && ring ? 520 : n, recent = ring ? 12 : n;
            size_t kv = cap*kv_stride(layer_format(f,sparse)), groups = (n+3)/4*512;
            data[i].resize(kv+(sparse ? groups+recent*512 : 0));
            auto p = data[i].data();
            view.state[i] = {p,sparse ? p+kv : nullptr,sparse ? p+kv+groups : nullptr,cap,recent};
        }
    }
    void row(int pos, int token, int end, bool write) {
        for (int i = 0; i < runtime::layers; ++i) {
            auto& a = view.state[i];
            auto touch = [&](std::byte* ptr, int slot, size_t bytes, int tag) {
                ptr += slot*bytes;
                int v = 1+(pos*13+token*7+i*11+tag)%251;
                if (write) std::memset(ptr,v,bytes);
                else check(ptr[0] == std::byte(v) && ptr[bytes-1] == std::byte(v),"stale cache row");
            };
            if (write || a.keys || pos >= end-512)
                touch(a.kv,pos%a.capacity,kv_stride(layer_format(format,a.keys != nullptr)),0);
            if (a.keys && (write || pos >= end-end%4)) touch(a.keys,pos%a.recent,512,1);
            if (a.pooled && pos%4 == 3) touch(a.pooled,pos/4,512,2);
        }
    }
    void append(int token) {
        row(int(history.size()),token,0,true);
        history.push_back(token);
        view.high_water = std::max(view.high_water,int(history.size()));
    }
    Tree::Turn lookup(Tree& tree, const std::string& key, const vector<int>& prompt, int expected) {
        history.clear();
        for (auto& x : data) std::fill(x.begin(),x.end(),std::byte{});
        auto tx = tree.restore(key,prompt,view,history);
        int n = tx.hit();
        if (n != expected || int(history.size()) != n)
            throw std::runtime_error("cached_tokens: expected "+std::to_string(expected)+
                                     ", got "+std::to_string(n));
        view.high_water = n;
        runtime::History h;
        for (int i = 0; i < n; ++i) {
            check(history[i] == prompt[i],"wrong restored history");
            row(i,history[i],n,false);
            h.push(history[i]);
        }
        check(h.prev == (n ? prompt[n-1] : runtime::pad) &&
              h.prev2 == (n >= 2 ? prompt[n-2] : runtime::pad),"Engram carry");
        return tx;
    }
    void insert(Tree& t, const std::string& domain, const vector<int>& tokens, int hit) {
        auto tx = lookup(t,domain,tokens,hit);
        for (int i = hit; i < int(tokens.size()); ++i) append(tokens[i]);
        t.stage(tx,view,history);
        t.publish(std::move(tx),history);
    }
};

struct Arena {
    vector<std::byte> a, b;
    bool fail_copy = false;
    Tree tree;
    Arena(Tree::Layout layout, size_t pages)
        : a(pages*layout.page_bytes()[0]), b(pages*layout.page_bytes()[1]),
          tree(layout,pages,{a.data(),b.data()},[&](const vector<Tree::Copy>& ops) {
            for (const auto& op : ops) {
                auto& dev = op.device ? b : a;
                auto contains = [&](const void* ptr) {
                    auto offset = uintptr_t(ptr)-uintptr_t(dev.data());
                    return offset < dev.size() && op.bytes <= dev.size()-offset;
                };
                check(contains(op.dst) != contains(op.src),"out-of-pool copy");
                std::memcpy(op.dst,op.src,op.bytes);
                if (fail_copy) throw std::runtime_error("injected transfer failure");
            }
        }) {}
};

void split(KVFormat f, Topology topo) {
    Arena arena({f,topo},6);
    auto& tree = arena.tree;
    Live cache(f,160);
    vector<int> x(130);
    std::iota(x.begin(),x.end(),5);
    cache.insert(tree,"a",x,0);
    cache.lookup(tree,"a",x,129);
    cache.lookup(tree,"b",x,0);
    cache.lookup(tree,"",x,0);
    auto y = x;
    y[63] = 401;
    y.resize(128);
    cache.insert(tree,"a",y,63);
    check(tree.used_pages() == 5,"split copied a page");
    for (auto path : {x,y}) {
        path.push_back(9);
        cache.lookup(tree,"a",path,int(path.size())-1);
        for (int n : {1,2,3,4,62,63,64,65,66,67,68,126,127}) {
            vector<int> q(path.begin(),path.begin()+n);
            q.push_back(878);
            cache.lookup(tree,"a",q,n);
        }
    }
    // A cancelled private extension cannot become a hit.
    auto z = y;
    z.push_back(555);
    {
        auto tx = cache.lookup(tree,"a",z,128);
        cache.append(555);
        tree.stage(tx,cache.view,cache.history);
        check(tree.used_pages() == 6,"missing provisional charge");
    }
    check(tree.used_pages() == 5,"cancel leaked page");
    {
        auto tx = cache.lookup(tree,"a",z,128);
        cache.append(555);
        tree.stage(tx,cache.view,cache.history);
        cache.history.back() = 999;
        rejects([&] { tree.publish(std::move(tx),cache.history); });
    }
    z.push_back(666);
    cache.lookup(tree,"a",z,128);
}

void rolling() {
    Arena arena({KVFormat::bf16,Topology::A0},12);
    auto& tree = arena.tree;
    Live c(KVFormat::bf16,600,true);
    vector<int> x(536);
    std::iota(x.begin(),x.end(),100);
    auto tx = c.lookup(tree,"x",x,0);
    for (int p = 0; p < 535; ++p) {
        c.append(x[p]);
        if (p%8 == 7) tree.stage(tx,c.view,c.history);
    }
    for (int i = 0; i < 8; ++i) c.append(900+i);
    c.history.resize(535); // reject all guard rows including two group seals
    tree.stage(tx,c.view,c.history);
    tree.publish(std::move(tx),c.history);
    c.lookup(tree,"x",x,535);
    auto y = x;
    // Raw [528,531) was overwritten before the last snapshot: the
    // previous seal is the only valid restart. Raw 532 is still resident.
    y[531] = 77;
    c.lookup(tree,"x",y,528);
    y = x;
    y[533] = 77;
    c.insert(tree,"x",y,533);
    y.push_back(88);
    c.lookup(tree,"x",y,536);
    c.lookup(tree,"x",x,535);

    // A single large bulk tile has only twelve raw keys left. Unavailable
    // carries must be replayed, not charged as hits.
    auto bulk = c.lookup(tree,"bulk",x,0);
    for (int i = 0; i < 64; ++i) c.append(x[i]);
    tree.stage(bulk,c.view,c.history);
    tree.publish(std::move(bulk),c.history);
    c.lookup(tree,"bulk",{x.begin(),x.begin()+32},28);
    c.lookup(tree,"bulk",{x.begin(),x.begin()+64},63);
    auto stale = c.lookup(tree,"stale",x,0);
    c.append(10);
    c.view.high_water += 9;
    rejects([&] { tree.stage(stale,c.view,c.history); });
}

void failures() {
    Live cache(KVFormat::bf16,160);
    vector<int> x(130,71);
    Arena disabled({KVFormat::bf16,Topology::A0},0);
    cache.insert(disabled.tree,"key",x,0);
    cache.lookup(disabled.tree,"key",x,0);
    Arena arena({KVFormat::bf16,Topology::A0},3);
    auto& tree = arena.tree;
    auto tx = cache.lookup(tree,"key",x,0);
    for (int i : x) cache.append(i);
    arena.fail_copy = true;
    rejects([&] { tree.stage(tx,cache.view,cache.history); });
    arena.fail_copy = false;
    // No leaked provisional page or ability to publish a partial copy.
    check(!tree.used_pages(),"incomplete transfer retained pages");
    tree.publish(std::move(tx),cache.history);
    cache.insert(tree,"key",x,0);
    Live smaller(KVFormat::bf16,96);
    rejects([&] { tree.restore("key",x,smaller.view,smaller.history); });
    cache.lookup(tree,"key",x,129);
}

void concurrent() {
    Arena arena({KVFormat::bf16,Topology::A0},4);
    Live a(KVFormat::bf16,16), b(KVFormat::bf16,16);
    auto& tree = arena.tree;
    vector<int> x{1,2,3,4,5,6}, y{1,2,3,7,8};
    auto first = a.lookup(tree,"same",x,0);
    for (int id : x) a.append(id);
    tree.stage(first,a.view,a.history);
    auto other = b.lookup(tree,"same",y,0);
    for (int id : y) b.append(id);
    tree.stage(other,b.view,b.history);
    tree.publish(std::move(other),b.history);
    tree.publish(std::move(first),a.history);
    x.push_back(999);
    y.push_back(999);
    b.lookup(tree,"same",x,6);
    a.lookup(tree,"same",y,5);
    check(tree.used_pages() == 2,"duplicate shared prefix");
}

void eviction() {
    Arena arena({KVFormat::bf16,Topology::A0},2);
    Live c(KVFormat::bf16,16);
    auto& t = arena.tree;
    vector<int> p{1,2,3,4};
    c.insert(t,"a",p,0);
    c.insert(t,"b",p,0);
    // A strict hit still replays the final token. It must not consume
    // another page and evict an unrelated domain just to store it again.
    c.insert(t,"a",p,3);
    check(t.used_pages() == 2 && !t.evictions(),"duplicate evicted another domain");
    auto pin = c.lookup(t,"a",p,3);
    c.insert(t,"c",p,0);
    c.lookup(t,"b",p,0);
    check(t.used_pages() == 2 && t.evictions() == 1,"not LRU");
    auto second = c.lookup(t,"c",p,3);
    c.insert(t,"d",p,0);
    c.lookup(t,"d",p,0);
    check(t.evictions() == 1,"evicted a live page");
    pin = {};
    c.insert(t,"d",p,0);
    c.lookup(t,"a",p,0);
    second = {};
    c.lookup(t,"c",p,3);
    c.insert(t,"e",p,0);
    c.lookup(t,"d",p,0);
    c.lookup(t,"c",p,3);
    check(t.evictions() == 3,"LRU refresh");
}

// L1 physical baseline, Wave 13 A0 text payload, actual 10-reader service.
// A historical fee replay, not an assertion about today's free memory.
void placement() {
    using namespace server;
    target::Layout shape{4096,0,KVFormat::fp32};
    Budget base;
    base.readers = 10;
    auto opt = Settings::parse("2",nullptr,false,256);
    size_t pressure = 0, charge = 0;
    auto fits = [&](const Budget& b) {
        size_t hot = 9848291412ULL+(b.omit_draft ? 0 : 1277709840);
        auto g0 = expert_room(b,0,hot,17095983104ULL,60018688,17035964416ULL-pressure);
        auto g1 = expert_room(b,1,0,17163091968ULL,892379136,16270712832ULL);
        size_t columns = (g0/expert_bytes)/moe_layers+(g1/expert_bytes)/moe_layers;
        size_t bytes = (experts-columns)*moe_layers*expert_bytes+b.readers*reader_scratch;
        charge = bytes+b.host_reserve;
        return ram_fits(b.host_limit,bytes,b.host_reserve);
    };
    auto a = admit(opt,shape,base,fits);
    check(a.batch == 2 && a.pages == 40 && charge == 61199376384ULL,"baseline fees");
    std::cout << "L1 replay: host_charge=" << charge << " cap_slack=" << 57*GiB-charge << '\n';
    // 5027 is a trace comparison budget, not an A0 deployment permission.
    rejects([&] { admit(opt,shape,base,[](const Budget& b) {
        size_t bytes = (moe_layers*experts-5027)*expert_bytes+b.readers*reader_scratch;
        return ram_fits(b.host_limit,bytes,b.host_reserve);
    }); });
    pressure = 128*MiB;
    a = admit(opt,shape,base,fits);
    check(a.batch == 2 && a.pages == 20,"shrink prefix before dropping peer");
    pressure = 512*MiB;
    check(admit(opt,shape,base,fits).batch == 1,"serialize on pressure");
    pressure = 1024*MiB;
    rejects([&] { admit(opt,shape,base,fits); });
    pressure = 0;
    a = admit(Settings::parse(nullptr,nullptr,false,0),shape,base,fits);
    check(a.batch == 1 && a.budget.omit_draft && !a.pages,"unsafe implicit draft");
    rejects([&] { admit(Settings::parse("2","1",false,0),shape,base,fits); });
}

void guards() {
    using namespace server;
    auto opt = Settings::parse("2",nullptr,false,256);
    auto always = [](const Budget&) { return true; };
    target::Layout shape{4096,0,KVFormat::fp32};
    auto a = admit(opt,shape,{},always);
    check(a.batch == 2 && a.budget.omit_draft && a.budget.host_limit == 57*GiB &&
          a.bytes[0] <= opt.prefix_bytes && !a.bytes[1],"A0 charge");
    check(a.budget.gpu_reserve[0] == 448*MiB+2*(shape.cache()+240)+a.bytes[0],"missing KV");
    check(admit(Settings::parse(nullptr,nullptr,false,0),shape,{},always).batch == 1,"default");
    check(admit(Settings::parse("2","1",false,0),shape,{},always).batch == 1,"draft");
    check(admit(Settings::parse("2",nullptr,true,0),shape,{},always).batch == 1,"cascade");
    check(admit(opt,{4097,0,KVFormat::bf16},{},always).batch == 1,"long context");
    check(admit(opt,{512,128,KVFormat::bf16},{},always).batch == 1,"bulk");
    Budget split;
    split.topology = Topology::B25;
    auto s = admit(opt,shape,split,always);
    check(s.batch == 1 && s.bytes[1] && s.bytes[0]+s.bytes[1] <= opt.prefix_bytes,"B25");
    auto small = admit(opt,shape,{},[&](const Budget& b) {
        return b.gpu_reserve[0] < a.budget.gpu_reserve[0]-a.bytes[0];
    });
    check(small.batch == 1,"insufficient G0 must serialize");
    rejects([&] { admit(opt,shape,{},[](const Budget& b) {
        return ram_fits(b.host_limit,57*GiB-b.host_reserve+1,b.host_reserve);
    }); });
    for (int d : {0,1}) {
        rejects([&] { expert_room(a.budget,d,0,16*GiB,0,a.budget.gpu_reserve[d]-1); });
        auto free = std::array<size_t,2>{8*GiB,8*GiB};
        free[d] = 256*MiB-1;
        check(!safe_after_load(Topology::A0,8*GiB,free),"borrowed peer VRAM");
    }
    check(!safe_after_load(Topology::A0,2*GiB-1,{8*GiB,8*GiB}),"low live RAM");
    rejects([] { Settings::parse("3",nullptr,false,32); });
    rejects([] { Settings::parse("2","0",true,32); });
    rejects([] { Settings::parse("2",nullptr,false,-1); });
    std::cout << "4096 fp32: pages=" << a.pages << " pool=" << a.bytes[0]
              << " G0_reserve=" << a.budget.gpu_reserve[0] << " VII_reserve="
              << a.budget.gpu_reserve[1] << " host_reserve=" << a.budget.host_reserve << '\n';
}
}

int main() try {
    for (auto f : {KVFormat::fp32,KVFormat::bf16,KVFormat::q8_0_v1})
        for (auto t : {Topology::A0,Topology::B25}) split(f,t);
    rolling();
    failures();
    concurrent();
    eviction();
    placement();
    guards();
    std::cout << "radix, 6 layouts, ring rollback, LRU pins, guards PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
