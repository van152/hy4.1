// CPU-only: c++ -std=c++17 -O2 -pthread tier_loader.test.cc -o build/test-loader
// The real planner, Model, arena, ring and owner code run unchanged. Fake HIP
// deliberately DOES NOT copy on enqueue, so early slot reuse corrupts results.
#define HY4_LOADER_TEST
#include "tier_loader.hpp"
#include "cpu_affinity.hpp"
#include "../target/layout.hpp"
#include "mixedbit_cache.hpp"
#ifdef HY4_TEST_MIXEDBIT
#include "../target/cold.hpp"
#include "../prefill/plan.hpp"
#endif
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>

namespace hy4 {
namespace mock {
using namespace std::chrono_literals;
constexpr size_t layers = 4, stride = 9001, scales = 73, hot = 8193;
constexpr size_t column = layers*(stride+scales);
std::array<size_t,2> capacity{hot+100*column,128*column};
enum Fault { ok, short_read, enqueue, record, event, pressure, pin, vram };
Fault fault;
thread_local int device = 0;
std::atomic<int> live{}, allocated{}, dma{}, drained{}, issued{}, streams{}, reads{}, checks{};
std::atomic<size_t> ram{64*GiB};
#ifdef HY4_TEST_MIXEDBIT
std::map<size_t,std::unique_ptr<mixedbit::Buffer>> records;
std::map<size_t,std::vector<std::byte>> teacher;
std::atomic<size_t> raw_bytes{}, panel_reads{};
bool encoding = false;
#endif
std::mutex mutex;
std::set<size_t> seen;
std::set<std::thread::id> readers, owners;
std::byte pattern(size_t offset) { return std::byte((offset*97 ^ (offset>>7) ^ (offset>>16)) & 255); }
void check(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}
void clean() {
    check(!dma && !live && !streams,"leaked DMA or allocation");
    seen.clear();
    readers.clear();
    owners.clear();
    fault = ok;
    reads = checks = issued = drained = allocated = 0;
    ram = 64*GiB;
}
void* allocate(size_t n) {
    ++live;
    ++allocated;
    return new std::byte[n];
}
int release(void* p) {
    if (dma) std::abort();
    --live;
    delete[] static_cast<std::byte*>(p);
    return 0;
}
void copy(void* dst, const void* src, size_t n) {
#ifdef HY4_TEST_MIXEDBIT
    // Avoid committing the 1.87 GB fixture's mock GPU interiors. The
    // isolated hot endpoint experts each fit in one smaller job per tensor.
    if (!records.empty() && n==4*MiB) return;
#endif
    std::memcpy(dst,src,n);
}
struct Copy { void* dst; const void* src; size_t n; };
struct Stream {
    int device;
    std::deque<Copy> copies;
    size_t done = 0;
    void flush(size_t end) {
        while (done < end) {
            auto c = copies.front();
            copies.pop_front();
            copy(c.dst,c.src,c.n);
            --dma;
            ++done;
        }
    }
};
struct Event { Stream* stream = nullptr; size_t end = 0; };
} // namespace mock

// Minimal stand-ins for the Linux+HIP boundary.
constexpr int PROT_READ=0, PROT_WRITE=0, MAP_PRIVATE=0, MAP_ANONYMOUS=0, MADV_HUGEPAGE=0;
constexpr void* MAP_FAILED = nullptr;
void* mmap(void*,size_t n,int,int,int,int) { return mock::allocate(n); }
int madvise(void*,size_t,int) { return 0; }
int munmap(void* p,size_t) { return mock::release(p); }
constexpr int hipSuccess=0, hipHostMallocPortable=1, hipMemcpyHostToDevice=2,
              hipStreamNonBlocking=4, hipEventDisableTiming=8, hipEventBlockingSync=16;
using hipStream_t = mock::Stream*;
using hipEvent_t = mock::Event*;
#define HY4_HIP(expr) ::hy4::mock::check((expr)==hipSuccess,#expr)
int hipGetDevice(int* d) { *d = mock::device; return 0; }
int hipSetDevice(int d) { mock::device = d; return 0; }
struct DeviceGuard {
    int saved = mock::device;
    ~DeviceGuard() { mock::device = saved; }
};
int hipMalloc(void** p,size_t n) { *p = mock::allocate(n); return 0; }
int hipFree(void* p) { return mock::release(p); }
int hipHostMalloc(void** p,size_t n,int) {
    if (mock::fault==mock::pin) return 1;
    return hipMalloc(p,n);
}
int hipHostFree(void* p) { return hipFree(p); }
int hipMemcpy(void* dst,const void* src,size_t n,int) { mock::copy(dst,src,n); return 0; }
int hipStreamCreateWithFlags(hipStream_t* s,int) {
    *s = new mock::Stream{mock::device,{}};
    ++mock::streams;
    return 0;
}
int hipMemcpyAsync(void* dst,const void* src,size_t n,int,hipStream_t stream) {
    using namespace mock;
    std::lock_guard<std::mutex> lock(mutex);
    owners.insert(std::this_thread::get_id());
    check(stream->device==device,"wrong GPU owner");
    if (fault==enqueue && device==1 && !stream->copies.empty()) return 1;
    stream->copies.push_back({dst,src,n});
    ++issued;
    ++dma;
    return 0;
}
int hipEventCreateWithFlags(hipEvent_t* e,int) { *e = new mock::Event; return 0; }
int hipEventRecord(hipEvent_t e,hipStream_t s) {
    if (mock::fault==mock::record && mock::device==1) return 1;
    *e = {s,s->done+s->copies.size()};
    return 0;
}
int hipEventSynchronize(hipEvent_t e) {
    using namespace mock;
    if (fault==event && device==0) return 1;
    if (device==1) std::this_thread::sleep_for(1ms);
    e->stream->flush(e->end);
    return 0;
}
int hipStreamSynchronize(hipStream_t s) {
    mock::drained += int(s->copies.size());
    s->flush(s->done+s->copies.size());
    return 0;
}
int hipEventDestroy(hipEvent_t e) { delete e; return 0; }
int hipStreamDestroy(hipStream_t s) { delete s; --mock::streams; return 0; }

struct GpuInfo { std::string name; size_t total, used, hip_free; };
GpuInfo gpu_info(int d) {
    size_t n = mock::fault==mock::vram ? 0 : mock::capacity[d];
    return {"mock",n,0,n};
}
size_t available_ram() {
    if (++mock::checks >= 4 && mock::fault==mock::pressure) return 0;
    return mock::ram;
}

Shard::Shard(std::string p) : path(std::move(p)), fd_(-1),
    size_(path=="cache" ? mixedbit::file_bytes : 128*GiB) {}
Shard::~Shard() = default;
std::array<uint64_t,4> Shard::identity() const { return {1,2,size_,3}; }
const std::byte* Shard::read(size_t off,size_t n,void* buf,size_t cap) const {
    using namespace mock;
    {
        std::lock_guard<std::mutex> lock(mutex);
        check(seen.insert(off).second,"duplicate read");
        readers.insert(std::this_thread::get_id());
    }
    check(!(affinity::effective() & ~affinity::healthy),"unsafe reader");
    check(uintptr_t(buf)%page==0 && n+off%page<=cap && n<=4*MiB,"DIO range");
    if (++reads==3 && fault==short_read) throw std::runtime_error("short read");
    auto p = static_cast<std::byte*>(buf)+off%page;
#ifdef HY4_TEST_MIXEDBIT
    if (path=="cache") {
        check(n==mixedbit::stride && off%n==0,"cache DIO");
        ++panel_reads;
        std::memcpy(p,records.at(off/n)->data,n);
        return p;
    }
    if (path=="raw") {
        raw_bytes += n;
        if (n==4*MiB) return p; // see mock::copy
        if (encoding && !teacher.empty()) {
            const auto& source = teacher.at(off);
            check(n==source.size(),"teacher span");
            std::memcpy(p,source.data(),n);
            return p;
        }
        if (encoding && (n==sizeof(Expert::gu_scale) || n==sizeof(Expert::down_scale))) {
            for (size_t i = 0; i < n; i += 2) {
                p[i] = std::byte{0};
                p[i+1] = std::byte{0x3c};
            }
            return p;
        }
    }
#endif
    for (size_t i = 0; i < n; ++i) p[i] = pattern(off+i);
    return p;
}

Catalog::Catalog(const std::string& path) {
    auto f = std::make_shared<Shard>(path);
    size_t off = 109;
    auto add = [&](std::string name, size_t n, Kind kind, std::string scale = "") {
        tensors_.emplace(name,Tensor{f,off,n,DType::I32,{},kind,
                         scale.empty() ? Encoding::plain : Encoding::int4_group128,scale,
                         kind==Kind::expert ? std::stoi(name.substr(13)) : 0});
        off += n;
    };
    if (path=="raw") {
        std::string base = "model.layers.4.mlp.experts.";
        add(base+"gate_up_proj_packed",experts*sizeof(Expert::gu),Kind::expert,base+"gate_up_proj_scale");
        add(base+"gate_up_proj_scale",experts*sizeof(Expert::gu_scale),Kind::expert);
        add(base+"down_proj_packed",experts*sizeof(Expert::down),Kind::expert,base+"down_proj_scale");
        add(base+"down_proj_scale",experts*sizeof(Expert::down_scale),Kind::expert);
        return;
    }
    if (path=="audited") {
        // Optional L0 manifest export: name, absolute offset, tensor bytes.
        // Planning never reads payloads; shards need not be resident.
        std::ifstream in(std::getenv("HY4_TEST_TENSORS"));
        std::string name;
        size_t n;
        while (in >> name >> off >> n) {
            auto kind = name.find(".mlp.experts.") != std::string::npos ? Kind::expert :
                        name.find(".multi_head_embedding.embedding.weight") != std::string::npos ?
                        Kind::engram : Kind::hot;
            add(name,n,kind);
        }
        mock::check(in.eof() && tensors_.size()==2213,"incomplete tensor manifest");
        return;
    }
    if (path=="L3" || path=="serve" || path=="geometry") {
        if (path=="L3" || path=="serve") {
            // L1 resident count/hot bytes; synthetic hot tensor boundaries.
            const size_t vit = path=="serve" ? 933258720 : 0; // L11 CPU tower
            const size_t hot_bytes = 12059259972-vit, nhot = 2209-41*4-(vit ? 441 : 0);
            if (vit) add("vit.example",vit,Kind::hot);
            // Keep the service snapshot's real B25 fixed-byte split. Only
            // the number and boundaries of tensors per stage are synthetic.
            auto stage = [&](int layer, size_t total, size_t n) {
                for (size_t i = 0; i < n; ++i)
                    add("model.layers."+std::to_string(layer)+".hot."+std::to_string(i),
                        total/n+(i<total%n),Kind::hot);
            };
            if (vit) {
                stage(0,5124006312,nhot/2);
                stage(25,hot_bytes-5124006312,nhot-nhot/2);
            } else stage(0,hot_bytes,nhot);
        } else {
            add("hot",mock::hot,Kind::hot);
            for (int i = 0; i < 42; ++i)
                add("model.layers."+std::to_string(i)+".hot",100+i,Kind::hot);
            add("model.layers.2.table",GiB,Kind::engram);
            add("model.layers.12.table",2*GiB,Kind::engram);
        }
        for (int i = 1; i <= 41; ++i) {
            for (size_t n : {3072*768,3072*24,1536*768,1536*24})
                add("model.layers."+std::to_string(i)+"."+std::to_string(n),n*experts,Kind::expert);
        }
        return;
    }
    if (path=="huge") {
        for (unsigned i = 1; i <= mock::layers; ++i)
            add("model.layers."+std::to_string(i)+".packed",58*GiB/mock::layers,Kind::expert);
        return;
    }
    add("hot",mock::hot,Kind::hot);
    add("vit.x",22*MiB,Kind::hot);
    add("model.dfly_layers.x",20*MiB,Kind::hot);
    add("table",1*GiB,Kind::engram);
    for (unsigned i = 1; i <= mock::layers; ++i) {
        auto key = "model.layers."+std::to_string(i)+".";
        add(key+"packed",experts*mock::stride,Kind::expert,key+"scale");
        add(key+"scale",experts*mock::scales,Kind::expert);
    }
}
} // namespace hy4

#include "tier_loader.cpp"

namespace {
using namespace hy4;
using mock::check;
template<class F> void rejects(F f, const std::string& msg) {
    try { f(); }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(msg)==std::string::npos) throw;
        return;
    }
    throw std::runtime_error("missing rejection: "+msg);
}

Budget setup() {
    Budget b;
    b.async_load = true;
    b.readers = 4;
    b.end_layer = mock::layers+1;
    b.ring_slots = 3;
    b.gpu_reserve = {};
    b.gpu_overhead = 0;
    b.omit_vision = b.omit_draft = true;
    for (unsigned i = 1; i <= mock::layers; ++i)
        for (int e = 0; e < experts; ++e)
            b.expert_rank[i][e] = (e*153+i*7)%experts;
    return b;
}

void budgets(const Catalog& cat) {
    Budget b = setup();
    check(b.host_limit==57*GiB && b.host_reserve==2*GiB,"cap default");
    auto reject = b;
    reject.host_reserve = SIZE_MAX;
    try {
        Model impossible(cat,reject);
        throw std::logic_error("impossible reserve accepted");
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).rfind("RAM budget",0) != 0) throw;
    }
    auto p = plan_placement(cat,b);
    check(p.host_bytes==284*mock::column && p.host_arena>p.host_bytes &&
          p.host_arena%page==0 && p.staging==3*(4*MiB+page)+page,"padded budget");
    check(p.host_charge>p.host_arena+p.staging+b.host_reserve,"metadata");
    b.host_limit = p.host_charge;
    plan_placement(cat,b);
    --b.host_limit;
    rejects([&]{ Model m(cat,b); },"RAM cap");
    check(!mock::allocated && !mock::reads,"cap checked too late");
    b.host_limit = SIZE_MAX;
    rejects([&]{ plan_placement(Catalog("huge"),b); },"RAM cap");
    b.extra_host_bytes = 57*GiB-p.host_charge;
    check(plan_placement(cat,b).host_charge==57*GiB,"inclusive cap");
    ++b.extra_host_bytes;
    rejects([&]{ plan_placement(cat,b); },"RAM cap");
    b.extra_host_bytes = SIZE_MAX;
    rejects([&]{ plan_placement(cat,b); },"byte sum");
    b = setup();
    mock::ram = p.host_charge-1;
    rejects([&]{ plan_placement(cat,b); },"RAM budget");
    mock::clean();
    b.ring_slots = 1;
    rejects([&]{ plan_placement(cat,b); },"concurrency");
    b = setup();
    b.expert_rank[1][1] = b.expert_rank[1][0];
    rejects([&]{ Model m(cat,b); },"expert order");
    b = setup();
    b.gpu_reserve[0] = SIZE_MAX;
    rejects([&]{ plan_placement(cat,b); },"insufficient VRAM");
    auto saved = mock::capacity;
    mock::capacity = {12059259972+13ull*41*3649536,103ull*41*3649536};
    Budget long_context;
    long_context.host_reserve = 1536*MiB;
    long_context.gpu_overhead = 0;
    long_context.gpu_reserve = {};
    auto dry = plan_placement(Catalog("L3"),long_context);
    check(dry.host_bytes==59253866496 && dry.host_charge<=57*GiB && !mock::allocated,
          "L3 dry run");
    std::cout << "L3 dry charge=" << dry.host_charge << " slack=" << 57*GiB-dry.host_charge << '\n';
    // Optimistic, empty 16 GiB cards. Double-counting CPU ViT on top of
    // the entire runtime allowance would prevent even this short session.
    mock::capacity = {16*GiB,16*GiB};
    Catalog service("serve");
    Budget worker;
    worker.omit_vision = true;
    worker.readers = 10;
    worker.gpu_overhead = 512*MiB;
    target::Layout layout{4096,0,KVFormat::fp32};
    layout.reserve(worker);
    worker.extra_host_bytes = 2*GiB;
    rejects([&]{ plan_placement(service,worker); },"RAM cap");
    worker.extra_host_bytes = 0;
    layout.reserve(worker,true);
    auto server = plan_placement(service,worker);
    check(worker.extra_host_bytes==2*GiB && worker.host_reserve==2*GiB &&
          server.host_charge<=host_ceiling && !mock::allocated,"server dry run");
    std::cout << "server dry charge=" << server.host_charge << " slack="
              << host_ceiling-server.host_charge << '\n';
    // Production runtime and the HTTP pipe must both fit, not just weights.
    worker.extra_host_bytes += 192*MiB;
    worker.ring_slots = 8;
    auto production = plan_placement(service,worker);
    check(production.host_charge<=host_ceiling,"runtime staging");
    std::cout << "A0 server 4096 fp32 dry charge=" << production.host_charge
              << " slack=" << host_ceiling-production.host_charge << '\n';
    mock::capacity = {16*GiB,15*GiB};
    rejects([&]{ plan_placement(service,worker); },"RAM cap");
    mock::capacity = {16*GiB,16*GiB};
    for (int n : {512,4096,32768,131072}) {
        for (auto format : {KVFormat::fp32,KVFormat::bf16,KVFormat::q8_0_v1}) {
            if ((n==512) != (format==KVFormat::fp32)) continue;
            Budget split;
            split.topology = Topology::B25;
            split.omit_vision = true;
            split.extra_host_bytes = 192*MiB;
            split.readers = 9;
            split.ring_slots = 8;
            target::Layout{n,n==512 ? 3 : n>4096 ? 128 : 0,format}.reserve(split);
            if (n > 4096) {
                rejects([&]{ plan_placement(service,split); },"RAM cap");
                continue;
            }
            auto p = plan_placement(service,split);
            check_split(p);
            check(p.gpu_bytes[0]==5124006312+p.gpu_slots[0]*expert_bytes &&
                  p.gpu_bytes[1]==6001994940+p.gpu_slots[1]*expert_bytes &&
                  p.gpu_slots==split.slot_cap && p.host_charge<=host_ceiling && !mock::allocated,
                  "B25 full dry run");
            std::cout << "B25 CLI " << n << ' ' << target::name(format) << " dry charge="
                      << p.host_charge << " slack=" << host_ceiling-p.host_charge << '\n';
        }
    }
    Catalog geometry("geometry");
    for (auto topology : {Topology::A0,Topology::B25}) {
        Budget session;
        session.host_limit = SIZE_MAX;
        session.topology = topology;
        session.extra_host_bytes = 192*MiB;
        session.ring_slots = 8;
        session.readers = 9;
        target::Layout{512,0,KVFormat::bf16}.reserve(session);
        check(session.host_limit==host_ceiling,"explicit session cap");
        const auto fit = plan_placement(geometry,session);
        check(fit.topology==topology && fit.host_charge<=host_ceiling,"session placement");
        if (topology==Topology::B25) {
            check_split(fit);
            size_t front = 0;
            for (int l = 0; l < split_layer; ++l) front += 100+l;
            check(fit.gpu_bytes[0]==front+fit.gpu_slots[0]*expert_bytes &&
                  fit.gpu_slots==session.slot_cap,"wrong B25 arena or quota");
        }
        session.host_limit = fit.host_charge-1;
        rejects([&]{ plan_placement(geometry,session); },"RAM cap");
        session.host_limit = host_ceiling;
        session.extra_host_bytes += host_ceiling-fit.host_charge;
        check(plan_placement(geometry,session).host_charge==host_ceiling,"exact topology cap");
        ++session.extra_host_bytes;
        rejects([&]{ plan_placement(geometry,session); },"RAM cap");
    }
    mock::capacity = saved;
    std::cout << "budget PASS ceiling=" << 57*GiB << " charge=" << p.host_charge << '\n';
}

void mixed_budgets() {
    mock::clean();
    const bool audited = std::getenv("HY4_TEST_TENSORS");
    Catalog service(audited ? "audited" : "serve");
    auto saved = mock::capacity;
    mock::capacity = {16*GiB,16*GiB};
    check(Budget{}.cold_format==ColdFormat::w4 && target::cold_format(nullptr)==ColdFormat::w4 &&
          target::cold_format("w4")==ColdFormat::w4,"lossless default");
    rejects([] { target::cold_format("mixed"); },"HY4_COLD_FORMAT");
    for (auto topology : {Topology::A0,Topology::B25})
    for (int n : {4096,32768,131072})
    for (auto format : {KVFormat::bf16,KVFormat::q8_0_v1,KVFormat::fp32})
    for (bool extra_vit : {false,true}) {
        if (format==KVFormat::fp32 && n!=4096) continue;
        const bool split = topology==Topology::B25;
        Budget b;
        b.async_load = true;
        b.topology = topology;
        b.readers = 10;
        b.ring_slots = 8;
        b.extra_host_bytes = 192*MiB;
        b.gpu_overhead = 512*MiB;
        // Production worker always pays 2 GiB for HTTP + CPU ViT. Also
        // check a stricter variant retaining a second, device-side copy.
        b.omit_vision = !extra_vit;
        if (split && std::getenv("HY4_TEST_ORDER")) b.expert_order = std::getenv("HY4_TEST_ORDER");
        target::Layout{n,n>4096 ? 128 : 0,format}.reserve(b,true);
        b.cold_format = target::cold_format("mixedbit");
        auto p = plan_placement(service,b);
        if (split) check_split(p);
        const size_t count = moe_layers*experts-p.gpu_slots[0]-p.gpu_slots[1];
        const size_t fixed = 11126001252+(extra_vit ? 933258720 : 0);
        const size_t payload = count*cold::example_bytes;
        check(!b.omit_draft && p.host_bytes==payload && p.host_arena==align_up(payload,page) &&
              p.gpu_bytes[0]+p.gpu_bytes[1]==fixed+(moe_layers*experts-count)*expert_bytes &&
              p.host_charge<host_ceiling && p.host_charge>payload+b.host_reserve+b.extra_host_bytes &&
              !mock::allocated,"mixedbit service admission");
        b.host_limit = p.host_charge;
        check(plan_placement(service,b).host_charge==b.host_limit,"exact mixedbit charge");
        --b.host_limit;
        rejects([&]{ plan_placement(service,b); },"RAM cap");
        b.host_limit = host_ceiling;
        b.cold_format = ColdFormat::w4;
        size_t w4_charge = 0;
        try {
            auto raw = plan_placement(service,b);
            check(raw.owner==p.owner && raw.gpu_bytes==p.gpu_bytes,"changed GPU owners");
            w4_charge = raw.host_charge;
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("RAM cap")==std::string::npos) throw;
        }
        std::cout << (audited ? "audited " : "fixture ") << (split ? "B25 " : "A0 ")
                  << n << ' ' << target::name(format) << " extra_vit=" << extra_vit
                  << " slots=" << p.gpu_slots[0] << ',' << p.gpu_slots[1] << ',' << count
                  << " charge=" << p.host_charge << " slack=" << host_ceiling-p.host_charge
                  << " saved=" << count*(expert_bytes-cold::example_bytes)
                  << " w4=" << (w4_charge ? std::to_string(w4_charge) : "reject") << '\n';
    }
    mock::capacity = saved;
}

// Use the same non-contiguous logical IDs for rank, map and global order.
int logical(int l, int r) { return (153*r+7*l)%experts; }

struct Policies {
    std::string map = "loader-"+std::to_string(Clock::now().time_since_epoch().count())+".map";
    std::string order = map+".order";
    Policies() {
        std::ofstream m(map), o(order);
        for (int l = 1; l <= moe_layers; ++l) {
            int a = 46+l%5, b = 101+l%3;
            m << a << ' ' << b;
            for (int r = 0; r < a+b; ++r) m << ' ' << logical(l,r);
            m << '\n';
        }
        for (int r = 0; r < experts; ++r)
            for (int l = 1; l <= moe_layers; ++l) o << (l-1)*experts+logical(l,r) << ' ';
        check(m.good() && o.good(),"writing expert fixtures");
    }
    ~Policies() { std::remove(map.c_str()); std::remove(order.c_str()); }
};

void slices(const Catalog& small) {
    Catalog whole("geometry");
    Policies files;
    auto saved = mock::capacity;
    constexpr size_t panel = 3649536;
    struct Window { int lo, hi; size_t ssd, moe; };
    enum Policy { prefix, ranked, mapped, ordered, reinvest };
    // True packed + scale sizes. [0,4) used to be short by exactly 4608 B.
    for (Window w : {Window{0,1,0,0}, Window{0,4,GiB,5605687296},
                     Window{3,5,0,3737124864}, Window{11,16,2*GiB,9342812160},
                     Window{0,42,3*GiB,76611059712}}) {
        const int first = std::max(1,w.lo);
        const size_t active = w.hi-first;
        size_t hot = mock::hot;
        for (int l = w.lo; l < w.hi; ++l) hot += 100+l;
        for (auto policy : {prefix,ranked,mapped,ordered,reinvest}) {
            mock::clean();
            mock::capacity = {hot+60*41*panel,110*41*panel};
            auto b = setup();
            b.first_layer = w.lo;
            b.end_layer = w.hi;
            b.expert_limit = {54,108};
            b.expert_rank.clear();
            if (policy == ranked) {
                for (int l = 1; l <= moe_layers; ++l)
                    for (int r = 0; r < experts; ++r) b.expert_rank[l][logical(l,r)] = r;
            } else if (policy == mapped) b.expert_map = files.map;
            else if (policy == ordered || policy == reinvest) {
                b.expert_order = files.order;
                b.base_slots = {40*active,95*active};
                b.reinvest = policy == reinvest;
                b.kv_credit = 2*panel+1;
            }
            auto p = plan_placement(whole,b);
            std::array<size_t,2> slots{};
            for (int l = 1; l <= moe_layers; ++l) {
                int a = 54, n = 108;
                if (policy == mapped) { a = 46+l%5; n = 101+l%3; }
                if (policy == ordered || policy == reinvest) { a = 40; n = 95; }
                for (int r = 0; r < experts; ++r) {
                    const int id = policy == prefix ? r : logical(l,r);
                    int d = host;
                    if (l >= first && l < w.hi) {
                        if (r < a) d = 0;
                        else if (r < a+n) d = 1;
                        else if (policy == reinvest && r == a+n && l-first < 2) d = 0;
                    }
                    check(p.owner[l-1][id]==d,"sliced owner");
                    if (d != host) ++slots[d];
                }
            }
            const size_t cold = w.moe-(slots[0]+slots[1])*panel;
            check(p.gpu_slots==slots && p.gpu_bytes[0]==hot+slots[0]*panel &&
                  p.gpu_bytes[1]==slots[1]*panel && p.ssd_bytes==w.ssd &&
                  p.host_bytes==cold && p.host_arena==cold && !mock::allocated,"exact slice bytes");

            // Materialize the same owners at reduced, deliberately unaligned
            // strides. Real geometry above is always a dry run, never a 76 GB read.
            if (w.hi > int(mock::layers)+1) continue;
            mock::capacity = saved;
            const size_t unit = mock::stride+mock::scales;
            if (b.kv_credit) b.kv_credit = 2*unit+1;
            Model m(small,b);
            auto& q = m.placement();
            check(q.owner==p.owner && q.load.completed==std::array<size_t,3>{
                      mock::hot+slots[0]*unit,slots[1]*unit,(active*experts-slots[0]-slots[1])*unit},
                  "sliced load bytes");
            for (int l = 1; l <= int(mock::layers); ++l) {
                const auto name = "model.layers."+std::to_string(l)+".packed";
                if (l < first || l >= w.hi) {
                    rejects([&]{ m.weight(name,0); },"");
                    continue;
                }
                for (int id = 0; id < experts; ++id) {
                    auto x = m.weight(name,id);
                    check(x.values.device==p.owner[l-1][id] && x.values.device==x.scales.device,
                          "sliced packed/scale owner");
                }
            }
        }
        std::cout << "slice [" << w.lo << ',' << w.hi << ") moe=" << w.moe << " policies=5 PASS\n";
    }
    mock::capacity = saved;
    mock::clean();
}

#ifdef HY4_TEST_MIXEDBIT
void mixed_model() {
    mock::clean();
    auto cores = affinity::startup();
    check(cores.count==9 || cores.count==10,"expected 9 or 10 healthy workers");
    Catalog catalog("raw");
    auto raw = std::make_unique<Expert>();
    std::array<cold::Panel,experts> reference{};
    // Optional (raw_expert, Codec.pack(...,"example")) pairs for L4 IDs
    // 1,510 in that order, as emitted by engine/kernels/cold_mixedbit.py.
    auto path = std::getenv("HY4_TEST_EXPERTS");
    std::ifstream in;
    if (path) in.open(path,std::ios::binary);
    mock::encoding = true;
    for (int id : {1,510}) {
        if (path) {
            for (auto suffix : {"gate_up_proj_packed","gate_up_proj_scale",
                                "down_proj_packed","down_proj_scale"}) {
                auto& t = catalog.at(std::string("model.layers.4.mlp.experts.")+suffix);
                const size_t n = t.bytes/experts;
                auto& part = mock::teacher[t.offset+id*n];
                part.resize(n);
                check(bool(in.read(reinterpret_cast<char*>(part.data()),n)),"teacher W4");
            }
        }
        auto& record = mock::records[mixedbit::index(4,id)];
        record = std::make_unique<mixedbit::Buffer>();
        mixedbit::encode(catalog,4,id,*raw,*record);
        if (path) {
            std::vector<char> panel(cold::example_bytes);
            check(in.read(panel.data(),panel.size()) &&
                  !std::memcmp(panel.data(),record->data,panel.size()),"teacher HYCB");
        }
        reference[id] = {reinterpret_cast<const uint8_t*>(record->data),cold::example_bytes};
    }
    check(mock::raw_bytes==2*sizeof(Expert),"four-part gather");
    mock::encoding = false;
    mock::teacher.clear();
    mock::clean();
    auto b = setup();
    b.async_load = Budget{}.async_load;
    b.first_layer = 4;
    b.expert_rank.clear();
    auto& rank = b.expert_rank[4];
    int next = 0;
    for (int id = 0; id < experts; ++id)
        rank[id] = id==1 ? 510 : id==510 ? 511 : next++;
    b.readers = cores.count;
    b.ring_slots = 2;
    target::expert_policy(b);
    check(b.cold_format==ColdFormat::mixedbit && b.cold_cache=="cache","mixedbit environment");
    mock::capacity = {255*expert_bytes,255*expert_bytes};
    auto p = plan_placement(catalog,b);
    check(p.host_bytes==2*cold::example_bytes,"cold size");
    auto limit = b;
    limit.host_limit = p.host_charge-1;
    rejects([&]{ Model m(catalog,limit); },"RAM cap");
    check(!mock::allocated && !mock::reads,"allocated before cap");
    limit = b;
    limit.cold_cache = "short";
    rejects([&]{ Model m(catalog,limit); },"cache length");
    check(!mock::allocated && !mock::reads,"allocated before cache length");
    mock::clean();
    auto& broken = mock::records.begin()->second;
    for (size_t pos : {size_t(10),size_t(2048),cold::example_bytes}) {
        broken->data[pos] ^= std::byte{1};
        rejects([&]{ Model m(catalog,b); },"corrupt mixedbit");
        broken->data[pos] ^= std::byte{1};
        mock::clean();
    }
    mock::panel_reads = mock::raw_bytes = 0;
    Model model(catalog,b);
    auto& load = model.placement().load;
    check(mock::raw_bytes==510*expert_bytes && mock::panel_reads==2 &&
          load.completed==std::array<size_t,3>{p.gpu_bytes[0],p.gpu_bytes[1],p.host_bytes},
          "cache/raw coverage");
    for (int id : {0,511}) {
        rejects([&]{ model.cold_panel(4,id); },"not a resident");
        for (auto& [name,t] : catalog.tensors()) {
            auto v = model.view(name,id);
            check(v.bytes==t.bytes/experts && v.device==(id ? 1 : 0),"hot owner");
            for (size_t i = 0; i < v.bytes; ++i)
                check(v.data[i]==mock::pattern(t.offset+id*v.bytes+i),"hot bytes");
        }
    }
    std::array<int,experts> owners{}, slots{};
    target::ColdDispatch wired;
    wired.bind(model,4);
    for (int id = 0; id < experts; ++id) {
        owners[id] = p.owner[3][id];
        slots[id] = wired.owns(id) ? id : -1;
        check(wired.owns(id)==(owners[id]==host),"wrong cold lane");
        if (owners[id]!=host) continue;
        rejects([&]{ model.weight("model.layers.4.mlp.experts.down_proj_packed",id); },"no raw");
        auto panel = model.cold_panel(4,id);
        check(panel.bytes==cold::example_bytes &&
              !std::memcmp(panel.data,reference[id].data,panel.bytes),"panel mismatch");
    }
    cold::Layer standalone(4,owners,reference);
    affinity::verify_openmp(cores);
    constexpr int rows = 17;
    std::vector<int> ids(rows*routes);
    std::vector<float> x(rows*dim),gain(rows*routes),mid(rows*routes*dim),part(mid.size());
    std::vector<float> got(rows*dim),want(rows*dim);
    for (int i = 0; i < rows*dim; ++i) x[i] = ((i*89)%191-95)*.002f;
    for (int i = 0; i < rows*routes; ++i) {
        ids[i] = 20+i%routes;
        gain[i] = (i%11+1)*.015f;
    }
    for (int t = 0; t < rows; ++t) {
        ids[t*routes+t%routes] = 510;
        if (t%2==0) ids[t*routes+(t+1)%routes] = 1;
        ids[t*routes+(t+2)%routes] = 511;
    }
    MoE m{nullptr,nullptr,x.data(),gain.data(),mid.data(),part.data(),got.data()};
    auto compare = [&](int n) {
        check(std::all_of(want.begin(),want.begin()+n*dim,[](float v){ return std::isfinite(v); }) &&
              std::any_of(want.begin(),want.begin()+n*dim,[](float v){ return v!=0; }) &&
              !std::memcmp(want.data(),got.data(),n*dim*sizeof(float)),"cold dispatch parity");
    };
    auto oracle = [&](int off, int n) {
        standalone.run(n,ids.data()+off*routes,{nullptr,nullptr,x.data()+off*dim,
            gain.data()+off*routes,mid.data(),part.data(),want.data()+off*dim});
        std::fill(got.begin(),got.end(),-1.f);
        std::fill(part.begin(),part.end(),-1.f);
    };
    for (int n = 1; n <= max_batch; ++n) {
        oracle(0,n);
        Plan plan(n,ids.data(),slots.data());
        check(plan.partial && plan.jobs.size()==2 && plan.jobs.back().count==n,"missing m");
        m.jobs = plan.jobs.data();
        wired.run(plan,m);
        compare(n);
    }
    for (int off = 0; off < rows; off += max_batch) oracle(off,std::min(max_batch,rows-off));
    prefill::Schedule a(rows,ids.data(),p.owner[3],prefill::Policy::cpu);
    check(!a.streamed && a.cpu.jobs.size()==5 && a.local.hits && a.peer.hits,"bulk plan");
    m.jobs = a.cpu.jobs.data();
    wired.grouped(a.cpu.jobs,rows,m,a.offsets,a.mask.data());
    compare(rows);
    slots.fill(-1);
    wired.run(Plan(1,ids.data(),slots.data()),m);
    check(std::all_of(got.begin(),got.begin()+dim,[](float v){ return v==0; }),"stale CPU");
    std::cout << "mixedbit PASS OpenMP=" << cores.count << " places=" << cores.places()
              << " async=" << b.async_load << " teacher=" << bool(path)
              << " m=1..8 bulk=17 bitwise hot=0,511 cold=1,510 cache faults=4\n";
}
#endif

void verify(const Catalog& cat,Budget b) {
    using namespace mock;
    clean();
    mock::device = 1;
    Model model(cat,b);
    check(mock::device==1,"device restore");
    auto p = model.placement();
    check(p.ssd_bytes==GiB && p.gpu_experts[0]==100 && p.gpu_experts[1]==128,"placement");
    check(p.load.jobs==13 && reads==13 && p.load.aligned_read_bytes>hot+512*column,"coverage");
    check(p.load.completed[0]==capacity[0] && p.load.completed[1]==capacity[1] &&
          p.load.completed[2]==p.host_bytes,"retired");
    for (auto n : p.load.peak_pending) check(n && n<b.ring_slots,"credits");
    if (b.async_load) {
        check(issued && owners.size()==2 && !drained,"async event retirement");
        for (auto id : owners) check(!readers.count(id),"owner ran as reader");
    } else check(!issued,"sync called async");
    rejects([&]{ model.view("table"); },"");
    rejects([&]{ model.view("vit.x"); },"");
    rejects([&]{ model.view("model.dfly_layers.x"); },"");
    auto bytes = [&](View v,const Tensor& t,int id) {
        size_t n = t.bytes/(t.kind==Kind::expert ? experts : 1);
        check(v.bytes==n,"view size");
        for (size_t i = 0; i < n; ++i)
            check(v.data[i]==pattern(t.offset+id*n+i),"payload mismatch");
    };
    bytes(model.view("hot"),cat.at("hot"),0);
    for (unsigned l = 1; l <= mock::layers; ++l) {
        auto key = "model.layers."+std::to_string(l)+".";
        for (int id = 0; id < experts; ++id) {
            int rank = b.expert_rank.empty() ? id : b.expert_rank.at(l)[id];
            auto w = model.weight(key+"packed",id);
            check(w.values.device==(rank<100 ? 0 : rank<228 ? 1 : host) &&
                  w.values.device==w.scales.device,"owner mismatch");
            bytes(w.values,cat.at(key+"packed"),id);
            bytes(w.scales,cat.at(key+"scale"),id);
        }
    }
    std::cout << "verified async=" << b.async_load << " jobs=" << p.load.jobs
              << " spans=" << p.load.spans << " slots=" << b.ring_slots
              << " payload=" << hot+512*column << '\n';
}
} // namespace

int main() try {
    using namespace hy4;
    Catalog cat("fixture");
    budgets(cat);
    mixed_budgets();
    slices(cat);
    auto b = setup();
    b.async_load = Budget{}.async_load;
    verify(cat,b);
    b.async_load = false;
    verify(cat,b);
    b.async_load = true;
    b.ring_slots = 2;
    verify(cat,b);
    b.expert_rank.clear();
    b.ring_slots = 8;
    verify(cat,b);
    for (auto pair : {std::pair(mock::short_read,"short read"),std::pair(mock::enqueue,"hipMemcpyAsync"),
                      std::pair(mock::record,"hipEventRecord"),std::pair(mock::event,"hipEventSynchronize"),
                      std::pair(mock::pin,"hipHostMalloc"),std::pair(mock::pressure,"RAM budget"),
                      std::pair(mock::vram,"insufficient VRAM")}) {
        mock::clean();
        mock::fault = pair.first;
        rejects([&]{ Model m(cat,setup()); },pair.second);
        if (pair.first==mock::record || pair.first==mock::event || pair.first==mock::enqueue)
            check(mock::drained>0,"lost in-flight DMA");
        mock::clean();
        std::cout << "rejected and drained " << pair.second << '\n';
    }
    verify(cat,setup());
    mock::clean();
#ifdef HY4_TEST_MIXEDBIT
    mixed_model();
    mock::clean();
#endif
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
