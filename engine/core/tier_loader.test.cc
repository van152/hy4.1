// CPU-only: make -C engine/core cpu-check. Compile separately, never link
// these stand-ins into libhy4_tier. All 41x512 IDs and four parts participate;
// only panel sizes, shard bytes, sysfs/Linux allocation and HIP are simulated.
#define HY4_LOADER_TEST
#include "tier_loader.hpp"
#include <atomic>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace hy4 {
constexpr size_t expert_bytes = 512+256+768+256;

namespace mock {
constexpr size_t hot = 8192;
std::array<size_t,2> capacity{};
thread_local int device = 0;
std::atomic<int> live{}, reads{}, writes{}, copies{}, syncs{};
size_t ram = 60*GiB;
bool fail_pin = false, fail_read = false;
int fail_write = 0, fail_sync = 0;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class F> void rejects(F f, const std::string& msg) {
    try { f(); }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(msg) == std::string::npos) throw;
        return;
    }
    throw std::runtime_error("missing rejection: "+msg);
}

void* allocate(size_t bytes) {
    auto p = new std::byte[bytes];
    ++live;
    return p;
}
int release(void* p) {
    delete[] static_cast<std::byte*>(p);
    --live;
    return 0;
}
std::byte pattern(size_t off) {
    return std::byte((off*97 ^ (off>>7) ^ (off>>16) ^ (off>>24)) & 255);
}
} // namespace mock

constexpr int PROT_READ=0, PROT_WRITE=0, MAP_PRIVATE=0, MAP_ANONYMOUS=0, MADV_HUGEPAGE=0;
constexpr void* MAP_FAILED = nullptr;
void* mmap(void*,size_t n,int,int,int,int) { return mock::allocate(n); }
int madvise(void*,size_t,int) { return 0; }
int munmap(void* p,size_t) { return mock::release(p); }
constexpr int hipSuccess=0, hipHostMallocPortable=1, hipMemcpyHostToDevice=2, hipMemcpyDeviceToHost=3;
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
    return mock::fail_pin ? 1 : hipMalloc(p,n);
}
int hipHostFree(void* p) { return hipFree(p); }
int hipDeviceSynchronize() { return ++mock::syncs == mock::fail_sync; }
int hipMemcpy(void* dst,const void* src,size_t n,int kind) {
    ++mock::copies;
    bool fail = kind == hipMemcpyHostToDevice && ++mock::writes == mock::fail_write;
    std::memcpy(dst,src,fail ? n/2 : n);
    return fail;
}
struct GpuInfo { std::string name; size_t total, used, hip_free; };
GpuInfo gpu_info(int d) { return {"mock",mock::capacity[d],0,mock::capacity[d]}; }
size_t available_ram() { return mock::ram; }

Shard::Shard(std::string p) : path(std::move(p)), fd_(-1), size_(128*GiB) {}
Shard::~Shard() = default;
const std::byte* Shard::read(size_t off,size_t n,void* buf,size_t cap) const {
    mock::check(n+off%page <= cap && n <= 4*MiB,"DIO range");
    if (++mock::reads == 3 && mock::fail_read) throw std::runtime_error("short read");
    auto p = static_cast<std::byte*>(buf)+off%page;
    for (size_t i = 0; i < n; ++i) p[i] = mock::pattern(off+i);
    return p;
}

Catalog::Catalog(const std::string& path) {
    auto f = std::make_shared<Shard>(path);
    size_t off = 109;
    auto add = [&](std::string name, size_t n, Kind kind, int layer = 0, std::string scale = "") {
        tensors_.emplace(name,Tensor{f,off,n,DType::I32,{},kind,
                         scale.empty() ? Encoding::plain : Encoding::int4_group128,scale,layer});
        off += n;
    };
    add("vit.x",22*MiB,Kind::hot);
    add("model.dfly_layers.x",20*MiB,Kind::hot);
    add("table",GiB,Kind::engram);
    add("model.layers.0.hot",mock::hot,Kind::hot);
    for (int l = 1; l <= moe_layers; ++l) {
        f = std::make_shared<Shard>(path+std::to_string(l));
        auto base = "model.layers."+std::to_string(l)+".mlp.experts.";
        for (auto part : {"gate_up_proj","down_proj"}) {
            auto name = base+part;
            add(name+"_packed",experts*(part[0]=='g' ? 768 : 512),Kind::expert,l,name+"_scale");
            add(name+"_scale",experts*256,Kind::expert,l);
        }
    }
}

namespace target {
class Target {
public:
    static MorphResult change(Model& m, const std::string& name, std::function<void()> bind) {
        return m.morph(name,bind);
    }
};
}
} // namespace hy4

#include "tier_loader.cpp"

namespace {
using namespace hy4;
using mock::check;
using mock::rejects;

Budget setup(const std::string& bank, Topology topology) {
    Budget b;
    b.readers = 3;
    b.expert_profile = "code";
    b.profile_file = bank;
    b.topology = topology;
    b.slot_cap = topology == Topology::B25 ? std::array<size_t,2>{2773,2351}
                                           : std::array<size_t,2>{1066,4141};
    b.omit_vision = b.omit_draft = true;
    for (int d : {0,1})
        mock::capacity[d] = b.gpu_overhead+b.gpu_reserve[d]+(d ? 0 : mock::hot)
                          +b.slot_cap[d]*expert_bytes;
    return b;
}

void budgets(const Catalog& cat, Budget b) {
    auto p = plan_placement(cat,b);
    check(p.gpu_slots == b.slot_cap && p.ssd_bytes == GiB,"slot or SSD count");
    --mock::capacity[0];
    p = plan_placement(cat,b);
    check(p.gpu_slots[0]+1 == b.slot_cap[0] && p.gpu_slots[1] == b.slot_cap[1],"GPU0 overrun");
    ++mock::capacity[0];
    size_t charge = p.host_bytes-expert_bytes+staging_bytes(b)+b.host_reserve;
    b.host_limit = charge;
    plan_placement(cat,b);
    --b.host_limit;
    rejects([&]{ Model m(cat,b); },"RAM cap");
    check(!mock::live && !mock::reads,"late guard");
    ++b.host_limit;
    mock::ram = charge-1;
    rejects([&]{ Model m(cat,b); },"RAM budget");
    mock::ram = 60*GiB;
    mock::fail_read = true;
    rejects([&]{ Model m(cat,b); },"short read");
    mock::fail_read = false;
    mock::fail_pin = true;
    rejects([&]{ Model m(cat,b); },"hipHostMalloc");
    mock::fail_pin = false;
    check(!mock::live,"load failure leak");
    b.expert_profile.clear();
    b.expert_rank[1] = {};
    rejects([&]{ Model m(cat,b); },"expert order");
}

void verify(const Catalog& cat, const Model& model) {
    auto& p = model.placement();
    if (p.topology == Topology::B25) check_split(p);
    for (auto& [name,t] : cat.tensors()) {
        if (t.kind != Kind::expert || t.scale.empty()) continue;
        for (int id = 0; id < experts; ++id) {
            auto w = model.weight(name,id);
            int owner = p.owner[t.expert_layer-1][id];
            auto part = [&](View v, const Tensor& src) {
                check(v.device == owner && v.bytes == src.bytes/experts,
                      "owner or size");
                size_t first = src.offset+id*v.bytes;
                for (size_t j = 0; j < v.bytes; ++j)
                    check(v.data[j] == mock::pattern(first+j),"lost original bytes");
            };
            part(w.values,t);
            part(w.scales,cat.at(t.scale));
        }
    }
}

void ranked(const Catalog& cat, Budget b) {
    b.expert_profile.clear();
    for (int l = 1; l <= moe_layers; ++l)
        for (int e = 0; e < experts; ++e)
            b.expert_rank[l][e] = (e*153+l*7)%experts;
    Model m(cat,b);
    verify(cat,m);
    for (int l = 1; l <= moe_layers; ++l)
        for (int e = 0; e < experts; ++e) {
            int rank = b.expert_rank[l][e];
            check(m.placement().owner[l-1][e] == (rank < 26 ? 0 : rank < 127 ? 1 : host),
                  "legacy rank mismatch");
        }
    rejects([&]{ target::Target::change(m,"code",[]{}); },"--profile");
}

void exercise(const Catalog& cat, Budget b) {
    using target::Target;
    mock::device = 1;
    Model m(cat,b);
    check(mock::device == 1,"device restore");
    auto initial = m.placement();
    auto hot = m.view("model.layers.0.hot");
    rejects([&]{ m.view("vit.x"); },"");
    rejects([&]{ m.view("table"); },"");
    verify(cat,m);
    int allocations = mock::live, reads = mock::reads;
    mock::copies = mock::writes = mock::syncs = 0;
    auto noop = [] {};
    check(!Target::change(m,"code",noop).epoch && !mock::syncs,"non-idempotent");
    mock::ram = b.host_reserve+morph_workspace-1;
    rejects([&]{ Target::change(m,"zh",noop); },"RAM budget");
    mock::ram = 60*GiB;
    mock::fail_pin = true;
    rejects([&]{ Target::change(m,"zh",noop); },"hipHostMalloc");
    mock::fail_pin = false;
    check(!mock::copies,"failed admission copied data");
    mock::fail_write = 11;
    rejects([&]{ Target::change(m,"zh",noop); },"hipMemcpy");
    mock::fail_write = 0;
    verify(cat,m);
    int calls = 0;
    rejects([&]{
        Target::change(m,"zh",[&] {
            verify(cat,m);
            if (!calls++) throw std::runtime_error("bind");
        });
    },"bind");
    check(calls == 2 && m.placement().owner == initial.owner && !m.placement().profile_epoch &&
          m.placement().expert_profile == "code","stale publication");
    mock::syncs = 0;
    mock::fail_sync = 4; // second card after publishing candidate pointers
    rejects([&]{ Target::change(m,"zh",noop); },"hipDeviceSynchronize");
    mock::fail_sync = 0;
    check(m.placement().owner == initial.owner && !m.placement().profile_epoch,
          "failed fence published candidate");
    verify(cat,m);
    mock::copies = mock::syncs = 0;
    auto r = Target::change(m,"zh",[&]{ verify(cat,m); });
    check(r.epoch == 1 && m.placement().expert_profile == "zh" &&
          size_t(mock::copies) == 8*(r.swaps[0]+r.swaps[1]) && mock::syncs == 4,"device fences");
    check(Target::change(m,"code_zh",noop).epoch == 2,"chain");
    verify(cat,m);
    check(mock::live == allocations && mock::reads == reads && mock::device == 1 &&
          m.view("model.layers.0.hot").data == hot.data,"leak, SSD reread or moved backbone");
    if (b.topology == Topology::A0) {
        rejects([&]{
            Target::change(m,"en",[]{ throw std::runtime_error("fatal bind"); });
        },"discard model");
    } else {
        mock::fail_sync = mock::syncs+1;
        rejects([&]{ Target::change(m,"en",noop); },"discard model");
        mock::fail_sync = 0;
    }
    rejects([&]{ m.placement(); },"discard model");
    rejects([&]{ m.view("model.layers.0.hot"); },"discard model");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("test-loader BANK");
    Catalog cat("fixture");
    budgets(cat,setup(argv[1],Topology::A0));
    ranked(cat,setup(argv[1],Topology::A0));
    for (auto t : {Topology::A0,Topology::B25}) {
        exercise(cat,setup(argv[1],t));
        check(!mock::live,"arena leak");
    }
    std::cout << "loader A0/B25 original slices, epochs, pressure, rollback, poison PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
