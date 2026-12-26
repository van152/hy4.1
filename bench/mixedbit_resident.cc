// CPU-only A0 residency probe. Use section GC and *no* HIP library: only
// plan_placement survives from tier_loader.cpp. GPU free is an optimistic
// physical bound from sysfs, NOT hipMemGetInfo or a measured inference peak.
#include "../engine/core/hip_util.hpp"
#include "../engine/target/layout.hpp"
#include <sys/mman.h>
#include <sys/resource.h>
#include <iostream>
#include <iomanip>
#include <omp.h>
#define HY4_LOADER_TEST
#include "../engine/core/tier_loader.cpp"

namespace hy4 {
size_t available_ram() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    size_t n;
    while (in >> key) {
        if (key == "MemAvailable:" && in >> n) return n*KiB;
        in.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    throw std::runtime_error("MemAvailable");
}

static GpuInfo cards[2];
static bool suspended[2];
GpuInfo gpu_info(int d) { return cards[d]; }

static GpuInfo snapshot(int d) {
    const auto path = "/sys/class/drm/card"+std::to_string(d+1)+"/device/";
    auto read = [&](const char* key) {
        size_t n;
        if (!(std::ifstream(path+key) >> std::setbase(0) >> n))
            throw std::runtime_error(path+key);
        return n;
    };
    if (read("device") != (d ? 0x66afu : 0x7550u))
        throw std::runtime_error("check oak card order");
    size_t total = read("mem_info_vram_total"), used = read("mem_info_vram_used");
    // A runtime-suspended card returns EBUSY on gpu_busy_percent. Do not
    // wake it for this CPU-only probe or label it as a measured 0% sample.
    std::string state;
    if (!(std::ifstream(path+"power/runtime_status") >> state))
        throw std::runtime_error("unavailable runtime_status");
    suspended[d] = state == "suspended";
    if (used >= 3*GiB || used >= total ||
        (!suspended[d] && (state != "active" || read("gpu_busy_percent") > 30)))
        throw std::runtime_error("busy card; no valid baseline");
    return {"sysfs",path,total,used,total-used};
}
} // namespace hy4

int main(int argc, char** argv) try {
    using namespace hy4;
    if (argc != 5) throw std::invalid_argument("resident MODEL CACHE 32768|131072 bf16|q8_0");
    const auto cores = affinity::startup();
    if (cores.count != 9) throw std::runtime_error("expected nine cores");
    affinity::verify_openmp(cores);
    rlimit stack{};
    if (getrlimit(RLIMIT_STACK,&stack) || stack.rlim_cur > 8*MiB)
        throw std::runtime_error("unexpected stack budget");

    int capacity = std::stoi(argv[3]);
    std::string kv = argv[4];
    if ((capacity != 32768 && capacity != 131072) || (kv != "bf16" && kv != "q8_0"))
        throw std::invalid_argument("unknown geometry");
    for (int d : {0,1}) cards[d] = snapshot(d);
    Catalog catalog(argv[1]);
    Shard cache(argv[2]);
    if (cache.size() != mixedbit::file_bytes) throw std::runtime_error("HYCB length");
    const auto identity = cache.identity();
    // Match target spec, including draft, named global order and chunk 128.
    target::Layout layout{capacity,128,kv == "bf16" ? KVFormat::bf16 : KVFormat::q8_0_v1};
    Budget b;
    b.expert_profile = "global";
    b.profile_file = "tracks/hotset/profiles.bin";
    b.extra_host_bytes = 192*MiB;
    b.readers = cores.count;
    b.partial_stripes = true;
    b.omit_vision = true;
    b.gpu_overhead = 512*MiB;
    b.ring_slots = target::target_ring(b);
    b.cold_format = ColdFormat::mixedbit;
    b.cold_cache = argv[2];
    layout.reserve(b);
    const auto p = plan_placement(catalog,b);
    if (p.host_charge > host_ceiling || p.host_arena != align_up(p.host_bytes,page))
        throw std::runtime_error("unexpected host plan");
    const size_t count = mixedbit::records-p.gpu_slots[0]-p.gpu_slots[1];
    if (count*cold::example_bytes != p.host_bytes) throw std::runtime_error("slot count");

    std::unique_ptr<uint8_t[]> arena(new uint8_t[p.host_arena]);
    std::vector<cold::View> views(count);
    std::vector<std::unique_ptr<mixedbit::Buffer>> scratch(cores.count);
    for (auto& buf : scratch) buf = std::make_unique<mixedbit::Buffer>();
    auto start = std::chrono::steady_clock::now();
    size_t filled = 0, low = available_ram();
    for (int l = 1; l <= moe_layers; ++l) {
        low = std::min(low,available_ram());
        if (!ram_fits(available_ram(),p.host_charge-filled*cold::example_bytes,0))
            throw std::runtime_error("host pressure");
        auto sources = mixedbit::sources(catalog,l);
        auto key = mixedbit::stamp(sources);
        std::vector<int> cold_ids;
        for (int e = 0; e < experts; ++e)
            if (p.owner[l-1][e] == host) cold_ids.push_back(e);
        std::exception_ptr failure;
        #pragma omp parallel for schedule(dynamic)
        for (int j = 0; j < int(cold_ids.size()); ++j) {
            try {
                int e = cold_ids[j];
                auto buf = scratch[omp_get_thread_num()]->data;
                cache.read(mixedbit::index(l,e)*mixedbit::stride,mixedbit::stride,buf,mixedbit::stride);
                mixedbit::verify(buf,key,l,e);
                auto dst = arena.get()+(filled+j)*cold::example_bytes;
                std::memcpy(dst,buf,cold::example_bytes);
                views[filled+j] = cold::validate(dst,cold::example_bytes,l,e);
            } catch (...) {
                #pragma omp critical
                { if (!failure) failure = std::current_exception(); }
            }
        }
        if (failure) std::rethrow_exception(failure);
        if (mixedbit::stamp(sources) != key) throw std::runtime_error("changed weights");
        filled += cold_ids.size();
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
    low = std::min(low,available_ram());
    rusage ru{};
    if (filled != count || cache.identity() != identity || getrusage(RUSAGE_SELF,&ru) ||
        size_t(ru.ru_maxrss)*KiB + 2*MiB < p.host_bytes ||
        size_t(ru.ru_maxrss)*KiB + b.host_reserve > host_ceiling || low < b.host_reserve)
        throw std::runtime_error("incomplete residency or memory limit");
    std::cout << R"({"kind":"cpu_cold_only","capacity":)" << capacity
              << R"(,"kv":")" << kv << R"(","physical_total":[)" << cards[0].total << ',' << cards[1].total
              << R"(],"physical_used":[)" << cards[0].used << ',' << cards[1].used
              << R"(],"suspended":[)" << suspended[0] << ',' << suspended[1]
              << R"(],"planned_slots":[)" << p.gpu_slots[0] << ',' << p.gpu_slots[1] << ',' << count
              << R"(],"planned_cache_bytes":)" << layout.cache()
              << R"(,"planned_host_charge":)" << p.host_charge << R"(,"reserve":)" << b.host_reserve
              << R"(,"w4_payload_same_slots":)" << count*expert_bytes
              << R"(,"resident_hycb_bytes":)" << p.host_bytes << R"(,"verified":)" << filled
              << R"(,"maxrss_KiB":)" << ru.ru_maxrss << R"(,"min_available":)" << low
              << R"(,"cold_load_s":)" << elapsed.count() << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
