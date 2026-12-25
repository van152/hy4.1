#include "tier_loader.hpp"
#include "hip_util.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <system_error>
#include <linux/mman.h>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace hy4;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

size_t proc(const std::string& path, const std::string& key) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string name;
        size_t val;
        if (s >> name >> val && name == key + ":") return val;
    }
    throw std::runtime_error("missing /proc metric: " + key);
}

size_t disk_bytes() { return proc("/proc/self/io", "read_bytes"); }

void occupancy(const char* phase) {
    std::cout << phase << " available_MiB=" << available_ram()/MiB
              << " rss_KiB=" << proc("/proc/self/status", "VmRSS")
              << " hwm_KiB=" << proc("/proc/self/status", "VmHWM")
              << " anon_KiB=" << proc("/proc/self/status", "RssAnon") << std::endl;
    for (int i : {0,1}) {
        const auto g = gpu_info(i);
        std::cout << "gpu=" << i << " " << g.name << " " << g.pci << " used=" << g.used
                  << " total=" << g.total << " hip_free=" << g.hip_free << std::endl;
    }
}

// Linux 6.5+ counts resident pages directly in the file's page cache.
// Unlike mincore this does not walk virtual pages for all 118 GiB.
size_t cached_pages(const Catalog& c) {
    size_t total = 0;
    for (const auto& [layer, table] : c.tables()) {
        const auto& t = c.at(table.name);
        struct cachestat_range range{t.offset, t.bytes};
        struct cachestat stats{};
        if (syscall(SYS_cachestat, t.file->fd(), &range, &stats, 0))
            throw std::system_error(errno, std::generic_category(), "cachestat");
        total += stats.nr_cache;
    }
    return total;
}

// No HIP calls on the monitoring thread. Keep the worker alive only over
// load + resident verification + direct gathers, not the buffered oracle.
class Monitor {
    std::atomic<bool> stop{false};
    std::exception_ptr error;
    std::thread worker;

public:
    size_t samples = 0, min_available = SIZE_MAX, max_cached = 0;
    std::array<size_t,2> peak{};

    explicit Monitor(const Catalog& c) {
        auto cards = std::array{gpu_info(0), gpu_info(1)};
        worker = std::thread([&,cards] {
            try {
                while (!stop) {
                    for (int d : {0,1}) {
                        size_t used;
                        auto path = "/sys/bus/pci/devices/"+cards[d].pci+"/mem_info_vram_used";
                        require(bool(std::ifstream(path) >> used), "VRAM sample");
                        peak[d] = std::max(peak[d], used);
                    }
                    min_available = std::min(min_available, available_ram());
                    max_cached = std::max(max_cached, cached_pages(c));
                    ++samples;
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            } catch (...) { error = std::current_exception(); }
        });
    }

    void finish() {
        stop = true;
        worker.join();
        if (error) std::rethrow_exception(error);
        require(samples > 0, "no VRAM samples");
        std::cout << "samples=" << samples << " peak_vram=" << peak[0] << "," << peak[1]
                  << " min_available_MiB=" << min_available/MiB
                  << " max_table_pages=" << max_cached << std::endl;
    }

    ~Monitor() {
        stop = true;
        if (worker.joinable()) worker.join();
    }
};

void describe(const Catalog& c) {
    size_t hot = 0, moe = 0, ssd = 0, int4 = 0, fp8 = 0;
    std::map<std::string, int> files;
    for (const auto& [name, t] : c.tensors()) {
        files[t.file->path]++;
        if (t.kind == Kind::hot) hot += t.bytes;
        if (t.kind == Kind::expert) moe += t.bytes;
        if (t.kind == Kind::engram) ssd += t.bytes;
        int4 += t.encoding == Encoding::int4_group128;
        fp8 += t.encoding == Encoding::fp8_block128;
    }
    std::cout << "files=" << files.size() << " tensors=" << c.tensors().size()
              << " int4=" << int4 << " fp8=" << fp8 << " hot=" << hot << " moe=" << moe
              << " ssd=" << ssd << " total=" << hot+moe+ssd << std::endl;
}

void lookup(const Catalog& c, Monitor* monitor = nullptr) {
    EngramReader reader(c);
    std::array<Lookup,64> requests;
    std::array<Row,64> result;
    size_t i = 0;
    for (auto& [layer, table] : c.tables())
        for (size_t h = 0; h < heads; ++h) requests[i++] = {layer,h,0};
    const size_t before = cached_pages(c);
    std::mt19937_64 rng(410);
    uint64_t checksum = 0;
    for (auto [batch, reps] : {std::pair{1,1024}, {16,512}, {64,256}}) {
        std::vector<double> us;
        us.reserve(reps);
        size_t bytes = disk_bytes();
        for (int rep = 0; rep < reps; ++rep) {
            auto* req = requests.data() + batch*(rep%(64/batch));
            for (int j = 0; j < batch; ++j) {
                const auto& starts = c.tables().at(req[j].layer).starts;
                req[j].row = rng() % (starts[req[j].head+1]-starts[req[j].head]);
            }
            const auto start = Clock::now();
            reader.gather(req, result.data(), batch);
            us.push_back(elapsed(start)*1e6);
            for (int j = 0; j < batch; ++j) checksum += uint8_t(result[j][0]);
        }
        bytes = disk_bytes()-bytes;
        std::sort(us.begin(), us.end());
        std::cout << "rows=" << batch << " reps=" << reps << " us_p50=" << us[reps/2]
                  << " p95=" << us[reps*95/100] << " p99=" << us[reps*99/100]
                  << " read_bytes=" << bytes << std::endl;
    }
    const size_t after = cached_pages(c);
    std::cout << "engram_pages_pre=" << before << " post=" << after
              << " checksum=" << checksum << std::endl;

    if (monitor) monitor->finish();
    require(after <= before+16, "Engram direct gathers grew page cache");
    auto invalid = requests[0];
    invalid.row = c.tables().at(invalid.layer).starts[1];
    bool refused = false;
    try { reader.gather(&invalid, result.data(), 1); }
    catch (const std::out_of_range&) { refused = true; }
    require(refused, "out-of-range row accepted");

    // Buffered oracle only AFTER the timed direct-I/O/cache interval.
    // Exercise first, last, straddling and random rows in every head.
    size_t checked = 0;
    for (int edge = 0; edge < 4; ++edge) {
        for (auto& q : requests) {
            const auto& tab = c.tables().at(q.layer);
            const auto& t = c.at(tab.name);
            const size_t base = tab.starts[q.head];
            if (edge == 0) q.row = 0;
            if (edge == 1) q.row = tab.starts[q.head+1]-base-1;
            if (edge == 2) {
                q.row = 0;
                while ((t.offset+(base+q.row)*row_bytes)%page + row_bytes <= page) ++q.row;
            }
            if (edge == 3) q.row = rng()%(tab.starts[q.head+1]-base);
        }
        reader.gather(requests.data(), result.data(), requests.size());
        for (size_t k = 0; k < requests.size(); ++k) {
            auto q = requests[k];
            const auto& tab = c.tables().at(q.layer);
            const auto& t = c.at(tab.name);
            Row ref;
            const int fd = open(t.file->path.c_str(), O_RDONLY | O_CLOEXEC);
            require(fd >= 0, "oracle open failed");
            posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            const auto off = t.offset+(tab.starts[q.head]+q.row)*row_bytes;
            const auto n = pread(fd, ref.data(), row_bytes, off);
            close(fd);
            require(n == ssize_t(row_bytes) && ref == result[k], "wrong Engram row");
            ++checked;
        }
    }
    std::cout << "verified_rows=" << checked << std::endl;
}

void ddr() {
    constexpr size_t bytes = 768*MiB;
    constexpr int threads = 12, rounds = 8;
    constexpr size_t words = bytes/threads/sizeof(uint64_t);
    std::vector<uint64_t> a(bytes/8), b(bytes/8);
    std::mt19937_64 rng(41);
    uint64_t reference = 0;
    for (auto& v : a) reference += (v = rng());
    for (bool copy : {false,true}) {
        std::array<uint64_t, threads> sums{};
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        for (int i = 0; i < threads; ++i) workers.emplace_back([&,i] {
            const auto* src = a.data()+words*i;
            auto* dst = b.data()+words*i;
            ++ready;
            while (!go) std::this_thread::yield();
            uint64_t acc = 0;
            for (int r = 0; r < rounds; ++r) {
                // Keep every pass observable, including repeated copies.
                asm volatile("" ::: "memory");
                if (copy) std::memcpy(dst, src, words*sizeof(uint64_t));
                else for (size_t j = 0; j < words; ++j) acc += src[j];
            }
            sums[i] = acc;
        });
        while (ready < threads) std::this_thread::yield();
        auto start = Clock::now();
        go = true;
        for (auto& w : workers) w.join();
        double dt = elapsed(start);
        uint64_t sum = 0;
        for (auto part : sums) sum += part;
        require(copy ? a == b : sum == rounds*reference, "DDR mismatch");
        std::cout << "DDR " << (copy ? "memcpy" : "sum") << " seconds=" << dt
                  << " payload_GBps=" << bytes*rounds/dt/1e9 << std::endl;
    }
}

void bus() {
    ddr();
    constexpr size_t bytes = 64*MiB, rounds = 16;
    Pinned src(bytes), dst(bytes);
    std::mt19937 rng(410);
    for (size_t j = 0; j < bytes; ++j) src.data()[j] = std::byte(rng() & 255);
    for (int d : {0,1}) {
        HY4_HIP(hipSetDevice(d));
        void* gpu;
        HY4_HIP(hipMalloc(&gpu, bytes));
        for (bool down : {false,true}) {
            auto transfer = [&] {
                if (down) HY4_HIP(hipMemcpy(dst.data(), gpu, bytes, hipMemcpyDeviceToHost));
                else HY4_HIP(hipMemcpy(gpu, src.data(), bytes, hipMemcpyHostToDevice));
            };
            transfer();
            auto start = Clock::now();
            for (size_t n = 0; n < rounds; ++n) transfer();
            HY4_HIP(hipDeviceSynchronize());
            double dt = elapsed(start);
            std::cout << "gpu=" << d << (down ? " D2H" : " H2D") << " seconds=" << dt
                      << " GBps=" << bytes*rounds/dt/1e9 << std::endl;
        }
        require(!std::memcmp(src.data(), dst.data(), bytes), "PCIe corruption");
        HY4_HIP(hipFree(gpu));
        std::memset(dst.data(), 0, bytes);
    }
}

void verify(const Catalog& c, const Model& model) {
    const auto& p = model.placement();
    std::array<size_t,3> bytes{};
    size_t samples = 0, tensors = 0;
    alignas(page) std::byte scratch[2*page];
    for (const auto& [name, t] : c.tensors()) {
        if (t.kind == Kind::engram) continue;
        ++tensors;
        const bool moe = t.kind == Kind::expert;
        const auto count = moe ? experts : 1;
        for (size_t i = 0; i < count; ++i) {
            const int id = moe ? int(i) : -1;
            const auto w = model.weight(name, id);
            const auto v = w.values;
            const int expect = !moe || i < p.gpu_experts[0] ? 0 :
                               i < p.gpu_experts[0]+p.gpu_experts[1] ? 1 : host;
            require(v.device == expect && v.bytes == t.bytes/count &&
                    (!w.scales.data || w.scales.device == expect), "bad tier: " + name);
            bytes[expect+1] += v.bytes;
            // Check both sides of every split and the middle of each tensor.
            if (i && i+1 != count && i != count/2 &&
                i != p.gpu_experts[0] && i+1 != p.gpu_experts[0] &&
                i != p.gpu_experts[0]+p.gpu_experts[1] &&
                i+1 != p.gpu_experts[0]+p.gpu_experts[1]) continue;
            const size_t n = std::min(v.bytes, size_t(64));
            for (size_t pos : {size_t(0), v.bytes-n}) {
                std::byte result[64];
                const auto* ref = t.file->read(t.offset+i*v.bytes+pos, n, scratch, sizeof scratch);
                if (v.device == host) std::memcpy(result, v.data+pos, n);
                else {
                    HY4_HIP(hipSetDevice(v.device));
                    HY4_HIP(hipMemcpy(result, v.data+pos, n, hipMemcpyDeviceToHost));
                }
                require(!std::memcmp(result, ref, n), "wrong resident bytes: " + name);
                ++samples;
                if (v.bytes == n) break;
            }
        }
    }
    require(bytes[0] == p.host_bytes && bytes[1] == p.gpu_bytes[0] && bytes[2] == p.gpu_bytes[1],
            "tier accounting mismatch");
    if (p.host_bytes) {
        const auto cpu = model.view("model.layers.1.mlp.experts.gate_up_proj_packed", experts-1);
        Pinned stage(512*KiB);
        std::vector<std::byte> back(cpu.bytes);
        for (int d : {0,1}) {
            HY4_HIP(hipSetDevice(d));
            void* dev;
            HY4_HIP(hipMalloc(&dev, cpu.bytes));
            stage.upload(cpu, d, dev);
            HY4_HIP(hipMemcpy(back.data(), dev, cpu.bytes, hipMemcpyDeviceToHost));
            HY4_HIP(hipFree(dev));
            require(!std::memcmp(back.data(), cpu.data, cpu.bytes), "expert upload mismatch");
        }
    }
    std::cout << "verified_tensors=" << tensors << " windows=" << samples << std::endl;
}

void load(const Catalog& c) {
    occupancy("before");
    Budget reject;
    reject.host_reserve = SIZE_MAX;
    bool refused = false;
    try { Model invalid(c, reject); }
    catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("RAM budget") == 0;
        if (!refused) throw;
    }
    require(refused, "impossible budget accepted");
    std::cout << "impossible_budget=rejected" << std::endl;
    size_t pages = cached_pages(c);
    Monitor monitor(c);
    const std::array baseline{gpu_info(0), gpu_info(1)};
    rusage initial{};
    getrusage(RUSAGE_SELF, &initial);
    const size_t io = disk_bytes();
    const auto start = Clock::now();
    {
        Model model(c);
        const auto& p = model.placement();
        std::cout << "load_s=" << elapsed(start) << " read_bytes=" << disk_bytes()-io
                  << " gpu0=" << p.gpu_bytes[0] << " gpu1=" << p.gpu_bytes[1]
                  << " experts0=" << p.gpu_experts[0] << " experts1=" << p.gpu_experts[1]
                  << " host=" << p.host_bytes << " ssd=" << p.ssd_bytes << std::endl;
        occupancy("loaded");
        require(proc("/proc/self/status", "RssAnon")*KiB >= p.host_bytes,
                "expert RAM not resident");
        for (int d : {0,1})
            require(gpu_info(d).used + 64*MiB >= baseline[d].used + p.gpu_bytes[d],
                    "physical VRAM growth below payload (possible spill)");
        verify(c, model);
        std::cout << "verified_s=" << elapsed(start)
                  << " table_pages_pre=" << pages << " post=" << cached_pages(c) << std::endl;
        lookup(c, &monitor);
        require(monitor.max_cached <= pages+16, "Engram page-cache growth during load");
        occupancy("verified");
    }
    occupancy("released");
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << "major_faults_delta=" << usage.ru_majflt-initial.ru_majflt
              << " total_s=" << elapsed(start) << std::endl;
    // HIP retains contexts and allocation pools until process exit.
    require(proc("/proc/self/status", "RssAnon")*KiB < GiB, "host pool not released");
    for (int d : {0,1})
        require(gpu_info(d).used < baseline[d].used+GiB, "GPU arenas not released");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("measure catalog|lookup|bus|load MODEL_DIR");
    std::cout << std::fixed << std::setprecision(4);
    const std::string mode = argv[1];
    if (mode == "bus") {
        occupancy("before");
        bus();
    } else {
        const hy4::Catalog c(argv[2]);
        describe(c);
        if (mode == "lookup") lookup(c);
        else if (mode == "load") load(c);
        else if (mode != "catalog") throw std::invalid_argument("unknown mode");
    }
    std::cout << "PASS " << mode << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 1;
}
