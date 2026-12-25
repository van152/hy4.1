#include "tier_loader.hpp"
#include "cpu_affinity.hpp"
#ifndef HY4_LOADER_TEST
#include "hip_util.hpp"
#include <sys/mman.h>
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>

namespace hy4 {
namespace {

static_assert(sizeof(size_t) == 8, "64-bit address space required");
constexpr size_t chunk = 4*MiB;
constexpr size_t scratch_bytes = chunk+page;

size_t plus(size_t a, size_t b) {
    if (b > SIZE_MAX-a) throw std::overflow_error("loader byte sum");
    return a+b;
}
size_t times(size_t a, size_t b) {
    if (b && a > SIZE_MAX/b) throw std::overflow_error("loader byte product");
    return a*b;
}
size_t align_up(size_t bytes, size_t a) { return plus(bytes,a-1) & ~(a-1); }

#ifndef HY4_LOADER_TEST
size_t sys_value(const std::string& path) {
    size_t n;
    if (!(std::ifstream(path) >> n)) throw std::runtime_error("cannot read " + path);
    return n;
}

// Also respect tighter parent cgroup-v2 limits when the controller is visible.
size_t available_commit() {
    size_t result = available_ram();
    std::string line;
    std::ifstream groups("/proc/self/cgroup");
    while (std::getline(groups,line)) {
        if (line.rfind("0::/",0) != 0) continue;
        auto path = line.substr(3);
        for (;;) {
            auto prefix = "/sys/fs/cgroup"+path+"/memory.";
            std::string limit;
            if (std::ifstream(prefix+"max") >> limit && limit != "max") {
                const size_t cap = std::stoull(limit), used = sys_value(prefix+"current");
                result = std::min(result, cap > used ? cap-used : 0);
            }
            if (path.empty()) break;
            path.erase(path.rfind('/'));
        }
    }
    return result;
}
#else
size_t available_commit() { return available_ram(); }
#endif

void check_ram(size_t need, size_t reserve) {
    const size_t available = available_commit();
    if (available < reserve || available-reserve < need)
        throw std::runtime_error("RAM budget: available " + std::to_string(available/MiB) +
                                 " MiB, need " + std::to_string(need/MiB) + " MiB plus " +
                                 std::to_string(reserve/MiB) + " MiB reserve");
}

bool excluded(const std::string& name, const Budget& budget) {
    return (budget.omit_vision && name.rfind("vit.",0) == 0) ||
           (budget.omit_draft && name.rfind("model.dfly_layers.",0) == 0);
}

size_t page_tables(size_t bytes) {
    // Base pages even when THP is requested. Include upper levels.
    size_t total = 0;
    for (int i = 0; i < 4; ++i) {
        bytes = times(plus(1,bytes/(page*512)),page);
        total = plus(total,bytes);
    }
    return total;
}

struct Shape {
    size_t jobs = 0, slices = 0, tensors = 0;
    size_t spans() const { return plus(jobs,slices); }
};

Shape shape(const Catalog& catalog, const Budget& b, size_t cold, size_t& arena) {
    Shape s;
    arena = 0;
    for (auto& [name,t] : catalog.tensors()) {
        if (t.kind == Kind::engram || excluded(name,b)) continue;
        if (!t.file || !t.bytes || plus(t.offset,t.bytes) > t.file->size())
            throw std::invalid_argument("invalid resident range");
        s.tensors = plus(s.tensors,1);
        s.jobs = plus(s.jobs,1+(t.bytes-1)/chunk);
        size_t count = 1;
        if (t.kind == Kind::expert) {
            if (t.bytes%experts) throw std::invalid_argument("expert stride");
            if (cold) arena = plus(align_up(arena,256),times(t.bytes/experts,cold));
            count = b.expert_rank.empty() ? 4 : experts;
        }
        s.slices = plus(s.slices,count);
    }
    arena = align_up(arena,page);
    return s;
}

size_t stack_budget() {
#ifndef HY4_LOADER_TEST
    rlimit limit{};
    if (getrlimit(RLIMIT_STACK,&limit)) throw std::runtime_error("stack limit");
    if (limit.rlim_cur != RLIM_INFINITY) return std::max(8*MiB,size_t(limit.rlim_cur));
#endif
    return 8*MiB;
}

// One allocation per (shard, device) instead of per small tensor or a
// multi-GiB HIP allocation. The anonymous host pool is never file-backed.
struct Arena {
    int device = host;
    std::byte* ptr = nullptr;
    size_t size = 0;
    Arena() = default;
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void allocate() {
        if (device == host) {
            void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            ptr = static_cast<std::byte*>(p);
            (void)madvise(ptr, size, MADV_HUGEPAGE);
        } else {
            HY4_HIP(hipSetDevice(device));
            HY4_HIP(hipMalloc(reinterpret_cast<void**>(&ptr), size));
        }
    }
    ~Arena() {
        if (!ptr) return;
        if (device == host) {
            munmap(ptr, size);
        } else {
            (void)hipSetDevice(device);
            (void)hipFree(ptr);
        }
    }
};

struct Slice {
    Arena* arena;
    size_t start;    // byte offset in arena
    size_t offset;   // byte offset relative to tensor
    size_t bytes;
};

struct Entry {
    Tensor tensor;
    std::vector<Slice> slices;
};

// Keep slices in logical (checkpoint) order, changing only the destination
// addresses. view() and every packed/scale pair keep using the original ID.
void permute(Entry& e, const std::array<int,experts>& rank) {
    size_t stride = e.tensor.bytes/experts;
    auto physical = std::move(e.slices);
    e.slices.clear();
    e.slices.reserve(experts);
    for (int id = 0; id < experts; ++id) {
        size_t pos = rank[id]*stride;
        auto it = std::find_if(physical.begin(),physical.end(),[&](const Slice& s) {
            return pos >= s.offset && pos < s.offset+s.bytes;
        });
        if (it == physical.end()) throw std::logic_error("expert offset");
        e.slices.push_back({it->arena,it->start+(pos-it->offset),id*stride,stride});
    }
}

struct CopySpan {
    std::byte* dst;
    size_t src, bytes;
    int tier; // GPUs 0/1, RAM 2
};
struct ReadJob {
    const Shard* file;
    size_t offset, bytes, first, end;
    unsigned mask;
};
void preflight(const Budget& b, Placement& p, const Shape& s, bool entries_built = false) {
    // One contiguous allocation; page-align the interior for O_DIRECT.
    p.staging = align_up(plus(times(b.ring_slots,scratch_bytes),page-1),page);
    const size_t workers = b.readers+(b.async_load ? 2+b.scatter_workers : 0);
    // Bound vector capacities explicitly below. Allow 4 KiB per catalog entry
    // for map nodes, names and copied shapes, plus queue/event/driver slack.
    size_t charge = plus(p.host_arena,p.staging);
    charge = plus(charge,page_tables(charge));
    charge = plus(charge,times(workers,stack_budget()));
    const size_t entry_bytes = plus(times(s.tensors,4096),times(s.slices,sizeof(Slice)));
    charge = plus(charge,entry_bytes);
    charge = plus(charge,times(s.jobs,sizeof(ReadJob)));
    charge = plus(charge,times(s.spans(),sizeof(CopySpan)));
    charge = plus(charge,16*MiB);
    charge = plus(charge,b.extra_host_bytes);
    const size_t limit = std::min(b.host_limit,host_ceiling);
    if (b.host_reserve > limit || charge > limit-b.host_reserve)
        throw std::runtime_error("RAM budget: RAM cap exceeded; reduce context or workspace");
    p.host_charge = charge+b.host_reserve;
    check_ram(entries_built ? charge-entry_bytes : charge,b.host_reserve);
}

} // namespace

Placement plan_placement(const Catalog& catalog, const Budget& budget) {
    if (!budget.readers || budget.readers > 32 || budget.ring_slots < 2 ||
        budget.ring_slots > 64 || !budget.scatter_workers || budget.scatter_workers > 8)
        throw std::invalid_argument("loader concurrency");
    size_t hot = 0, moe = 0;
    Placement p;
    for (auto& [name,t] : catalog.tensors()) {
        if (excluded(name,budget)) continue;
        switch (t.kind) {
        case Kind::hot: hot = plus(hot,t.bytes); break;
        case Kind::expert: moe = plus(moe,t.bytes); break;
        case Kind::engram: p.ssd_bytes = plus(p.ssd_bytes,t.bytes); break;
        }
    }
    if (!moe || moe%experts) throw std::invalid_argument("missing or invalid expert data");
    const size_t column = moe/experts;
    size_t left = experts;
    for (int d : {0,1}) {
        const auto info = gpu_info(d);
        const size_t free = std::min(info.hip_free,info.total-info.used);
        const size_t base = d == 0 ? hot : 0;
        const size_t fixed = plus(plus(budget.gpu_reserve[d],base),budget.gpu_overhead);
        if (free < fixed) throw std::runtime_error("GPU "+std::to_string(d)+" insufficient VRAM");
        p.gpu_experts[d] = std::min(left,(free-fixed)/column);
        p.gpu_bytes[d] = plus(base,times(p.gpu_experts[d],column));
        left -= p.gpu_experts[d];
    }
    p.host_bytes = times(left,column);
    auto s = shape(catalog,budget,left,p.host_arena);
    preflight(budget,p,s);
    return p;
}

namespace {

using Clock = std::chrono::steady_clock;
uint64_t nanos(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

struct Work {
    std::vector<ReadJob> jobs;
    std::vector<CopySpan> spans;

    void add(const Entry& e) {
        // Arena bumps are disjoint by construction; validated permutations
        // preserve that partition. Split each source only at slice/chunk edges.
        size_t pos = 0;
        for (const auto& s : e.slices) {
            if (s.offset != pos || !s.bytes || plus(s.start,s.bytes) > s.arena->size)
                throw std::logic_error("invalid slice coverage");
            pos = plus(pos,s.bytes);
        }
        if (pos != e.tensor.bytes) throw std::logic_error("incomplete tensor");
        auto s = e.slices.begin();
        for (size_t start = 0; start < pos;) {
            size_t bytes = std::min(chunk,pos-start);
            ReadJob j{e.tensor.file.get(),plus(e.tensor.offset,start),bytes,spans.size(),0,0};
            for (size_t src = 0; src < bytes;) {
                const size_t skip = start+src-s->offset;
                const size_t n = std::min(bytes-src,s->bytes-skip);
                const int tier = s->arena->device == host ? 2 : s->arena->device;
                auto dst = s->arena->ptr+s->start+skip;
                j.mask |= 1u<<tier;
                if (spans.size() > j.first && spans.back().tier == tier &&
                    spans.back().dst+spans.back().bytes == dst &&
                    spans.back().src+spans.back().bytes == src)
                    spans.back().bytes += n;
                else
                    spans.push_back({dst,src,n,tier});
                src += n;
                if (skip+n == s->bytes) ++s;
            }
            j.end = spans.size();
            jobs.push_back(j);
            start += bytes;
        }
    }
};

// Exactly one owner for each GPU. On cancellation drain even if event record
// itself failed. An unprovable DMA stop cannot safely unwind pinned storage.
struct Upload {
    hipStream_t stream{};
    std::vector<hipEvent_t> events;
    explicit Upload(unsigned slots) : events(slots) {}
    void init(int device) {
        HY4_HIP(hipSetDevice(device));
        HY4_HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        for (auto& e : events)
            HY4_HIP(hipEventCreateWithFlags(&e,hipEventDisableTiming | hipEventBlockingSync));
    }
    ~Upload() {
        if (stream && hipStreamSynchronize(stream) != hipSuccess) std::terminate();
        for (auto e : events) if (e) (void)hipEventDestroy(e);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

class Pipeline {
    struct Slot {
        const ReadJob* job = nullptr;
        const std::byte* data = nullptr;
        unsigned refs = 0; // one bit per reserved consumer, cleared once
        size_t bytes[3]{};
    };
    const Work& work;
    const Budget& budget;
    Placement& layout;
    const affinity::Set& cores;
    Pinned pool;
    std::vector<Slot> ring;
    std::vector<unsigned> free;
    std::array<std::deque<unsigned>,3> ready;
    unsigned pending[3]{};
    size_t cursor = 0;
    std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr error;

    void cancel() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error) error = std::current_exception();
        changed.notify_all();
    }

    bool reserve(unsigned& id, size_t& job, size_t& remaining) {
        auto start = Clock::now();
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock,[&] {
            if (error || cursor == work.jobs.size()) return true;
            if (free.empty()) return false;
            // Reserve all credits atomically. No reader ever waits for a
            // consumer while holding a slot. Leave a slot for other tiers.
            for (int t = 0; t < 3; ++t)
                if ((work.jobs[cursor].mask & (1u<<t)) && pending[t] >= ring.size()-1)
                    return false;
            return true;
        });
        if (error || cursor == work.jobs.size()) return false;
        layout.load.credit_wait_ns += nanos(start);
        id = free.back();
        free.pop_back();
        job = cursor++;
        Slot& slot = ring[id];
        slot = {};
        slot.job = &work.jobs[job];
        slot.refs = slot.job->mask;
        for (int t = 0; t < 3; ++t) if (slot.refs & (1u<<t)) {
            auto& peak = layout.load.peak_pending[t];
            peak = std::max(peak,++pending[t]);
        }
        remaining = layout.host_arena-layout.load.completed[2];
        if (cursor == work.jobs.size()) changed.notify_all();
        return true;
    }

    void retire(unsigned id, int tier) {
        std::lock_guard<std::mutex> lock(mutex);
        auto& s = ring[id];
        if (!(s.refs & (1u<<tier))) throw std::logic_error("double retirement");
        layout.load.completed[tier] += s.bytes[tier];
        --pending[tier];
        s.refs &= ~(1u<<tier);
        if (!s.refs) free.push_back(id);
        changed.notify_all();
    }

    void copy(unsigned id, int tier, hipStream_t stream = nullptr) {
        auto& s = ring[id];
        for (size_t i = s.job->first; i < s.job->end; ++i) {
            const auto& span = work.spans[i];
            if (span.tier != tier) continue;
            const auto* src = s.data+span.src;
            if (tier == 2) std::memcpy(span.dst,src,span.bytes);
            else if (stream)
                HY4_HIP(hipMemcpyAsync(span.dst,src,span.bytes,hipMemcpyHostToDevice,stream));
            else HY4_HIP(hipMemcpy(span.dst,src,span.bytes,hipMemcpyHostToDevice));
            s.bytes[tier] += span.bytes;
        }
    }

    void reader() {
        unsigned id;
        size_t job, remaining;
        while (reserve(id,job,remaining)) {
            if (job%64 == 0)
                check_ram(plus(remaining,page_tables(remaining)),
                          plus(budget.host_reserve,budget.extra_host_bytes));
            auto& s = ring[id];
            const auto& j = *s.job;
            auto start = Clock::now();
            s.data = j.file->read(j.offset,j.bytes,pool.data()+id*scratch_bytes,scratch_bytes);
            auto elapsed = nanos(start);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (error) return;
                layout.load.read_ns += elapsed;
                layout.load.aligned_read_bytes += align_up(j.offset%page+j.bytes,page);
                if (budget.async_load) {
                    for (int t = 0; t < 3; ++t)
                        if (j.mask & (1u<<t)) ready[t].push_back(id);
                    changed.notify_all();
                    continue;
                }
            }
            for (int t = 0; t < 3; ++t) if (j.mask & (1u<<t)) {
                if (t != 2) HY4_HIP(hipSetDevice(t));
                copy(id,t);
                retire(id,t);
            }
        }
    }

    bool take(int tier, unsigned& id, bool wait) {
        std::unique_lock<std::mutex> lock(mutex);
        auto& q = ready[tier];
        if (wait) changed.wait(lock,[&] {
            return error || !q.empty() || (cursor==work.jobs.size() && !pending[tier]);
        });
        if (error || q.empty()) return false;
        id = q.front();
        q.pop_front();
        return true;
    }

    void scatter() {
        unsigned id;
        while (take(2,id,true)) {
            copy(id,2);
            retire(id,2);
        }
    }

    void upload(int tier) {
        Upload gpu(budget.ring_slots);
        try {
            gpu.init(tier);
            std::deque<unsigned> flying;
            for (;;) {
                unsigned id;
                // Never sleep on an empty input queue with unfinished DMA.
                if (flying.size() < 4 && take(tier,id,flying.empty())) {
                    copy(id,tier,gpu.stream);
                    HY4_HIP(hipEventRecord(gpu.events[id],gpu.stream));
                    flying.push_back(id);
                } else if (!flying.empty()) {
                    id = flying.front();
                    HY4_HIP(hipEventSynchronize(gpu.events[id]));
                    flying.pop_front();
                    retire(id,tier);
                } else break;
            }
        } catch (...) { cancel(); } // publish first error before the stream drain
    }

public:
    Pipeline(const Work& work, const Budget& budget, Placement& p, const affinity::Set& cores)
        : work(work), budget(budget), layout(p), cores(cores),
          pool(times(budget.ring_slots,scratch_bytes)), ring(budget.ring_slots) {
        free.reserve(ring.size());
        for (unsigned i = 0; i < ring.size(); ++i) free.push_back(i);
    }

    void run() {
        auto start = Clock::now();
        std::vector<std::thread> threads;
        auto launch = [&](auto fn) {
            int cpu = cores.worker[threads.size()%cores.count];
            threads.emplace_back([this,cpu,fn] {
                try {
                    affinity::bind(affinity::bit(cpu));
                    fn();
                } catch (...) { cancel(); }
            });
        };
        try {
            if (budget.async_load) {
                for (int d : {0,1}) launch([this,d] { upload(d); });
                for (unsigned i = 0; i < budget.scatter_workers; ++i)
                    launch([this] { scatter(); });
            }
            for (unsigned i = 0; i < budget.readers; ++i)
                launch([this] { reader(); });
        } catch (...) { cancel(); }
        for (auto& t : threads) t.join();
        if (error) std::rethrow_exception(error);
        auto& stats = layout.load;
        stats.pipeline_ns = nanos(start);
        stats.jobs = work.jobs.size();
        stats.spans = work.spans.size();
        if (free.size() != ring.size() || cursor != stats.jobs ||
            stats.completed[0] != layout.gpu_bytes[0] || stats.completed[1] != layout.gpu_bytes[1] ||
            stats.completed[2] != layout.host_bytes) throw std::logic_error("incomplete cold load");
    }
};

} // namespace

#ifndef HY4_LOADER_TEST
size_t available_ram() {
    std::ifstream in("/proc/meminfo");
    std::string name;
    while (in >> name) {
        size_t n;
        if (name == "MemAvailable:" && in >> n) return times(n,KiB);
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("no MemAvailable");
}

GpuInfo gpu_info(int device) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(device));
    char id[64]{}, name[256]{};
    HY4_HIP(hipDeviceGetPCIBusId(id, sizeof id, device));
    HY4_HIP(hipDeviceGetName(name, sizeof name, device));
    size_t free, total;
    HY4_HIP(hipMemGetInfo(&free, &total));
    auto path = std::string("/sys/bus/pci/devices/") + id + "/";
    const auto physical = sys_value(path+"mem_info_vram_total");
    const auto used = sys_value(path+"mem_info_vram_used");
    if (used > physical) throw std::runtime_error("invalid VRAM telemetry: " + path);
    return {name, id, physical, used, free};
}

#endif

Pinned::Pinned(size_t bytes) : ptr_(nullptr), size_(bytes) {
    if (!bytes) throw std::invalid_argument("empty staging buffer");
    HY4_HIP(hipHostMalloc(reinterpret_cast<void**>(&base_),plus(bytes,page-1),hipHostMallocPortable));
    ptr_ = base_ + ((page-uintptr_t(base_)%page)%page);
}

Pinned::~Pinned() { (void)hipHostFree(base_); }

void Pinned::upload(View src, int device, void* dst) const {
    if (src.device != host || !src.data || !dst) throw std::invalid_argument("expected host data");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(device));
    for (size_t i = 0; i < src.bytes; i += size_) {
        const auto n = std::min(size_, src.bytes-i);
        std::memcpy(ptr_, src.data+i, n);
        HY4_HIP(hipMemcpy(static_cast<std::byte*>(dst)+i, ptr_, n, hipMemcpyHostToDevice));
    }
}

struct Model::Impl {
    Placement layout;
    std::map<std::pair<int, std::string>, Arena> arenas;
    std::map<std::string, Entry> entries;

    void load(const Catalog& catalog, const Budget& budget, const affinity::Set& cores) {
        for (const auto& [layer,rank] : budget.expert_rank) {
            std::array<bool,experts> seen{};
            for (int slot : rank) {
                if (slot < 0 || slot >= experts || seen[slot])
                    throw std::invalid_argument("invalid expert order at layer "+std::to_string(layer));
                seen[slot] = true;
            }
        }
        layout = plan_placement(catalog, budget);
        for (const auto& [name, t] : catalog.tensors()) {
            if (t.kind == Kind::engram || excluded(name,budget)) continue;
            auto& e = entries.emplace(name, Entry{t,{}}).first->second;
            const auto& path = t.file->path;
            auto add = [&](int d, size_t offset, size_t bytes) {
                if (!bytes) return;
                auto& arena = arenas[{d, d == host ? "" : path}];
                arena.device = d;
                arena.size = align_up(arena.size,256);
                e.slices.push_back({&arena, arena.size, offset, bytes});
                arena.size = plus(arena.size,bytes);
            };
            if (t.kind == Kind::hot) {
                add(0, 0, t.bytes);
            } else {
                size_t offset = 0;
                for (int d : {0,1}) {
                    const size_t bytes = layout.gpu_experts[d]*(t.bytes/experts);
                    add(d, offset, bytes);
                    offset += bytes;
                }
                add(host, offset, t.bytes-offset);
                if (!budget.expert_rank.empty()) {
                    const std::string prefix = "model.layers.";
                    if (name.rfind(prefix,0) != 0) throw std::invalid_argument("expert key");
                    int layer = std::stoi(name.substr(prefix.size()));
                    permute(e,budget.expert_rank.at(layer));
                }
            }
        }
        const size_t cold = experts-layout.gpu_experts[0]-layout.gpu_experts[1];
        size_t expected = 0, actual = 0;
        const auto sizes = shape(catalog,budget,cold,expected);
        for (auto& [key,arena] : arenas) {
            if (arena.device == host) {
                arena.size = align_up(arena.size,page);
                actual = plus(actual,arena.size);
            }
        }
        if (actual != expected || actual != layout.host_arena)
            throw std::logic_error("host layout changed after planning");
        // Check actual padded allocations before any mmap, hipMalloc or pin.
        preflight(budget,layout,sizes,true);
        for (auto& [key,arena] : arenas) arena.allocate();
        Work work;
        work.jobs.reserve(sizes.jobs);
        work.spans.reserve(sizes.spans());
        for (const auto& entry : entries) work.add(entry.second);
        if (work.jobs.size()!=sizes.jobs || work.spans.size()>sizes.spans())
            throw std::logic_error("loader metadata bound");
        std::sort(work.jobs.begin(),work.jobs.end(),[](const ReadJob& a,const ReadJob& b) {
            if (a.file != b.file) return a.file->path < b.file->path;
            return a.offset < b.offset;
        });
        check_ram(plus(layout.host_arena,layout.staging),
                  plus(budget.host_reserve,budget.extra_host_bytes));
        HY4_HIP(hipSetDevice(0));
        Pipeline(work,budget,layout,cores).run();
        check_ram(budget.extra_host_bytes,budget.host_reserve);
        for (int d : {0,1}) {
            auto g = gpu_info(d);
            if (g.total-g.used < budget.gpu_reserve[d])
                throw std::runtime_error("physical VRAM reserve exhausted on " + g.name);
        }
    }

    ~Impl() {
        int previous;
        const bool saved = hipGetDevice(&previous) == hipSuccess;
        arenas.clear();
        if (saved) (void)hipSetDevice(previous);
    }
};

Model::Model(const Catalog& catalog, Budget budget) : impl_(std::make_unique<Impl>()) {
    auto cores = affinity::startup();
    DeviceGuard guard;
    impl_->load(catalog,budget,cores);
    const char* trace = std::getenv("HY4_LOAD_TRACE");
    if (trace && !std::strcmp(trace,"1")) {
        const auto& p = impl_->layout;
        const auto& s = p.load;
        std::fprintf(stderr,
            "hy4_load async=%d host_charge=%zu staging=%zu slots=%u jobs=%zu spans=%zu "
            "aligned_request=%zu completed=%zu,%zu,%zu peak_pending=%u,%u,%u "
            "read_worker_ms=%.3f credit_wait_worker_ms=%.3f pipeline_ms=%.3f\n",
            int(budget.async_load),p.host_charge,p.staging,budget.ring_slots,s.jobs,s.spans,
            s.aligned_read_bytes,s.completed[0],s.completed[1],s.completed[2],
            s.peak_pending[0],s.peak_pending[1],s.peak_pending[2],
            s.read_ns/1e6,s.credit_wait_ns/1e6,s.pipeline_ns/1e6);
    }
}

Model::~Model() = default;
const Placement& Model::placement() const { return impl_->layout; }

View Model::view(const std::string& name, int id) const {
    const auto& e = impl_->entries.at(name);
    const bool moe = e.tensor.kind == Kind::expert;
    if (moe ? id < 0 || id >= int(experts) : id != -1) throw std::out_of_range("expert ID");
    const size_t bytes = moe ? e.tensor.bytes/experts : e.tensor.bytes;
    const size_t offset = moe ? size_t(id)*bytes : 0;
    for (const auto& s : e.slices) {
        if (offset >= s.offset && offset-s.offset+bytes <= s.bytes)
            return {s.arena->ptr+s.start+(offset-s.offset), bytes, s.arena->device};
    }
    throw std::logic_error("incomplete placement: " + name);
}

Weight Model::weight(const std::string& name, int id) const {
    const auto& t = impl_->entries.at(name).tensor;
    auto values = view(name, id);
    auto scales = t.scale.empty() ? View{nullptr,0,host} : view(t.scale, id);
    return {t.encoding, values, scales};
}

}  // namespace hy4
