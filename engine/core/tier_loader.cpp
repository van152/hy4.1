#include "tier_loader.hpp"
#include "hip_util.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sys/mman.h>
#include <thread>

namespace hy4 {
namespace {

constexpr size_t chunk = 4*MiB;
constexpr size_t scratch_bytes = chunk+page;

size_t sys_value(const std::string& path) {
    size_t n;
    if (!(std::ifstream(path) >> n)) throw std::runtime_error("cannot read " + path);
    return n;
}

void check_ram(size_t need, size_t reserve) {
    const size_t available = available_ram();
    if (available < reserve || available-reserve < need)
        throw std::runtime_error("RAM budget: available " + std::to_string(available/MiB) +
                                 " MiB, need " + std::to_string(need/MiB) + " MiB plus " +
                                 std::to_string(reserve/MiB) + " MiB reserve");
}

bool excluded(const std::string& name, const Budget& budget) {
    return (budget.omit_vision && name.rfind("vit.",0) == 0) ||
           (budget.omit_draft && name.rfind("model.dfly_layers.",0) == 0);
}

}  // namespace

Placement plan_placement(const Catalog& catalog, const Budget& budget) {
    if (budget.readers == 0 || budget.readers > 32) throw std::invalid_argument("reader count");
    size_t hot = 0, moe = 0;
    Placement p;
    for (auto& [name, t] : catalog.tensors()) {
        if (excluded(name,budget)) continue;
        switch (t.kind) {
        case Kind::hot: hot += t.bytes; break;
        case Kind::expert: moe += t.bytes; break;
        case Kind::engram: p.ssd_bytes += t.bytes; break;
        }
    }
    // A column is the same expert ID in all 41 layers (packed + scales).
    // Keep both projections local to that expert and never split a row.
    const size_t column = moe / experts;
    size_t left = experts;
    for (int d : {0,1}) {
        const auto info = gpu_info(d);
        const size_t free = std::min(info.hip_free, info.total-info.used);
        const size_t base = d == 0 ? hot : 0;
        // HIP granularity, contexts, DMA queues and display usage aren't payload.
        const size_t overhead = budget.gpu_overhead;
        if (free < budget.gpu_reserve[d] || free-budget.gpu_reserve[d] < base ||
            free-budget.gpu_reserve[d]-base < overhead)
            throw std::runtime_error("GPU " + std::to_string(d) + " insufficient VRAM");
        p.gpu_experts[d] = std::min(left, (free-budget.gpu_reserve[d]-base-overhead)/column);
        p.gpu_bytes[d] = base + p.gpu_experts[d]*column;
        left -= p.gpu_experts[d];
    }
    p.host_bytes = left*column;
    const size_t need = p.host_bytes + budget.readers*scratch_bytes;
    if (budget.host_limit < budget.host_reserve || need > budget.host_limit-budget.host_reserve)
        throw std::runtime_error("RAM cap exceeded; reduce context or workspace");
    check_ram(need, budget.host_reserve);
    return p;
}

namespace {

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

struct Job {
    const Shard* file;
    size_t offset, bytes;
    const Slice* first;
    size_t skip;
};

void stream(const std::vector<Job>& work, const Budget& budget) {
    std::atomic<size_t> cursor{0};
    std::atomic<bool> stop{false};
    std::exception_ptr error;
    std::mutex lock;
    auto reader = [&] {
        try {
            HY4_HIP(hipSetDevice(0));
            Pinned stage(scratch_bytes);
            int current = 0;
            while (!stop.load()) {
                const size_t i = cursor.fetch_add(1);
                if (i >= work.size()) break;
                if (i % 64 == 0) check_ram(0, budget.host_reserve);
                const auto& job = work[i];
                const auto* src = job.file->read(job.offset, job.bytes, stage.data(), stage.size());
                auto s = job.first;
                size_t skip = job.skip;
                for (size_t left = job.bytes; left; ++s) {
                    size_t bytes = std::min(left,s->bytes-skip);
                    auto dst = s->arena->ptr+s->start+skip;
                    int device = s->arena->device;
                    if (device == host) {
                        std::memcpy(dst, src, bytes);
                    } else {
                        if (current != device) {
                            HY4_HIP(hipSetDevice(device));
                            current = device;
                        }
                        HY4_HIP(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
                    }
                    src += bytes;
                    left -= bytes;
                    skip = 0;
                }
            }
        } catch (...) {
            stop.store(true);
            std::lock_guard<std::mutex> guard(lock);
            if (!error) error = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    try {
        for (unsigned i = 1; i < budget.readers; ++i) pool.emplace_back(reader);
    } catch (...) {
        stop.store(true);
        for (auto& t : pool) t.join();
        throw;
    }
    reader();
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace

size_t available_ram() {
    std::ifstream in("/proc/meminfo");
    std::string name;
    while (in >> name) {
        size_t n;
        if (name == "MemAvailable:" && in >> n) return n*KiB;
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

Pinned::Pinned(size_t bytes) : ptr_(nullptr), size_(bytes) {
    if (!bytes) throw std::invalid_argument("empty staging buffer");
    HY4_HIP(hipHostMalloc(reinterpret_cast<void**>(&ptr_), bytes, hipHostMallocPortable));
}

Pinned::~Pinned() { (void)hipHostFree(ptr_); }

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

    void load(const Catalog& catalog, Budget budget) {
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
            auto add = [&](int d, size_t offset, size_t bytes) {
                if (!bytes) return;
                auto& arena = arenas[{d, d == host ? "" : t.file->path}];
                arena.device = d;
                arena.size = (arena.size+255) & ~size_t(255);
                e.slices.push_back({&arena, arena.size, offset, bytes});
                arena.size += bytes;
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
        for (auto& [key, arena] : arenas) arena.allocate();
        check_ram(layout.host_bytes + budget.readers*scratch_bytes, budget.host_reserve);
        std::vector<Job> work;
        for (const auto& [name, e] : entries) {
            // Read contiguous chunks even when a scale tensor scatters to
            // hundreds of slots. Never issue a separate direct read per scale.
            auto s = e.slices.data();
            for (size_t i = 0; i < e.tensor.bytes; i += chunk) {
                while (i >= s->offset+s->bytes) ++s;
                work.push_back({e.tensor.file.get(),e.tensor.offset+i,
                                std::min(chunk,e.tensor.bytes-i),s,i-s->offset});
            }
        }
        std::sort(work.begin(), work.end(), [](const Job& a, const Job& b) {
            if (a.file != b.file) return a.file->path < b.file->path;
            return a.offset < b.offset;
        });
        stream(work, budget);
        check_ram(0, budget.host_reserve);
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
    DeviceGuard guard;
    impl_->load(catalog, budget);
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
