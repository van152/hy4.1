#include "expert_morph.hpp"
#ifndef HY4_LOADER_TEST
#include "hip_util.hpp"
#include <sys/mman.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

namespace hy4 {
namespace {

constexpr size_t chunk = reader_chunk;
constexpr size_t scratch_bytes = reader_scratch;

#ifndef HY4_LOADER_TEST
size_t sys_value(const std::string& path) {
    size_t n;
    if (!(std::ifstream(path) >> n)) throw std::runtime_error("cannot read " + path);
    return n;
}
#endif

void check_ram(size_t need, size_t reserve) {
    const size_t available = available_ram();
    if (!ram_fits(available,need,reserve))
        throw std::runtime_error("RAM budget: available " + std::to_string(available/MiB) +
                                 " MiB, need " + std::to_string(need/MiB) + " MiB plus " +
                                 std::to_string(reserve/MiB) + " MiB reserve");
}

bool excluded(const std::string& name, const Budget& budget) {
    if ((budget.first_layer || budget.end_layer != 42) && name.rfind("model.layers.",0) == 0) {
        int i = std::stoi(name.substr(13));
        return i < budget.first_layer || i >= budget.end_layer;
    }
    return (budget.omit_vision && name.rfind("vit.",0) == 0) ||
           (budget.omit_draft && name.rfind("model.dfly_layers.",0) == 0);
}

void read_map(const std::string& path, Placement& p, int first, int end) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open expert map: " + path);
    std::string line;
    for (int l = 0; l < moe_layers; ++l) {
        auto bad = [&] {
            return std::invalid_argument("invalid expert map " + path + " at layer " +
                                         std::to_string(l+1));
        };
        if (!std::getline(in, line)) throw bad();
        std::istringstream row(line);
        int a, b;
        if (!(row >> a >> b) || a < 0 || a > experts || b < 0 || b > experts-a) throw bad();
        auto& owner = p.owner[l];
        owner.fill(host);
        for (int j = 0; j < a+b; ++j) {
            int id;
            if (!(row >> id) || id < 0 || id >= experts || owner[id] != host) throw bad();
            owner[id] = j < a ? 0 : 1;
        }
        if (!(row >> std::ws).eof()) throw bad();
        if (l+1 < first || l+1 >= end) { owner.fill(host); continue; }
        p.gpu_slots[0] += a;
        p.gpu_slots[1] += b;
    }
    if (std::getline(in, line) || !in.eof()) throw std::invalid_argument("extra expert map data");
}

}  // namespace

Placement plan_placement(const Catalog& catalog, const Budget& budget) {
    if (budget.readers == 0 || budget.readers > 32) throw std::invalid_argument("reader count");
    if (budget.first_layer < 0 || budget.first_layer >= budget.end_layer || budget.end_layer > 42)
        throw std::invalid_argument("layer interval");
    const bool split = budget.topology == Topology::B25;
    if (split && (budget.first_layer != 0 || budget.end_layer != 42))
        throw std::invalid_argument("B25 requires a full target session");
    if (split && (budget.slot_cap[0] == SIZE_MAX || budget.slot_cap[1] == SIZE_MAX))
        throw std::invalid_argument("B25 requires per-device layout caps");
    std::array<size_t,2> hot{};
    size_t moe = 0;
    Placement p;
    p.topology = budget.topology;
    for (auto& [name, t] : catalog.tensors()) {
        if (excluded(name,budget)) continue;
        switch (t.kind) {
        case Kind::hot: hot[hot_device(p.topology,name)] += t.bytes; break;
        case Kind::expert: moe += t.bytes; break;
        case Kind::engram: p.ssd_bytes += t.bytes; break;
        }
    }
    // Catalog validates identical gate/up, down and paired scales at every layer.
    const int first = std::max(1,budget.first_layer), end = budget.end_layer;
    const size_t active = end-first, count = active*experts;
    constexpr size_t slot = expert_bytes;
    if (moe != count*slot) throw std::runtime_error("unexpected expert payload");
    const bool ordered = !budget.expert_order.empty();
    check_policy(budget);
    std::array<size_t,2> room{};
    for (int d : {0,1}) {
        const auto info = gpu_info(d);
        room[d] = expert_room(budget,d,hot[d],info.total,info.used,info.hip_free);
    }
    if (!budget.expert_profile.empty()) {
        plan_profile(p,budget,room);
    } else if (ordered) {
        std::ifstream order(budget.expert_order);
        if (!order) throw std::runtime_error("cannot open expert order: "+budget.expert_order);
        if (split) plan_split(&order,p,budget,room);
        else plan_hot(order,p,budget,room);
    } else if (!budget.expert_map.empty()) {
        read_map(budget.expert_map,p,first,end);
    } else if (split) {
        plan_split(nullptr,p,budget,room);
    } else if (active) {
        size_t left = count;
        for (int d : {0,1}) {
            p.gpu_experts[d] = std::min(budget.expert_limit[d],std::min(left,room[d]/slot)/active);
            p.gpu_slots[d] = p.gpu_experts[d]*active;
            left -= p.gpu_slots[d];
        }
        for (int l = first; l < end; ++l) {
            auto& row = p.owner[l-1];
            auto it = std::fill_n(row.begin(),p.gpu_experts[0],0);
            it = std::fill_n(it,p.gpu_experts[1],1);
            std::fill(it,row.end(),host);
            if (!budget.expert_rank.empty()) {
                const auto physical = row;
                const auto& rank = budget.expert_rank.at(l);
                for (int id = 0; id < experts; ++id) row[id] = physical.at(rank[id]);
            }
        }
    }
    if (split) check_split(p);
    check_slots(p,room,count);
    for (int d : {0,1}) p.gpu_bytes[d] = hot[d]+p.gpu_slots[d]*slot;
    p.host_bytes = (count-p.gpu_slots[0]-p.gpu_slots[1])*slot;
    const size_t need = p.host_bytes + staging_bytes(budget);
    if (!ram_fits(ram_limit(budget),need,budget.host_reserve))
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
    size_t part = 0;
};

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

#ifndef HY4_LOADER_TEST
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
#endif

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
    Budget profile_budget;
    PartBytes sizes{};
    std::vector<Panel> panels;
    bool poisoned = false;

    void index_panels(const Budget& budget) {
        profile_budget = budget;
        panels.resize(moe_layers*experts);
        // Sorted tensor names give the same four parts in each layer.
        // Build from final slices only once, after all arenas are stable.
        std::array<size_t,moe_layers> parts{};
        for (auto& [name,e] : entries) {
            if (e.tensor.kind != Kind::expert) continue;
            int l = e.tensor.expert_layer-1;
            size_t stride = e.tensor.bytes/experts;
            e.part = parts.at(l)++;
            auto& bytes = sizes.at(e.part);
            if (bytes && bytes != stride) throw std::logic_error("expert shape: "+name);
            bytes = stride;
            for (const auto& s : e.slices)
                for (size_t i = 0; i < s.bytes; i += stride)
                    panels.at(l*experts+(s.offset+i)/stride)[e.part] = s.arena->ptr+s.start+i;
        }
        for (int l = std::max(1,budget.first_layer); l < budget.end_layer; ++l)
            if (parts[l-1] != sizes.size()) throw std::logic_error("incomplete expert panel");
    }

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
        std::array<size_t,3> payload{}; // host, GPU0, GPU1 (before arena alignment)
        for (const auto& [name, t] : catalog.tensors()) {
            if (t.kind == Kind::engram || excluded(name,budget)) continue;
            auto& e = entries.emplace(name, Entry{t,{}}).first->second;
            auto add = [&](int d, size_t offset, size_t bytes) {
                if (!bytes) return;
                auto& arena = arenas[{d, d == host ? "" : e.tensor.file->path}];
                arena.device = d;
                arena.size = (arena.size+255) & ~size_t(255);
                e.slices.push_back({&arena, arena.size, offset, bytes});
                arena.size += bytes;
                payload[d+1] += bytes;
            };
            if (t.kind == Kind::hot) {
                add(hot_device(layout.topology,name),0,t.bytes);
            } else {
                // Walk checkpoint order, not heat order: coalesce adjacent IDs on
                // the same tier and stream directly to their sole final arena.
                const auto& row = layout.owner.at(t.expert_layer-1);
                const size_t stride = t.bytes/experts;
                for (int first = 0; first < experts;) {
                    int last = first+1;
                    while (last < experts && row[last] == row[first]) ++last;
                    add(row[first], first*stride, (last-first)*stride);
                    first = last;
                }
            }
        }
        if (payload != std::array{layout.host_bytes, layout.gpu_bytes[0], layout.gpu_bytes[1]})
            throw std::logic_error("resident slices do not match the planned payload");
        for (auto& [key, arena] : arenas) arena.allocate();
        check_ram(layout.host_bytes + staging_bytes(budget), budget.host_reserve);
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
        if (!layout.expert_profile.empty()) index_panels(budget);
        check_ram(0, budget.host_reserve);
        for (int d : {0,1}) {
            auto g = gpu_info(d);
            if (std::min(g.total-g.used,g.hip_free) < budget.gpu_reserve[d])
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

Model::Model(const Catalog& catalog, Budget budget)
    : profiled_(!budget.expert_profile.empty()), impl_(std::make_unique<Impl>()) {
    DeviceGuard guard;
    impl_->load(catalog, budget);
}

Model::~Model() = default;
const Placement& Model::placement() const {
    if (impl_->poisoned) throw ProfileFatal();
    return impl_->layout;
}

MorphResult Model::morph(const std::string& name, const std::function<void()>& rebind) {
    auto& m = *impl_;
    auto& live = m.layout;
    if (m.poisoned) throw ProfileFatal();
    if (live.expert_profile.empty()) throw std::invalid_argument("start with --profile first");
    if (name == live.expert_profile) return {live.profile_epoch,{}};
    auto b = m.profile_budget;
    b.expert_profile = name;
    // No reallocation and no second spend of the Q8 credit. Re-plan with
    // exactly the already resident slots, not today's transient free memory.
    b.kv_credit = 0;
    b.base_slots = live.gpu_slots;
    check_ram(morph_workspace,b.host_reserve);
    if (!ram_fits(ram_limit(b),live.host_bytes+morph_workspace,b.host_reserve))
        throw std::runtime_error("profile RAM cap");
    Placement desired;
    plan_profile(desired,b,{live.gpu_slots[0]*expert_bytes,live.gpu_slots[1]*expert_bytes});
    auto pairs = profile_delta(live,desired);
    DeviceGuard guard;
    auto drain = [] {
        for (int d : {0,1}) {
            HY4_HIP(hipSetDevice(d));
            HY4_HIP(hipDeviceSynchronize());
        }
    };
    try { drain(); }
    catch (...) {
        m.poisoned = true;
        throw ProfileFatal();
    }
    Pinned stage(2*expert_bytes);
    check_ram(0,b.host_reserve);
    auto read = [](int d, void* dst, const void* src, size_t n) {
        HY4_HIP(hipSetDevice(d));
        HY4_HIP(hipMemcpy(dst,src,n,hipMemcpyDeviceToHost));
    };
    auto write = [](int d, void* dst, const void* src, size_t n) {
        HY4_HIP(hipSetDevice(d));
        HY4_HIP(hipMemcpy(dst,src,n,hipMemcpyHostToDevice));
    };
    try {
        return exchange_profile(live,m.panels,m.sizes,pairs,name,stage.data(),stage.size(),
                                read,write,[&] { rebind(); drain(); });
    } catch (const ProfileFatal&) {
        m.poisoned = true;
        throw;
    } catch (...) {
        // Even a recoverable partial DMA must have retired before the
        // scratch is freed or the old epoch can accept a new request.
        try { drain(); }
        catch (...) {
            m.poisoned = true;
            throw ProfileFatal();
        }
        throw;
    }
}

View Model::view(const std::string& name, int id) const {
    const auto& e = impl_->entries.at(name);
    const bool moe = e.tensor.kind == Kind::expert;
    if (moe ? id < 0 || id >= int(experts) : id != -1) throw std::out_of_range("expert ID");
    const size_t bytes = moe ? e.tensor.bytes/experts : e.tensor.bytes;
    if (impl_->poisoned) throw ProfileFatal();
    if (moe && !impl_->panels.empty()) {
        int l = e.tensor.expert_layer-1;
        auto ptr = impl_->panels.at(l*experts+id)[e.part];
        if (!ptr) throw std::logic_error("incomplete panel: "+name);
        return {ptr,bytes,impl_->layout.owner[l][id]};
    }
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
