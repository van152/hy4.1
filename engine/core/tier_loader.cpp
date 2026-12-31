#include "expert_morph.hpp"
#include "bf16_pack.hpp"
#include "../kernels/mla_tile.hpp"
#include "mixedbit_cache.hpp"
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
#include <sstream>
#include <thread>

namespace hy4 {
namespace {

static_assert(sizeof(size_t) == 8, "64-bit address space required");
constexpr size_t chunk = reader_chunk;
constexpr size_t scratch_bytes = reader_scratch;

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

size_t page_tables(size_t bytes) {
    // Base pages even when THP is requested. Include upper levels.
    size_t total = 0;
    for (int i = 0; i < 4; ++i) {
        bytes = times(plus(1,bytes/(page*512)),page);
        total = plus(total,bytes);
    }
    return total;
}

// Never infer FP6 compressibility from dimensions: the router, indexer,
// DFly, iHC, Engram, q_b and layer zero retain their checkpoint bytes.
bool use_fp6(const Budget& b, const std::string& name, const Tensor& t) {
    if (!b.pack_fp6 || t.kind != Kind::hot || name.compare(0,13,"model.layers.") ||
        name.compare(13,2,"0.") == 0) return false;
    auto path = std::string_view(name).substr(name.find('.',13)+1);
    if (path != "self_attn.linear_gate.weight" && path != "self_attn.o_proj.weight")
        return false;
    if (t.shape.size() != 2 || t.shape[0]%256 || t.shape[1]%1024 ||
        t.shape[0] > 16384 || t.shape[1] > 16384 ||
        t.dtype != DType::F8_E4M3 || t.encoding != Encoding::fp8_block128 ||
        t.bytes != t.shape[0]*t.shape[1])
        throw std::invalid_argument("invalid FP6 source: "+name);
    return true;
}

enum class Pack { raw, fp6, z0, mla };

struct Run {
    int device;
    size_t offset, bytes;
    Pack pack = Pack::raw;
};

// Plan the actual device size and retain the encoding for the upload.
// Only Z0 needs a second copy span for exceptions.
Run hot_run(const Budget& b, const std::string& name, const Tensor& t) {
    int d = storage_device(b,name);
    if (use_fp6(b,name,t)) return {d,0,t.bytes/128*fp6_bytes,Pack::fp6};
    if (b.tile_mla && name.rfind("model.layers.",0) == 0 &&
        std::string_view(name).substr(name.find('.',13)) == ".self_attn.kv_b_proj.weight") {
        if (d != 0 || b.pack_bf16 || t.dtype != DType::BF16 || t.encoding != Encoding::plain ||
            t.shape.size() != 2 || (t.shape[0] != 448*32 && t.shape[0] != 448*64) ||
            t.shape[1] != 512 || t.bytes != t.shape[0]*512*2)
            throw std::invalid_argument("invalid tiled MLA projection: "+name);
        return {d,0,t.bytes,Pack::mla};
    }
    if (!b.pack_bf16 || b.topology != Topology::A0 || t.dtype != DType::BF16 || t.encoding != Encoding::plain ||
        t.shape.size() != 2 || name.rfind("model.layers.",0) != 0) return {d,0,t.bytes};
    auto suffix = std::string_view(name).substr(name.find('.',13));
    const bool shared = suffix == ".mlp.shared_experts.gate_proj.weight" ||
                        suffix == ".mlp.shared_experts.up_proj.weight" ||
                        suffix == ".mlp.shared_experts.down_proj.weight";
    if (!shared && suffix != ".mlp.routed_expert_up_proj.weight" &&
        suffix != ".self_attn.kv_b_proj.weight") return {d,0,t.bytes};
    // The first shared layers have a second population of very small weights.
    const size_t tail = t.bytes/(shared && std::stoi(name.substr(13)) <= 4 ? 16 : 128);
    return {d,0,t.bytes*3/4+tail,Pack::z0};
}

struct Shape {
    size_t jobs = 0, slices = 0, tensors = 0, tails = 0;
    size_t spans() const { return plus(plus(jobs,slices),tails); }
};

// Dry run and materialization must agree even for discontiguous hot sets.
// Walk in checkpoint order: only adjacent IDs with one owner share a slice.
template<class Visit>
Shape shape(const Catalog& catalog, const Budget& b, const Placement& p,
            size_t& arena, Visit visit) {
    Shape s;
    arena = 0;
    std::array<size_t,3> payload{}; // host, GPU0, GPU1
    const bool mixed = p.cold_format == ColdFormat::mixedbit;
    if (mixed) {
        // Dense host arena in (layer, logical ID) order, no W4 shadow.
        for (int l = std::max(1,b.first_layer); l < b.end_layer; ++l) {
            const auto& row = p.owner[l-1];
            s.jobs += std::count(row.begin(),row.end(),host);
        }
        arena = payload[0] = times(s.jobs,cold::example_bytes);
    }
    std::vector<Run> runs;
    runs.reserve(experts);
    for (const auto& [name,t] : catalog.tensors()) {
        if (t.kind == Kind::engram || excluded(name,b)) continue;
        if (!t.file || !t.bytes || plus(t.offset,t.bytes) > t.file->size())
            throw std::invalid_argument("invalid resident range");
        s.tensors = plus(s.tensors,1);
        const bool sparse = mixed && t.kind == Kind::expert;
        if (!sparse) s.jobs = plus(s.jobs,1+(t.bytes-1)/chunk);
        runs.clear();
        if (t.kind == Kind::hot) {
            runs.push_back(hot_run(b,name,t));
            if (runs.back().pack == Pack::z0) s.tails += 1+(t.bytes-1)/chunk;
        } else {
            const auto& row = p.owner.at(t.expert_layer-1);
            const size_t stride = t.bytes/experts;
            for (int first = 0; first < experts;) {
                int last = first+1;
                while (last < experts && row[last] == row[first]) ++last;
                if (!sparse || row[first] != host) {
                    runs.push_back({row[first],first*stride,(last-first)*stride});
                    if (sparse) s.jobs = plus(s.jobs,1+(runs.back().bytes-1)/chunk);
                }
                first = last;
            }
        }
        for (const auto& r : runs) {
            if (r.device == host) arena = plus(align_up(arena,256),r.bytes);
            auto& bytes = payload.at(r.device+1);
            bytes = plus(bytes,r.bytes);
        }
        s.slices = plus(s.slices,runs.size());
        visit(name,t,runs);
    }
    if (payload != std::array{p.host_bytes,p.gpu_bytes[0],p.gpu_bytes[1]})
        throw std::logic_error("resident slices do not match the planned payload");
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

    bool allocate(int advice = MADV_HUGEPAGE) {
        if (device == host) {
            void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            ptr = static_cast<std::byte*>(p);
            return madvise(ptr,size,advice) == 0;
        }
        HY4_HIP(hipSetDevice(device));
        HY4_HIP(hipMalloc(reinterpret_cast<void**>(&ptr),size));
        return true;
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
    bool fp6 = false;
};

struct CopySpan {
    std::byte* dst;
    size_t src, bytes;
    int tier; // GPUs 0/1, RAM 2
    const Entry* packed = nullptr;
};
struct ReadJob {
    const Shard* file;
    size_t offset, bytes, first, end;
    unsigned mask;
    size_t tail = 0, start = 0;
    bool kv = false, tile_mla = false;
};
// Sidecar index and identities plus independent decode and bulk view tables.
size_t mixed_metadata(const Budget& b) {
    return b.cold_format == ColdFormat::mixedbit ?
        mixedbit::records*(sizeof(const uint8_t*)+2*sizeof(cold::View))+
        moe_layers*sizeof(mixedbit::Stamp) : 0;
}

void preflight(const Budget& b, Placement& p, const Shape& s, bool entries_built = false) {
    // One contiguous allocation; page-align the interior for O_DIRECT.
    p.staging = align_up(plus(times(b.ring_slots,scratch_bytes),page-1),page);
    const size_t workers = b.readers+(b.async_load ? 2+b.scatter_workers : 0);
    // Bound vector capacities explicitly below. Allow 4 KiB per catalog entry
    // for map nodes, names and copied shapes, plus queue/event/driver slack.
    // The load ring is gone before indexing or swapping panels. Keep its
    // actual pin size in staging, and charge the larger phase, not both.
    size_t workspace = loader_workspace(b,p.staging);
    size_t charge = plus(p.host_arena,workspace);
    charge = plus(charge,mixed_metadata(b));
    charge = plus(charge,page_tables(charge));
    charge = plus(charge,times(workers,stack_budget()));
    const size_t entry_bytes = plus(times(s.tensors,4096),times(s.slices,sizeof(Slice)));
    charge = plus(charge,entry_bytes);
    charge = plus(charge,times(s.jobs,sizeof(ReadJob)));
    charge = plus(charge,times(s.spans(),sizeof(CopySpan)));
    charge = plus(charge,16*MiB);
    charge = plus(charge,b.extra_host_bytes);
    const size_t limit = ram_limit(b);
    if (b.host_reserve > limit || charge > limit-b.host_reserve)
        throw std::runtime_error("RAM budget: "+std::to_string(charge/MiB)+" MiB plus "+
                                 std::to_string(b.host_reserve/MiB)+" MiB reserve exceeds "+
                                 std::to_string(limit/MiB)+" MiB cap");
    p.host_charge = charge+b.host_reserve;
    check_ram(entries_built ? charge-entry_bytes : charge,b.host_reserve);
}

} // namespace

Placement plan_placement(const Catalog& catalog, const Budget& budget) {
    if (!budget.readers || budget.readers > 32 || budget.ring_slots < 2 ||
        budget.ring_slots > 64 || !budget.scatter_workers || budget.scatter_workers > 8)
        throw std::invalid_argument("loader concurrency");
    if (budget.first_layer < 0 || budget.first_layer >= budget.end_layer || budget.end_layer > 42)
        throw std::invalid_argument("layer interval");
    for (const auto& [layer,rank] : budget.expert_rank) {
        std::array<bool,experts> seen{};
        for (int slot : rank) {
            if (slot < 0 || slot >= experts || seen[slot])
                throw std::invalid_argument("invalid expert order at layer "+std::to_string(layer));
            seen[slot] = true;
        }
    }
    const int first = std::max(1,budget.first_layer), end = budget.end_layer;
    const size_t active = end-first, count = active*experts;
    const bool split = budget.topology == Topology::B25;
    if (split && (budget.first_layer != 0 || budget.end_layer != 42))
        throw std::invalid_argument("B25 requires a full target session");
    if (split && (budget.slot_cap[0] == SIZE_MAX || budget.slot_cap[1] == SIZE_MAX))
        throw std::invalid_argument("B25 requires per-device layout caps");
    std::array<size_t,2> hot{};
    std::array<size_t,moe_layers> widths{};
    Placement p;
    p.topology = budget.topology;
    p.cold_format = budget.cold_format;
    const bool mixed = p.cold_format == ColdFormat::mixedbit;
    const bool compact = p.cold_format == ColdFormat::gguf_q;
    if (!mixed && !compact && p.cold_format != ColdFormat::w4)
        throw std::invalid_argument("invalid cold format");
    if (compact != catalog.compact_experts()) throw std::invalid_argument("expert format/catalog mismatch");
    if (compact && split) throw std::invalid_argument("compact experts require A0");
    for (auto& row : p.owner) row.fill(host);
    for (const auto& [name,t] : catalog.tensors()) {
        if (excluded(name,budget)) continue;
        switch (t.kind) {
        case Kind::hot: {
            auto run = hot_run(budget,name,t);
            auto& bytes = run.device == host ? p.host_bytes : hot.at(run.device);
            bytes = plus(bytes,run.bytes);
            if (run.pack == Pack::fp6) p.fp6_savings += t.bytes-run.bytes;
            if (run.pack == Pack::z0) p.z0_savings += t.bytes-run.bytes;
            break;
        }
        case Kind::expert: {
            if (t.expert_layer < first || t.expert_layer >= end || t.bytes%experts)
                throw std::invalid_argument("invalid expert layer or stride");
            auto& width = widths[t.expert_layer-1];
            width = plus(width,t.bytes/experts);
            break;
        }
        case Kind::engram: p.ssd_bytes = plus(p.ssd_bytes,t.bytes); break;
        }
    }
    // Catalog validates packed and scale geometry. W4 stays uniform; the
    // native compact path keeps per-layer widths from Q2_K/Q3_K/IQ4_XS/Q4_K.
    const size_t slot = active ? widths[first-1] : expert_bytes;
    if (!compact) {
        for (int l = first; l < end; ++l)
            if (!slot || widths[l-1] != slot) throw std::runtime_error("unexpected expert payload");
        if ((mixed || split) && slot != expert_bytes) throw std::runtime_error("unexpected expert stride");
    } else {
        for (int l = first; l < end; ++l)
            if (!widths[l-1]) throw std::runtime_error("missing compact expert payload");
    }
    const bool ordered = !budget.expert_order.empty();
    check_policy(budget);
    std::array<size_t,2> room{};
    for (int d : {0,1}) {
        const auto info = gpu_info(d);
        size_t transient = !d && p.fp6_savings ? chunk : 0;
        room[d] = compact
            ? expert_room_bytes(budget,d,hot[d]+transient,info.total,info.used,info.hip_free)
            : expert_room(budget,d,hot[d]+transient,info.total,info.used,info.hip_free);
    }
    if (compact) {
        if (!budget.expert_profile.empty()) {
            plan_profile_variable(p,budget,room,widths);
        } else if (ordered) {
            std::ifstream order(budget.expert_order);
            if (!order) throw std::runtime_error("cannot open expert order: "+budget.expert_order);
            plan_hot_variable(order,p,budget,room,widths);
        } else if (!budget.expert_map.empty()) {
            read_map(budget.expert_map,p,first,end);
            check_slots_variable(p,budget,room,widths,first,end);
        } else if (active) {
            plan_stripe_variable(p,budget,room,widths);
        }
    } else if (!budget.expert_profile.empty()) {
        if (slot != expert_bytes) throw std::runtime_error("unexpected profile expert stride");
        plan_profile(p,budget,room);
    } else if (ordered) {
        std::ifstream order(budget.expert_order);
        if (!order) throw std::runtime_error("cannot open expert order: "+budget.expert_order);
        if (split) plan_split(&order,p,budget,room);
        else plan_hot(order,p,budget,room,slot);
    } else if (!budget.expert_map.empty()) {
        read_map(budget.expert_map,p,first,end);
    } else if (split) {
        plan_split(nullptr,p,budget,room);
    } else if (active) {
        size_t left = count;
        for (int d : {0,1}) {
            size_t slots = std::min({left,room[d]/slot,
                                     active*std::min<size_t>(experts,budget.expert_limit[d])});
            p.gpu_experts[d] = slots/active;
            p.gpu_slots[d] = budget.partial_stripes ? slots : p.gpu_experts[d]*active;
            left -= p.gpu_slots[d];
        }
        for (int l = first; l < end; ++l) {
            auto& row = p.owner[l-1];
            // Continue the same rank-major stripe across the device cut.
            // A partial final column never costs more than one slot/layer.
            size_t index = l-first;
            auto prefix = [&](size_t n) { return n/active + (index < n%active); };
            auto it = std::fill_n(row.begin(),prefix(p.gpu_slots[0]),0);
            it = std::fill_n(it,prefix(p.gpu_slots[0]+p.gpu_slots[1])-prefix(p.gpu_slots[0]),1);
            std::fill(it,row.end(),host);
            if (!budget.expert_rank.empty()) {
                const auto physical = row;
                const auto& rank = budget.expert_rank.at(l);
                for (int id = 0; id < experts; ++id) row[id] = physical.at(rank[id]);
            }
        }
    }
    if (compact) {
        for (int d : {0,1})
            p.gpu_bytes[d] = plus(hot[d],placement_expert_bytes(p,widths,first,end,d));
        p.host_bytes = plus(p.host_bytes,placement_expert_bytes(p,widths,first,end,host));
    } else {
        if (split) check_split(p);
        check_slots(p,room,count,slot);
        for (int d : {0,1}) p.gpu_bytes[d] = plus(hot[d],times(p.gpu_slots[d],slot));
        p.host_bytes = plus(p.host_bytes,times(count-p.gpu_slots[0]-p.gpu_slots[1],
                                                mixed ? cold::example_bytes : slot));
    }
    auto s = shape(catalog,budget,p,p.host_arena,[](const auto&...) {});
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

    std::unique_ptr<Shard> cache;
    std::vector<mixedbit::Stamp> stamps;

    void open_cache(const Budget& b) {
        static_assert(mixedbit::stride <= chunk);
        if (b.cold_cache.empty()) throw std::invalid_argument("mixedbit requires HY4_COLD_CACHE");
        cache = std::make_unique<Shard>(b.cold_cache);
        if (cache->size() != mixedbit::file_bytes)
            throw std::runtime_error("wrong mixedbit cache length");
    }

    void panels(const Catalog& catalog, const Budget& b, const Placement& p,
                std::byte* dst, std::vector<const uint8_t*>& index) {
        stamps.resize(moe_layers);
        index.resize(mixedbit::records);
        size_t used = 0;
        for (int l = std::max(1,b.first_layer); l < b.end_layer; ++l) {
            stamps[l-1] = mixedbit::stamp(mixedbit::sources(catalog,l));
            for (int id = 0; id < experts; ++id) {
                if (p.owner[l-1][id] != host) continue;
                const auto i = mixedbit::index(l,id);
                index[i] = reinterpret_cast<const uint8_t*>(dst+used);
                jobs.push_back({cache.get(),i*mixedbit::stride,mixedbit::stride,
                                spans.size(),spans.size()+1,1u<<2});
                spans.push_back({dst+used,0,cold::example_bytes,2});
                used += cold::example_bytes;
            }
        }
        if (used != p.host_bytes) throw std::logic_error("incomplete mixedbit arena");
    }

    void add(const Entry& e, bool mixed) {
        if (e.fp6) {
            const auto& s = e.slices.at(0);
            if (e.slices.size() != 1 || s.arena->device != 0 ||
                s.bytes != e.tensor.bytes/128*fp6_bytes || s.start+s.bytes > s.arena->size)
                throw std::logic_error("invalid packed slice");
            for (size_t i = 0; i < e.tensor.bytes; i += chunk) {
                size_t n = std::min(chunk,e.tensor.bytes-i);
                jobs.push_back({e.tensor.file.get(),e.tensor.offset+i,n,spans.size(),spans.size()+1,1});
                spans.push_back({s.arena->ptr+s.start,0,n,0,&e});
            }
            return;
        }
        if (e.tensor.encoding == Encoding::bf16_z0) {
            const auto& s = e.slices.at(0);
            auto dst = s.arena->ptr+s.start;
            const size_t bytes = e.tensor.bytes, main = bytes*3/4;
            const size_t divisor = bytes/(s.bytes-main);
            for (size_t i = 0; i < bytes; i += chunk) {
                size_t n = std::min(chunk,bytes-i), tail = main+i/divisor;
                jobs.push_back({e.tensor.file.get(),e.tensor.offset+i,n,spans.size(),
                                spans.size()+2,1u,tail,i,e.tensor.shape[1] == 512});
                spans.push_back({dst+i*3/4,0,n*3/4,0});
                spans.push_back({dst+tail,n*3/4,n/divisor,0});
            }
            return;
        }
        if (mixed && e.tensor.kind == Kind::expert) {
            // Only hot runs survive shape(). Never bridge a hole with a raw read.
            for (const auto& s : e.slices) {
                const int d = s.arena->device;
                if (d == host || plus(s.start,s.bytes) > s.arena->size)
                    throw std::logic_error("invalid hot slice");
                for (size_t i = 0; i < s.bytes; i += chunk) {
                    const size_t n = std::min(chunk,s.bytes-i);
                    jobs.push_back({e.tensor.file.get(),e.tensor.offset+s.offset+i,n,
                                    spans.size(),spans.size()+1,1u<<d});
                    spans.push_back({s.arena->ptr+s.start+i,0,n,d});
                }
            }
            return;
        }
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
            if (e.tensor.encoding == Encoding::bf16_mla) {
                static_assert(chunk%mla_layout::panel_bytes == 0);
                j.tile_mla = true;
                j.start = start;
            }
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
    Arena staging;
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
            if (auto e = span.packed) {
                // Single GPU0 uploader. DMA and pack are ordered on its stream,
                // so all in-flight chunks can share the same 4 MiB staging.
                int first = s.job->offset-e->tensor.offset;
                int count = span.bytes;
                HY4_HIP(hipMemcpyAsync(staging.ptr,src,span.bytes,hipMemcpyHostToDevice,stream));
                budget.pack_fp6(staging.ptr,span.dst,e->tensor.shape[1],first,count,stream);
                HY4_HIP(hipGetLastError());
                s.bytes[tier] += count/128*fp6_bytes;
                continue;
            }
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
                          plus(plus(budget.host_reserve,budget.extra_host_bytes),mixed_metadata(budget)));
            auto& s = ring[id];
            const auto& j = *s.job;
            auto start = Clock::now();
            s.data = j.file->read(j.offset,j.bytes,pool.data()+id*scratch_bytes,scratch_bytes);
            auto elapsed = nanos(start);
            if (j.tile_mla) {
                auto dst = pool.data()+id*scratch_bytes;
                mla_layout::pack(s.data,dst,j.start,j.bytes);
                s.data = dst;
            } else if (j.tail) {
                auto dst = pool.data()+id*scratch_bytes;
                z0::pack(s.data,dst,j.bytes,j.kv,j.start,j.tail,work.spans[j.first+1].bytes);
                s.data = dst;
            }
            if (j.file == work.cache.get()) {
                const size_t i = j.offset/mixedbit::stride;
                mixedbit::verify(s.data,work.stamps.at(i/experts),1+i/experts,i%experts);
            }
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
            if (!tier && layout.fp6_savings) {
                staging.device = 0;
                staging.size = chunk;
                staging.allocate();
            }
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

namespace {
std::mutex tap_mutex;
std::map<const void*,RouterTap> taps;

// One reader (the Engram producer), one writer (the idle profile command).
// Neither side ever writes a live panel. Even an abandoned batch or failed
// rebind leaves both copies of the original model intact.
struct ViiShadow {
    static constexpr size_t count = moe_layers*experts;
    static constexpr size_t sample_bytes = count*sizeof(unsigned);
    const Placement& live;
    const std::vector<Panel>& panels;
    const PartBytes sizes;
    const Arena& counters;
    Arena cpu, gpu;
    std::vector<Panel> saved, incoming;
    Pinned packet{sample_bytes+2*vii_batch*expert_bytes};
    hipEvent_t sampled{};
    hipStream_t dma{};
    std::vector<int> order;
    std::vector<Exchange> pairs;
    std::array<bool,count> used{};
    size_t retired = 0;
    bool sampling = false;

    ViiShadow(const Placement& p, const std::vector<Panel>& src, PartBytes bytes,
              const Arena& stats, size_t n, const Budget& b)
        : live(p), panels(src), sizes(bytes), counters(stats), saved(n), incoming(n) {
        DeviceGuard guard;
        cpu.size = gpu.size = n*expert_bytes;
        gpu.device = 1;
        cpu.allocate();
        gpu.allocate();
        size_t offset = 0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < sizes.size(); ++j) {
                saved[i][j] = cpu.ptr+offset;
                incoming[i][j] = gpu.ptr+offset;
                offset += sizes[j];
            }
        if (offset != cpu.size) throw std::logic_error("VII shadow geometry");
        auto seed = profile_order(b.profile_file,b.expert_profile);
        for (int i; seed >> i;) order.push_back(i);
        pairs.reserve(n);
        HY4_HIP(hipSetDevice(0));
        HY4_HIP(hipEventCreateWithFlags(&sampled,hipEventDisableTiming));
        try {
            HY4_HIP(hipSetDevice(1));
            HY4_HIP(hipStreamCreateWithFlags(&dma,hipStreamNonBlocking));
        } catch (...) {
            (void)hipSetDevice(0);
            (void)hipEventDestroy(sampled);
            throw;
        }
    }

    ~ViiShadow() {
        (void)hipSetDevice(1);
        (void)hipStreamSynchronize(dma);
        (void)hipStreamDestroy(dma);
        (void)hipSetDevice(0);
        (void)hipEventSynchronize(sampled);
        (void)hipEventDestroy(sampled);
    }

    // Price the exchange in W4 panel reads: two host gathers (read +
    // write), both DMA legs and one panel of headroom. Count distinct
    // appends, not multiple routed rows sharing a single cold job.
    static bool profitable(unsigned hot, unsigned cold) {
        constexpr int cost = 2*2+2+1;
        return !hot && __builtin_popcount(cold) > cost;
    }

    std::byte* download(size_t j) { return packet.data()+sample_bytes+j*expert_bytes; }
    std::byte* upload(size_t j) { return download(vii_batch+j); }

    bool retire() {
        if (retired == pairs.size()) return true;
        auto rc = hipStreamQuery(dma);
        if (rc == hipErrorNotReady) return false;
        HY4_HIP(rc);
        for (size_t i = retired; i < pairs.size(); ++i) {
            auto ptr = download(i-retired);
            for (size_t j = 0; j < sizes.size(); ++j) {
                std::memcpy(saved[i][j],ptr,sizes[j]);
                ptr += sizes[j];
            }
        }
        retired = pairs.size();
        return true;
    }

    void pump() {
        DeviceGuard guard;
        HY4_HIP(hipSetDevice(0));
        if (sampling) {
            auto rc = hipEventQuery(sampled);
            if (rc == hipErrorNotReady) return;
            HY4_HIP(rc);
            sampling = false;
        }
        HY4_HIP(hipSetDevice(1));
        if (!retire() || pairs.size() == saved.size()) return;
        auto hits = reinterpret_cast<const unsigned*>(packet.data());
        std::vector<int> cold, idle;
        for (int i : order) {
            if (used[i]) continue;
            int d = live.owner[i/experts][i%experts];
            if (d == host && profitable(0,hits[i])) cold.push_back(i);
            if (d == 1 && !hits[i]) idle.push_back(i);
        }
        size_t n = std::min({vii_batch,saved.size()-retired,cold.size(),idle.size()});
        std::partial_sort(cold.begin(),cold.begin()+n,cold.end(),[&](int a,int b) {
            return __builtin_popcount(hits[a]) > __builtin_popcount(hits[b]);
        });
        for (size_t k = 0; k < n; ++k) {
            int a = idle[idle.size()-k-1], b = cold[k];
            used[a] = used[b] = true;
            auto dst = download(k), src = upload(k);
            for (size_t j = 0; j < sizes.size(); ++j) {
                HY4_HIP(hipMemcpyAsync(dst,panels[a][j],sizes[j],hipMemcpyDeviceToHost,dma));
                dst += sizes[j];
            }
            for (size_t j = 0; j < sizes.size(); ++j) {
                std::memcpy(src,panels[b][j],sizes[j]);
                HY4_HIP(hipMemcpyAsync(incoming[retired+k][j],src,sizes[j],hipMemcpyHostToDevice,dma));
                src += sizes[j];
            }
            pairs.push_back({a,b,1});
        }
    }

    std::function<void()> prepare(hipStream_t stream) {
        if (retired == saved.size()) return {};
        if (!sampling) {
            HY4_HIP(hipMemcpyAsync(packet.data(),counters.ptr,sample_bytes,hipMemcpyDeviceToHost,stream));
            HY4_HIP(hipEventRecord(sampled,stream));
            sampling = true;
        }
        return [this] { pump(); };
    }

    void reset() {
        pairs.clear();
        retired = 0;
        used.fill(false);
        sampling = false;
    }
};
std::map<const Placement*,ViiShadow*> shadows;

} // namespace

std::function<void()> prepare_vii(const Placement& p, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(tap_mutex);
    auto it = shadows.find(&p);
    if (it == shadows.end()) return {};
    return it->second->prepare(stream);
}

RouterTap router_tap(const void* weight) {
    std::lock_guard<std::mutex> lock(tap_mutex);
    auto it = taps.find(weight);
    if (it == taps.end()) return {};
    auto tap = it->second;
    if (tap.frame) it->second.frame = (tap.frame << 1) | (tap.frame >> 31);
    return tap;
}

struct Model::Impl {
    Placement layout;
    std::map<std::pair<int, std::string>, Arena> arenas;
    std::map<std::string, Entry> entries;
    std::vector<const uint8_t*> cold_panels;

    Budget profile_budget;
    PartBytes part_bytes{};
    std::vector<Panel> panels;
    bool poisoned = false;
    bool resident_bias = false;
    void* registered = nullptr;
    const std::byte* mapped_embedding = nullptr;

    std::unique_ptr<Arena> counters, owners;
    std::unique_ptr<ViiShadow> shadow;
    struct SketchStorage { Arena bank, indices, workspace; };
    std::unique_ptr<SketchStorage> sketches;
    std::array<const void*,moe_layers> gate{}, down{}, up{};
    size_t promotions = 0;

    // Rank groups by a scale-only estimate of gate x up x down energy.
    // Read the large packed arrays only for the winning 128 channels.
    void pack_sketch(const Panel& src, Sketch& dst) const {
        if (part_bytes != PartBytes{1536*768,1536*24,3072*768,3072*24})
            throw std::logic_error("unexpected W4 sketch geometry");
        auto down = reinterpret_cast<const uint16_t*>(src[1]);
        auto gu = reinterpret_cast<const uint16_t*>(src[3]);
        auto energy = [](uint16_t s) {
            unsigned bits = unsigned(s)<<16;
            float x;
            std::memcpy(&x,&bits,sizeof(x));
            return x*x;
        };
        float score[12]{}, scale[12]{};
        for (int row = 0; row < 1536; ++row) {
            float gate = 0, up = 0;
            for (int j = 0; j < 12; ++j) {
                gate += energy(gu[row*12+j]);
                up += energy(gu[(row+1536)*12+j]);
                scale[j] += energy(down[row*12+j]);
            }
            score[row/128] += gate*up;
        }
        for (int j = 0; j < 12; ++j) score[j] *= scale[j];
        int group = std::max_element(score,score+12)-score;
        for (int i : {0,1}) {
            int row = group*128+i*1536;
            std::memcpy(dst.gu[i*128],src[2]+row*768,sizeof(dst.gu)/2);
            std::memcpy(dst.gu_scale[i*128],gu+row*12,sizeof(dst.gu_scale)/2);
        }
        for (int row = 0; row < 1536; ++row) {
            std::memcpy(dst.down[row],src[0]+row*768+group*64,64);
            dst.down_scale[row] = down[row*12+group];
        }
    }

    void cache_sketches(size_t n) {
        sketches = std::make_unique<SketchStorage>();
        auto& [bank,indices,workspace] = *sketches;
        auto order = profile_order(profile_budget.profile_file,layout.expert_profile);
        std::vector<int> index(moe_layers*experts,-1);
        auto allocate = [](Arena& a,size_t size) {
            a.device = 0;
            a.size = size;
            a.allocate();
        };
        allocate(bank,n*sizeof(Sketch));
        allocate(indices,index.size()*sizeof(int));
        allocate(workspace,sizeof(SketchWork));
        HY4_HIP(hipMemset(workspace.ptr,0,workspace.size));
        auto sketch = std::make_unique<Sketch>();
        size_t used = 0;
        for (int i; used < n && order >> i;) {
            if (layout.owner[i/experts][i%experts] != host) continue;
            pack_sketch(panels[i],*sketch);
            HY4_HIP(hipMemcpy(bank.ptr+used*sizeof(Sketch),sketch.get(),sizeof(Sketch),
                              hipMemcpyHostToDevice));
            index[i] = int(used++);
        }
        HY4_HIP(hipMemcpy(indices.ptr,index.data(),indices.size,hipMemcpyHostToDevice));
        std::fprintf(stderr,"hy4 static W4 sketches=%zu bytes=%zu\n",used,bank.size);
        resident_bias = true;
    }

    void seed_owners() {
        // Tiny explicit deployment caps may leave fewer than 16 resident
        // candidates. Do not zero the entire denominator in those layers.
        auto seed = layout.owner;
        for (auto& row : seed)
            if (std::count(row.begin(),row.end(),host) > experts-16) row.fill(0);
        HY4_HIP(hipSetDevice(0));
        HY4_HIP(hipMemcpy(owners->ptr,seed.data(),owners->size,hipMemcpyHostToDevice));
    }

    void start_tracking() {
        auto arg = std::getenv("HY4_PROMOTE_VII");
        char* end = nullptr;
        if (arg) {
            promotions = std::strtoul(arg,&end,10);
            if (end == arg || *end || promotions > 1024)
                throw std::invalid_argument("HY4_PROMOTE_VII: expected 0..1024");
        }
        int keep = 16;
        if (auto rank = std::getenv("HY4_COLD_RANK")) {
            auto value = std::strtoul(rank,&end,10);
            if (end == rank || *end || value > 16)
                throw std::invalid_argument("HY4_COLD_RANK: expected 0..16");
            keep = int(value);
        }
        auto cache = sketch_slots();
        if (!promotions && keep == 16 && !cache) return;
        if (layout.topology != Topology::A0 || layout.expert_profile.empty() ||
            layout.cold_format != ColdFormat::w4)
            throw std::invalid_argument("VII promotion requires an A0 W4 profile");
        if (promotions) {
            counters = std::make_unique<Arena>();
            counters->device = 0;
            counters->size = moe_layers*experts*sizeof(unsigned);
            counters->allocate();
            HY4_HIP(hipMemset(counters->ptr,0,counters->size));
        }
        if (cache) cache_sketches(cache);
        if (keep < 16 || cache) {
            owners = std::make_unique<Arena>();
            owners->device = 0;
            owners->size = sizeof(layout.owner);
            owners->allocate();
            seed_owners();
            std::fprintf(stderr,"hy4 approximate cold rank=%d\n",keep);
        }
        if (auto n = vii_shadows()) {
            shadow = std::make_unique<ViiShadow>(layout,panels,part_bytes,*counters,n,profile_budget);
        }
        auto local = [&](const std::string& name) {
            const auto& slices = entries.at(name).slices;
            if (slices.size() != 1 || slices[0].arena->device != 0)
                throw std::logic_error("nonlocal router");
            return slices[0].arena->ptr+slices[0].start;
        };
        std::lock_guard<std::mutex> lock(tap_mutex);
        if (shadow) shadows.emplace(&layout,shadow.get());
        for (int i = 0; i < moe_layers; ++i) {
            auto prefix = "model.layers."+std::to_string(i+1)+".mlp.gate.";
            gate[i] = local(prefix+"weight");
            taps[gate[i]] = {reinterpret_cast<const float*>(local(prefix+"e_score_correction_bias")),
                             counters ? reinterpret_cast<unsigned*>(counters->ptr)+i*experts : nullptr,
                             owners ? reinterpret_cast<int8_t*>(owners->ptr)+i*experts : nullptr,
                             keep,shadow ? 1u : 0u};
            if (cache) {
                auto& [bank,indices,workspace] = *sketches;
                auto& tap = taps[gate[i]];
                tap.index = reinterpret_cast<const int*>(indices.ptr)+i*experts;
                tap.bank = reinterpret_cast<const Sketch*>(bank.ptr);
                tap.work = reinterpret_cast<SketchWork*>(workspace.ptr);
                auto layer = "model.layers."+std::to_string(i+1)+".mlp.routed_expert_";
                down[i] = local(layer+"down_proj.weight");
                up[i] = local(layer+"up_proj.weight");
                taps[down[i]] = taps[up[i]] = tap;
            }
        }
    }

    void map_embedding() {
        const auto& e = entries.at(embedding);
        const auto& s = e.slices.at(0);
        if (e.slices.size() != 1 || s.arena->device != host || s.bytes != e.tensor.bytes)
            throw std::logic_error("expected contiguous host embedding");
        HY4_HIP(hipSetDevice(0));
        // Register only after the loader has filled the host arena. Map
        // whole pages, keeping any leading alignment slack out of the view.
        const size_t start = s.start/page*page, offset = s.start-start;
        void* ptr = s.arena->ptr+start;
        HY4_HIP(hipHostRegister(ptr,align_up(offset+s.bytes,page),hipHostRegisterMapped));
        registered = ptr;
        void* alias = nullptr;
        HY4_HIP(hipHostGetDevicePointer(&alias,ptr,0));
        mapped_embedding = static_cast<const std::byte*>(alias)+offset;
    }

    // Approximate routing: use initial placement as a per-card prior on
    // selection only. Keep it fixed across LFU exchanges: a cache hit must
    // not reinforce its own score. Combine still uses the raw probabilities.
    void prefer_resident() {
        const char* arg = std::getenv("HY4_HOT_MARGIN");
        if (!arg) return;
        std::istringstream in(arg);
        float local, peer;
        char comma;
        if (!(in >> local >> comma >> peer) || comma != ',' || !(in >> std::ws).eof() ||
            !(local >= 0.f && local <= .15f && peer >= 0.f && peer <= .15f))
            throw std::invalid_argument("HY4_HOT_MARGIN: expected GPU0,VII in 0..0.15");
        if (!local && !peer) return;
        if (layout.cold_format == ColdFormat::gguf_q)
            throw std::invalid_argument("HY4_HOT_MARGIN is unsupported for compact experts");
        if (layout.expert_profile.empty() || layout.topology != Topology::A0)
            throw std::invalid_argument("HY4_HOT_MARGIN requires A0 and a named profile");
        HY4_HIP(hipSetDevice(0));
        for (int l = 0; l < moe_layers; ++l) {
            auto key = "model.layers."+std::to_string(l+1)+".mlp.gate.e_score_correction_bias";
            const auto& e = entries.at(key);
            std::array<float,experts> bias;
            if (e.tensor.dtype != DType::F32 || e.slices.size() != 1 ||
                e.slices.front().bytes != sizeof(bias) || e.slices.front().arena->device != 0)
                throw std::runtime_error("invalid A0 gate bias");
            const auto& s = e.slices.front();
            auto dst = s.arena->ptr+s.start;
            HY4_HIP(hipMemcpy(bias.data(),dst,sizeof(bias),hipMemcpyDeviceToHost));
            for (int id = 0; id < experts; ++id) {
                int d = layout.owner[l][id];
                if (d != host) bias[id] += d ? peer : local;
            }
            HY4_HIP(hipMemcpy(dst,bias.data(),sizeof(bias),hipMemcpyHostToDevice));
        }
        resident_bias = true;
        std::fprintf(stderr,"hy4 approximate hot margin=%g,%g\n",local,peer);
    }

    MorphResult publish(const std::function<void()>& rebind) {
        auto& work = *shadow;
        MorphResult result{layout.profile_epoch+1,{}};
        HY4_HIP(hipSetDevice(1));
        if (!work.retire()) {
            // Keep the whole disjoint batch private until the next window.
            layout.profile_epoch = result.epoch;
            return result;
        }
        HY4_HIP(hipSetDevice(0));
        std::vector<unsigned> hits(moe_layers*experts);
        HY4_HIP(hipMemcpy(hits.data(),counters->ptr,counters->size,hipMemcpyDeviceToHost));
        HY4_HIP(hipMemset(counters->ptr,0,counters->size));
        size_t jobs = 0;
        for (auto& x : work.pairs) {
            if (!work.profitable(hits[x.hot],hits[x.cold])) x.device = host;
            else {
                ++result.swaps[1];
                jobs += __builtin_popcount(hits[x.cold]);
            }
        }
        // Swap the two idle buffers into service. The old physical panels
        // become private scratch for the next epoch, not another copy pass.
        auto flip = [&] {
            for (size_t i = 0; i < work.pairs.size(); ++i) {
                auto x = work.pairs[i];
                if (x.device == host) continue;
                std::swap(panels[x.hot],work.saved[i]);
                std::swap(panels[x.cold],work.incoming[i]);
                std::swap(layout.owner[x.hot/experts][x.hot%experts],
                          layout.owner[x.cold/experts][x.cold%experts]);
            }
        };
        if (result.swaps[1]) {
            flip();
            try { rebind(); }
            catch (...) {
                flip();
                work.reset();
                try { rebind(); }
                catch (...) { throw ProfileFatal(); }
                throw;
            }
            // After publication saved holds the old GPU slot and incoming
            // the old CPU slot. Restore DMA direction *after* rollback is
            // no longer possible; rejected pairs never changed direction.
            for (size_t i = 0; i < work.pairs.size(); ++i)
                if (work.pairs[i].device == 1) std::swap(work.saved[i],work.incoming[i]);
        }
        std::fprintf(stderr,"hy4 VII staged=%zu published=%zu prior_jobs=%zu\n",
                     work.pairs.size(),result.swaps[1],jobs);
        work.reset();
        layout.profile_epoch = result.epoch;
        return result;
    }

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
            auto& bytes = part_bytes.at(e.part);
            if (bytes && bytes != stride) throw std::logic_error("expert shape: "+name);
            bytes = stride;
            for (const auto& s : e.slices)
                for (size_t i = 0; i < s.bytes; i += stride)
                    panels.at(l*experts+(s.offset+i)/stride)[e.part] = s.arena->ptr+s.start+i;
        }
        for (int l = std::max(1,budget.first_layer); l < budget.end_layer; ++l)
            if (parts[l-1] != part_bytes.size()) throw std::logic_error("incomplete expert panel");
    }

    void load(const Catalog& catalog, const Budget& budget, const affinity::Set& cores) {
        if (budget.pack_fp6 && (!budget.async_load || budget.topology != Topology::A0))
            throw std::invalid_argument("FP6 projections require async A0");
        const bool base = agent_base_pages(budget,std::getenv("HY4_AGENT_THP"));
        layout = plan_placement(catalog,budget);
        size_t expected = 0, actual = 0;
        const auto sizes = shape(catalog,budget,layout,expected,
            [&](const std::string& name, const Tensor& t, const std::vector<Run>& runs) {
                auto& e = entries.emplace(name,Entry{t,{}}).first->second;
                if (t.kind == Kind::hot) {
                    e.fp6 = runs.front().pack == Pack::fp6;
                    if (runs.front().pack == Pack::z0) e.tensor.encoding = Encoding::bf16_z0;
                    if (runs.front().pack == Pack::mla) e.tensor.encoding = Encoding::bf16_mla;
                }
                e.slices.reserve(runs.size());
                for (const auto& r : runs) {
                    auto& arena = arenas[{r.device,r.device == host ? "" : t.file->path}];
                    arena.device = r.device;
                    arena.size = align_up(arena.size,256);
                    e.slices.push_back({&arena,arena.size,r.offset,r.bytes});
                    arena.size = plus(arena.size,r.bytes);
                }
            });
        const bool mixed = layout.cold_format == ColdFormat::mixedbit;
        if (mixed && layout.host_bytes)
            arenas[{host,""}].size = layout.host_bytes;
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
        Work work;
        if (mixed && layout.host_bytes) work.open_cache(budget);
        // Avoid creating tens of GiB of THP demand just before pinning
        // GPU-visible host memory. On oak, compaction then evicted both
        // compute queues. Advise only this one anonymous mapping, before
        // first touch. The RAM preflight already budgets base-page PTEs.
        for (auto& [key,arena] : arenas) {
            if (arena.device == host && base) {
                layout.host_no_thp = arena.allocate(MADV_NOHUGEPAGE);
                if (!layout.host_no_thp)
                    std::fprintf(stderr,"hy4: MADV_NOHUGEPAGE unavailable; using kernel default\n");
            } else arena.allocate();
        }
        work.jobs.reserve(sizes.jobs);
        work.spans.reserve(sizes.spans());
        if (work.cache)
            work.panels(catalog,budget,layout,arenas.at({host,""}).ptr,cold_panels);
        for (const auto& entry : entries) work.add(entry.second,mixed);
        if (work.jobs.size()!=sizes.jobs || work.spans.size()>sizes.spans())
            throw std::logic_error("loader metadata bound");
        std::sort(work.jobs.begin(),work.jobs.end(),[](const ReadJob& a,const ReadJob& b) {
            if (a.file != b.file) return a.file->path < b.file->path;
            return a.offset < b.offset;
        });
        const auto runtime = plus(budget.extra_host_bytes,mixed_metadata(budget));
        check_ram(plus(layout.host_arena,layout.staging),plus(budget.host_reserve,runtime));
        HY4_HIP(hipSetDevice(0));
        Pipeline(work,budget,layout,cores).run();
        if (reclaim(budget)) map_embedding();
        prefer_resident();
        if (!mixed && layout.cold_format != ColdFormat::gguf_q && !layout.expert_profile.empty())
            index_panels(budget);
        start_tracking();
        check_ram(runtime,budget.host_reserve);
        for (int d : {0,1}) {
            auto g = gpu_info(d);
            auto free = std::min(g.total-g.used,g.hip_free);
            if (free < budget.gpu_reserve[d])
                throw std::runtime_error("physical VRAM reserve exhausted on " + g.name +
                    ": free " + std::to_string(free/MiB) + " MiB, need " +
                    std::to_string(budget.gpu_reserve[d]/MiB) + " MiB");
        }
    }

    ~Impl() {
        int previous;
        const bool saved = hipGetDevice(&previous) == hipSuccess;
        if (counters || owners) {
            std::lock_guard<std::mutex> lock(tap_mutex);
            shadows.erase(&layout);
            for (auto list : {&gate,&down,&up})
                for (auto ptr : *list) if (ptr) taps.erase(ptr);
        }
        if (sketches && sketches->workspace.ptr) {
            auto& workspace = sketches->workspace;
            unsigned used = 0;
            (void)hipSetDevice(0);
            if (hipMemcpy(&used,workspace.ptr+offsetof(SketchWork,uses),sizeof(used),
                          hipMemcpyDeviceToHost) == hipSuccess)
                std::fprintf(stderr,"hy4 sketch routes=%u\n",used);
        }
        sketches.reset();
        shadow.reset();
        owners.reset();
        counters.reset();
        if (registered) {
            (void)hipSetDevice(0);
            (void)hipHostUnregister(registered);
        }
        arenas.clear();
        if (saved) (void)hipSetDevice(previous);
    }
};

Model::Model(const Catalog& catalog, Budget budget)
    : profiled_(!budget.expert_profile.empty()), impl_(std::make_unique<Impl>()) {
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
const Placement& Model::placement() const {
    if (impl_->poisoned) throw ProfileFatal();
    return impl_->layout;
}

MorphResult Model::morph(const std::string& name, const std::function<void()>& rebind) {
    auto& m = *impl_;
    auto& live = m.layout;
    if (m.poisoned) throw ProfileFatal();
    if (live.expert_profile.empty()) throw std::invalid_argument("start with --profile first");
    if (live.cold_format == ColdFormat::gguf_q) {
        if (name == live.expert_profile) return {live.profile_epoch,{}};
        throw std::invalid_argument("compact GGUF experts require a fixed profile");
    }
    // Profile swaps require a lossless W4 source for every promoted expert.
    if (live.cold_format != ColdFormat::w4)
        throw std::invalid_argument("mixedbit requires a static profile");
    bool refresh = name == live.expert_profile;
    if (refresh && !m.promotions) return {live.profile_epoch,{}};
    // Routing caches the bias once at construction, not at rebind.
    if (m.resident_bias && !refresh)
        throw std::invalid_argument("HY4_HOT_MARGIN or HY4_SKETCH fixes the seed profile");
    auto b = m.profile_budget;
    b.expert_profile = name;
    // No reallocation and no second spend of the Q8 credit. Re-plan with
    // exactly the already resident slots, not today's transient free memory.
    b.kv_credit = 0;
    b.base_slots = live.gpu_slots;
    check_ram(morph_workspace,b.host_reserve);
    if (live.host_charge > ram_limit(b)) throw std::runtime_error("profile RAM cap");
    std::vector<Exchange> pairs;
    std::vector<int> next_order;
    if (!refresh) {
        if (m.shadow) {
            auto seed = profile_order(b.profile_file,name);
            for (int i; seed >> i;) next_order.push_back(i);
        }
        Placement desired;
        plan_profile(desired,b,{live.gpu_slots[0]*expert_bytes,live.gpu_slots[1]*expert_bytes});
        pairs = profile_delta(live,desired);
    }
    DeviceGuard guard;
    if (refresh && m.shadow) {
        try { return m.publish(rebind); }
        catch (const ProfileFatal&) {
            m.poisoned = true;
            throw;
        }
    }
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
    if (m.shadow) m.shadow->reset();
    // A same-name refresh is an explicit idle boundary. Never read or
    // reset counters while a scoring kernel may still be updating them.
    if (m.promotions) {
        HY4_HIP(hipSetDevice(0));
        if (refresh) {
            std::vector<unsigned> hits(moe_layers*experts);
            HY4_HIP(hipMemcpy(hits.data(),m.counters->ptr,m.counters->size,hipMemcpyDeviceToHost));
            auto seed = profile_order(b.profile_file,name);
            pairs = promote_vii(live,hits,m.promotions,seed);
            size_t covered = 0;
            for (const auto& x : pairs) covered += hits[x.cold];
            std::fprintf(stderr,"hy4 VII candidates=%zu prior_routes=%zu\n",pairs.size(),covered);
        }
        HY4_HIP(hipMemset(m.counters->ptr,0,m.counters->size));
    }
    Pinned stage(2*expert_bytes);
    check_ram(0,b.host_reserve);
    auto transfer = [&](int d, const Panel& gpu, std::byte* ptr, bool upload, auto host_work) {
        HY4_HIP(hipSetDevice(d));
        // The target is idle. One ordered queue and one fence per direction,
        // including on partial submission before scratch is reused for undo.
        hipError_t status = hipSuccess;
        for (size_t i = 0; i < gpu.size(); ++i) {
            auto n = m.part_bytes[i];
            status = upload ? hipMemcpyAsync(gpu[i],ptr,n,hipMemcpyHostToDevice,nullptr)
                            : hipMemcpyAsync(ptr,gpu[i],n,hipMemcpyDeviceToHost,nullptr);
            if (status != hipSuccess) break;
            ptr += n;
        }
        if (status == hipSuccess) host_work();
        HY4_HIP(hipStreamSynchronize(nullptr));
        HY4_HIP(status);
    };
    try {
        auto result = exchange_profile(live,m.panels,m.part_bytes,pairs,name,stage.data(),stage.size(),
                                       transfer,[&] {
            if (!refresh && m.owners) m.seed_owners();
            rebind();
            drain();
        });
        if (!refresh && m.shadow) m.shadow->order.swap(next_order);
        return result;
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

cold::Panel Model::cold_panel(int layer, int id) const {
    if (layer < 1 || layer > moe_layers || id < 0 || id >= experts)
        throw std::out_of_range("mixedbit layer or ID");
    const auto* data = impl_->cold_panels.at(mixedbit::index(layer,id));
    if (!data) throw std::invalid_argument("not a resident mixedbit expert");
    return {data,cold::example_bytes};
}

FP6Linear Model::fp6(const std::string& name, int device) const {
    if (!placement().fp6_savings) return {};
    const auto& e = impl_->entries.at(name);
    if (!e.fp6) return {};
    if (impl_->poisoned) throw ProfileFatal();
    const auto& s = e.slices.at(0);
    int rows = e.tensor.shape[0], cols = e.tensor.shape[1];
    auto scale = view(e.tensor.scale);
    if (device != 0 || s.arena->device != device || scale.device != device ||
        scale.bytes != size_t(rows/128)*(cols/128)*2)
        throw std::runtime_error("invalid FP6 resident projection: "+name);
    return {reinterpret_cast<const uint8_t*>(s.arena->ptr+s.start),
            reinterpret_cast<const uint16_t*>(scale.data),rows,cols};
}

View Model::view(const std::string& name, int id) const {
    return resident(name,id,false);
}

View Model::resident(const std::string& name, int id, bool typed) const {
    const auto& e = impl_->entries.at(name);
    if (e.fp6 || (!typed && e.tensor.encoding == Encoding::bf16_mla))
        throw std::logic_error("raw access to packed weight: "+name);
    const bool moe = e.tensor.kind == Kind::expert;
    if (moe ? id < 0 || id >= int(experts) : id != -1) throw std::out_of_range("expert ID");
    if (moe && placement().cold_format == ColdFormat::mixedbit &&
        placement().owner[e.tensor.expert_layer-1][id] == host)
        throw std::invalid_argument("mixedbit expert has no raw W4 view");
    const size_t bytes = e.tensor.encoding == Encoding::bf16_z0 ? e.slices.front().bytes :
                         moe ? e.tensor.bytes/experts : e.tensor.bytes;
    if (impl_->poisoned) throw ProfileFatal();
    if (impl_->mapped_embedding && name == embedding)
        return {impl_->mapped_embedding,bytes,0};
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
    auto values = resident(name,id,true);
    auto scales = t.scale.empty() ? View{nullptr,0,host} : view(t.scale, id);
    return {t.encoding, values, scales};
}

}  // namespace hy4
