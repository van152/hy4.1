#pragma once
#include "../geometry.hpp"
#include "../kernels/packed.hpp"
#include "../kernels/gguf_q.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace hy4 {
namespace cold { struct Panel; }

constexpr size_t KiB = 1024, MiB = KiB * KiB, GiB = KiB * MiB;
constexpr size_t page = 4096;
constexpr size_t heads = 16, row_bytes = 96 * 2;
constexpr int host = -1;
constexpr int moe_layers = 41;

class Shard {
public:
    explicit Shard(std::string path);
    ~Shard();
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;
    const std::string path;
    int fd() const { return fd_; }
    std::array<uint64_t,4> identity() const; // open descriptor, local cache invalidation
    size_t size() const { return size_; }

    // Borrowed result inside 4 KiB-aligned scratch; allow one extra page
    // for a nonaligned payload offset, and round capacity up to a page.
    const std::byte* read(size_t offset, size_t bytes, void* scratch, size_t capacity) const;

private:
    int fd_;
    size_t size_;
};

enum class DType { BF16, F32, F8_E4M3, I32, I64, GGUF_Q };
enum class Encoding { plain, int4_group128, fp8_block128, bf16_z0, gguf_q, bf16_mla };
enum class Kind { hot, expert, engram };

struct Tensor {
    std::shared_ptr<const Shard> file;
    size_t offset, bytes;
    DType dtype;
    std::vector<size_t> shape;  // exact on-disk axes; no implicit transpose
    Kind kind = Kind::hot;
    Encoding encoding = Encoding::plain;
    std::string scale;          // paired BF16 tensor for compressed weights
    int expert_layer = 0;       // checkpoint layer 1..41 for expert values and scales
    uint8_t gguf_type = 0;      // GQuant code for compact GGUF expert tensors
};

struct Table {
    std::string name;
    std::array<size_t, heads + 1> starts;  // concatenated heads, final entry = row count
};

// Specific to the Hy4.1 Flash mixed-precision checkpoint. No payload mmap.
class Catalog {
public:
    explicit Catalog(const std::string& directory);
    const auto& tensors() const { return tensors_; }
    const auto& tables() const { return tables_; }  // zero-based checkpoint layer
    const Tensor& at(const std::string& name) const { return tensors_.at(name); }
    bool compact_experts() const { return compact_; }
    std::array<uint8_t,3> expert_qtype(int layer) const {
        if (layer < 1 || layer > moe_layers) throw std::out_of_range("expert layer");
        return qtypes_.at(layer - 1);
    }
    static std::string expert_quant_name(int layer, int part) {
        static constexpr const char* names[3] = {"gate_exps", "up_exps", "down_exps"};
        if (layer < 1 || layer > moe_layers || part < 0 || part > 2)
            throw std::out_of_range("compact expert tensor");
        return "model.layers." + std::to_string(layer) + ".mlp.experts." + names[part];
    }

private:
    std::map<std::string, Tensor> tensors_;
    std::map<int, Table> tables_;
    std::array<std::array<uint8_t,3>, moe_layers> qtypes_{};
    bool compact_ = false;
};

struct Lookup {
    int layer;
    size_t head;
    size_t row;  // head-local, already hashed/modulo vocabulary
};
using Row = std::array<std::byte, row_bytes>;

class EngramReader {
public:
    explicit EngramReader(const Catalog&);
    ~EngramReader();
    // One caller, one outstanding round. submit() drains a discarded round
    // before reusing its buffers. collect() waits only for the requested
    // slice in original order; repeated or out-of-order slices are valid.
    static constexpr size_t max_batch = 4 * 8 * heads;
    struct Stats {
        size_t rows, raw_pages, pages, reads, submits;
    };
    Stats submit(const Lookup* requests, size_t count);
    size_t poll_pending();  // reap available completions without waiting; return outstanding reads
    void collect(size_t first, Row* output, size_t count);
    void gather(const Lookup* requests, Row* output, size_t count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct View {
    const std::byte* data;
    size_t bytes;
    int device;  // host (-1), HIP 0 or HIP 1
};

struct Weight {
    Encoding encoding;
    View values;
    View scales;  // empty for plain
};

enum class Topology { A0, B25 };
enum class ColdFormat { w4, mixedbit, gguf_q };
constexpr int split_layer = 25;
constexpr int layer_device(Topology t, int layer) {
    return t == Topology::B25 && layer >= split_layer ? 1 : 0;
}
constexpr int tail_device(Topology t) { return layer_device(t,moe_layers); }
constexpr size_t host_ceiling = 58 * GiB; // includes reserve; still bounded by live RAM/cgroup

struct Budget {
    // The target supplies the HIP launcher; non-target loader users need
    // neither HIP headers nor a link dependency on the projection kernels.
    void (*pack_fp6)(const void*,void*,int,int,int,void*) = nullptr;
    std::array<size_t, 2> gpu_reserve{768 * MiB, 768 * MiB};
    size_t host_reserve = 2 * GiB;
    unsigned readers = 8;
    size_t host_limit = 57 * GiB; // opt in to the headless ceiling explicitly
    bool omit_vision = false;
    bool omit_draft = false;
    bool pack_bf16 = false;
    bool tile_mla = false; // lossless BF16 kv_b panel permutation
    // Optional half-open layer slice for checkpointed, watchdog-bounded inference.
    int first_layer = 0, end_layer = 42;
    std::array<size_t,2> expert_limit{experts,experts};
    size_t gpu_overhead = 256 * MiB;  // planning only, above physical reserve
    // Optional logical ID -> physical slot permutation per MoE layer. Slots
    // still fill GPU0, GPU1, RAM in that order under live capacity checks.
    std::map<int,std::array<int,experts>> expert_rank;
    // L5 ASCII: one line per layer 1..41, n0 n1 gpu0_ids... gpu1_ids...
    // Unlisted IDs live only on the host. Empty path keeps the prefix policy.
    std::string expert_map;
    // Alternative train-only priority order; use actual layer-slot capacity.
    std::string expert_order;
    // Opt-in L5 named policy. The bank is deployed next to the executable.
    std::string expert_profile, profile_file;
    std::array<size_t,2> base_slots{SIZE_MAX,SIZE_MAX};
    size_t kv_credit = 0; // GPU0 bytes already saved in gpu_reserve[0], not a second discount
    bool reinvest = true;
    bool agent_heat = false; // separate native Agent order, never an L5 bank index
    // A0 prefix only. Library users requesting uniform columns keep them.
    bool partial_stripes = false;
    Topology topology = Topology::A0;
    // Hard ceilings, independent of live free memory and expert policy.
    std::array<size_t,2> slot_cap{SIZE_MAX,SIZE_MAX};
    // HY4_LOAD_SYNC=1 for explicit synchronous A/B, never implicit retry.
    bool async_load = [] {
        const char* s = std::getenv("HY4_LOAD_SYNC");
        return !(s && s[0]=='1' && !s[1]);
    }();
    unsigned ring_slots = 16;
    unsigned scatter_workers = 2;
    size_t extra_host_bytes = 0;  // non-overlapping runtime allocations to reserve
    ColdFormat cold_format = ColdFormat::w4;
    std::string cold_cache; // required only when materializing mixedbit
};

struct LoadStats {
    size_t jobs = 0, spans = 0, aligned_read_bytes = 0;
    std::array<size_t,3> completed{}; // GPU0, GPU1, RAM
    std::array<unsigned,3> peak_pending{};
    uint64_t read_ns = 0, credit_wait_ns = 0, pipeline_ns = 0; // sum, sum, wall
};

struct Placement {
    std::array<size_t, 2> gpu_bytes{};   // payload, excluding alignment
    std::array<size_t, 2> gpu_experts{}; // legacy prefix columns only (zero for a map)
    std::array<size_t, 2> gpu_slots{};   // total layer-experts on each GPU, all policies
    std::array<std::array<int8_t, experts>, moe_layers> owner{}; // [layer-1][id], host/0/1
    size_t fp6_savings = 0, z0_savings = 0;
    size_t host_bytes = 0;
    size_t ssd_bytes = 0;
    std::string expert_profile;
    uint64_t profile_epoch = 0;
    Topology topology = Topology::A0;
    size_t host_arena = 0, staging = 0, host_charge = 0; // charge includes reserve
    LoadStats load;
    ColdFormat cold_format = ColdFormat::w4;
    bool host_no_thp = false; // MADV_NOHUGEPAGE succeeded on the model arena
};

namespace target { class Target; }

struct MorphResult {
    uint64_t epoch;
    std::array<size_t,2> swaps;
};

// Dry run; Model repeats this check immediately before allocation.
Placement plan_placement(const Catalog&, const Budget&);

// Uses live HIP free memory and Linux MemAvailable, fails closed on pressure.
// Construction materializes every resident byte or throws and releases all arenas.
class Model {
public:
    explicit Model(const Catalog&, Budget = {});
    ~Model();
    const Placement& placement() const;
    // Borrowed HYCB panel, only for loaded mixedbit RAM IDs. Raw access to
    // those IDs is forbidden. GPU views always retain checkpoint layout.
    cold::Panel cold_panel(int layer, int id) const;
    // Raw, non-owning view. Embedding rows are only accessible via EngramReader.
    View view(const std::string& name, int expert_id = -1) const;
    FP6Linear fp6(const std::string& name, int device) const;
    Weight weight(const std::string& name, int expert_id = -1) const;

private:
    View resident(const std::string&, int expert_id, bool typed) const;
    // Only the idle, exclusive Target may invalidate borrowed expert views.
    friend class target::Target;
    const bool profiled_;
    mutable std::atomic_flag bound_ = ATOMIC_FLAG_INIT;
    MorphResult morph(const std::string&, const std::function<void()>& rebind);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Reusable portable pinned staging. For host views, upload() bounces in
// bounded chunks. Device views already on the target need no upload.
class Pinned {
public:
    explicit Pinned(size_t capacity);
    ~Pinned();
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    std::byte* data() const { return ptr_; }
    size_t size() const { return size_; }
    void upload(View cpu, int device, void* dst) const;

private:
    std::byte* base_ = nullptr;
    std::byte* ptr_;
    size_t size_;
};

size_t available_ram();

}  // namespace hy4
