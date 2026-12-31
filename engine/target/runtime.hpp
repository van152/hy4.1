#pragma once
#include "target.hpp"
#include "engram_batch.hpp"
#include "../runtime/engram.hpp"
#include "../core/hip_util.hpp"
#include <chrono>
#include <cstring>
#include <future>

namespace hy4::target {
using Clock = std::chrono::steady_clock;
using std::string;
using std::vector;
using std::to_string;

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}

struct Queue {
    int device;
    Stream s;
    explicit Queue(int d) : device(d) {
        HY4_HIP(hipSetDevice(d));
        HY4_HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    }
    Queue(const Queue&) = delete;
    ~Queue() { (void)hipSetDevice(device); (void)hipStreamDestroy(s); }
};

// Record on the producer's device; join on the consumer's stream.
struct Fence {
    int device;
    hipEvent_t event;
    Fence() {
        HY4_HIP(hipGetDevice(&device));
        HY4_HIP(hipEventCreateWithFlags(&event,hipEventDisableTiming));
    }
    Fence(const Fence&) = delete;
    ~Fence() { (void)hipSetDevice(device); (void)hipEventDestroy(event); }
    void record(Stream s) const { HY4_HIP(hipEventRecord(event,s)); }
    void join(Stream s) const { HY4_HIP(hipStreamWaitEvent(s,event,0)); }
};

template<class T> struct Buffer {
    int device;
    T* p;
    // A prefill Engram view can borrow the idle MoE arena. The owner
    // outlives the view; ordinary buffers still own their HIP allocations.
    explicit Buffer(size_t n, T* view = nullptr) {
        if (view) { device = -1; p = view; return; }
        HY4_HIP(hipGetDevice(&device));
        HY4_HIP(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (device < 0) return;
        (void)hipSetDevice(device);
        (void)hipFree(p);
    }
};
using Floats = Buffer<float>;

inline void sync(Stream s) {
    HY4_HIP(hipGetLastError());
    HY4_HIP(hipStreamSynchronize(s));
}
inline void upload(void* dst, const void* src, size_t bytes) {
    HY4_HIP(hipMemcpy(dst,src,bytes,hipMemcpyHostToDevice));
}
inline void download(void* dst, const void* src, size_t bytes) {
    HY4_HIP(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
}

// A failed rebind must not publish an epoch, even if the copy itself
// reported success. Read back metadata only, never the expert payloads.
inline void verify_views(const ExpertView* device, const vector<ExpertView>& expected) {
    vector<std::byte> actual(expected.size()*sizeof(ExpertView));
    download(actual.data(),device,actual.size());
    if (std::memcmp(actual.data(),expected.data(),actual.size()))
        throw std::runtime_error("expert view readback mismatch");
}

struct Run {
    int pos, k;
    Stream s;
    Profile* profile;
    Trace trace;
    StepStats* stats = nullptr;
    bool overlap = false;
    int image_start = 0, image_end = 0;
    bool agent_bulk = false; // native Agent matrix prefill, including uneven follow-ups
    bool agent_pair = false; // full, equal halves in native Agent bulk only
    bool agent_verify = false; // fixed for every replay of the same width graph
    bool agent_reuse = false; // native bulk host scratch and adjacent raw table rows

    template<class F> void timed(Profile::Stage stage, F work, bool on_device = true) const {
        if (!profile) return work();
        auto start = Clock::now();
        work();
        if (on_device) sync(s);
        profile->us[stage] += elapsed(start);
    }
    void copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, Stream queue,
              bool payload = false) const {
        timed(Profile::pcie_sync,[&] {
            HY4_HIP(hipMemcpyAsync(dst,src,bytes,kind,queue));
            if (profile) profile->transfers += bytes;
            if (stats) {
                stats->bytes += bytes;
                ++stats->copies;
                stats->data_legs += payload;
            }
        },false);
    }
    void wait(Stream queue) const { wait_for([&]{ sync(queue); }); }
    void wait(const Fence& f) const {
        wait_for([&] {
            HY4_HIP(hipGetLastError());
            HY4_HIP(hipEventSynchronize(f.event));
        });
    }
    template<class F> void wait_for(F finish) const {
        auto start = Clock::now();
        finish();
        double us = elapsed(start);
        if (profile) profile->us[Profile::pcie_sync] += us;
        if (stats) { ++stats->waits; stats->wait_us += us; }
    }
    void dump(const string& name, const float* ptr, int cols, int rows = 0) const {
        if (!trace) return;
        sync(s);
        vector<float> copy((rows ? rows : k)*cols);
        download(copy.data(),ptr,copy.size()*sizeof(float));
        trace(name,copy.data(),copy.size()*sizeof(float));
    }
};

// Typed access also checks the checkpoint before giving a kernel a raw pointer.
struct Weights {
    const Catalog& c;
    const Model& m;
    int device = 0;
    float* packed_scratch = nullptr; // idle MLA split arena on the same stream
    template<class T> const T* get(const string& name, DType dtype, size_t count, bool* packed = nullptr) const {
        const Tensor& t = c.at(name);
        if (t.dtype != dtype || t.bytes != count*sizeof(T) || t.kind != Kind::hot)
            throw std::runtime_error("unexpected weight: "+name);
        auto v = m.view(name);
        if (v.device != device) throw std::runtime_error("nonlocal weight: "+name);
        if (packed) *packed = v.bytes != t.bytes;
        else if (v.bytes != t.bytes) throw std::runtime_error("packed weight: "+name);
        return reinterpret_cast<const T*>(v.data);
    }
    BF bf(const string& name, size_t n, bool* packed = nullptr) const {
        return get<uint16_t>(name,DType::BF16,n,packed);
    }
    BF kv_b(const string& name, size_t count, bool& packed, bool& tiled) const {
        auto w = m.weight(name);
        tiled = w.encoding == Encoding::bf16_mla;
        if (!tiled) return bf(name,count,&packed);
        if (w.values.device != device || w.values.bytes != count*sizeof(uint16_t))
            throw std::runtime_error("unexpected tiled MLA projection: "+name);
        packed = false;
        return reinterpret_cast<BF>(w.values.data);
    }
    const float* fp(const string& name, size_t n) const { return get<float>(name,DType::F32,n); }
    void linear(const Run&, const string&, const float*, float*, int rows, int cols,
                bool bias = false) const;
};

bool enable_peer_access(int device, int peer);
Resident from_model(const Model&, int layer, int id);
QuantExpertView from_model_quant(const Model&, int layer, int id);
void choose(const float* logits, const float* bias, int* ids, float* gains);

class Routing {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Routing(Weights, PlacementFn, RouteFn);
    ~Routing();
    void rebind();
    void screen(const Run&, int layer, const float* packet, float* merged);
    void drain(Stream compute, Stream tail = nullptr) noexcept;
    void apply(const Run&, int layer, const float* packet, float* merged,
               const std::function<void()>& shared);
};

class Memory {
    Weights w;
    std::shared_ptr<runtime::Engram> io;
    // Contexts are private to the model/stage and keep their own AIO
    // buffers. Lazily create auxiliary contexts only for split gathers.
    std::array<std::unique_ptr<EngramReader>,io_stripes> readers;
    struct Site {
        float norm[dim];
        int offset;
        std::future<void> ready;
    };
    std::map<int,Site> sites;
    int capacity;
    Floats features, key, value, delta;
    Pinned stage;
    // One consumer of the four-site AIO round, even with a B25 tail.
    std::future<void> producer;
    float* staging(bool overlap, int layer) const;
    void features_for(const runtime::Rows&, float* dst) const;
public:
    void prefetch(const Run&, const vector<int>& history, Memory* tail = nullptr);
    void drain() noexcept { if (producer.valid()) producer.wait(); }
    static constexpr int row_floats = dim+2*width; // prefill, no trace delta
    explicit Memory(Weights, int batch = max_batch, int first = 0, int end = layers,
                    std::shared_ptr<runtime::Engram> = {}, float* workspace = nullptr);
    // One outstanding producer per reader. apply() releases host staging
    // after H2D; subsequent projections only reference device features.
    size_t prepare(const Run&, int layer, const vector<int>& history, EngramBatch* = nullptr);
    void apply(const Run&, int layer, float* streams, bool release = true, int row = 0);
    void add(const Run&, int layer, const vector<int>& history, float* streams);
};
} // namespace hy4::target
