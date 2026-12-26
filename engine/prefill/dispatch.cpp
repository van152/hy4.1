#include "dispatch.hpp"
#include "../target/cold.hpp"
#include <future>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sched.h>

namespace hy4::prefill {
namespace {
struct Event {
    hipEvent_t event;
    Event() { HY4_HIP(hipEventCreateWithFlags(&event,hipEventDisableTiming)); }
    ~Event() { (void)hipEventDestroy(event); }
    void record(Stream s) { HY4_HIP(hipEventRecord(event,s)); }
    void wait(Stream s) { HY4_HIP(hipStreamWaitEvent(s,event,0)); }
    void finish() { HY4_HIP(hipEventSynchronize(event)); }
};

struct Slot {
    Pinned stage{panel*sizeof(Expert)};
    Buffer<Expert> weights{panel};
    Event uploaded, consumed;

    void copy(const Packet& p, const ExpertView* table, Stream dma, bool reuse) {
        if (reuse) uploaded.finish(); // CPU may repack while the GPU is still computing
        for (int j = 0; j < p.count; ++j) {
            auto src = table[p.ids[j]];
            auto dst = stage.data()+j*sizeof(Expert);
            std::memcpy(dst+offsetof(Expert,gu),src.gu,sizeof(Expert::gu));
            std::memcpy(dst+offsetof(Expert,gu_scale),src.gu_scale,sizeof(Expert::gu_scale));
            std::memcpy(dst+offsetof(Expert,down),src.down,sizeof(Expert::down));
            std::memcpy(dst+offsetof(Expert,down_scale),src.down_scale,sizeof(Expert::down_scale));
        }
        // A queued DMA wait alone would let the host re-record a pending
        // consumed event. Retire this slot only; the other can keep running.
        if (reuse) consumed.finish();
        HY4_HIP(hipMemcpyAsync(weights.p,stage.data(),p.count*sizeof(Expert),hipMemcpyHostToDevice,dma));
        uploaded.record(dma);
    }
};

struct Gpu {
    Queue queue;
    Buffer<ExpertView> views{layers*experts};
    Buffer<Job> jobs;
    Pinned packed;
    Floats x, gains, mid, part, out;
    Gpu(int d, int k) : queue(d), jobs(k*routes), packed(k*routes*sizeof(Job)),
        x(k*dim), gains(k*routes), mid(k*routes*dim), part(k*routes*dim), out(k*dim) {}

    MoE begin(int l, int k, const Schedule::Station& station, const float* input,
              const float* scale, float* result) {
        HY4_HIP(hipSetDevice(queue.device));
        auto s = queue.s;
        if (!station.jobs.empty()) {
            size_t bytes = station.jobs.size()*sizeof(Job);
            std::memcpy(packed.data(),station.jobs.data(),bytes);
            HY4_HIP(hipMemcpyAsync(jobs.p,packed.data(),bytes,hipMemcpyHostToDevice,s));
        }
        HY4_HIP(hipMemcpyAsync(gains.p,scale,k*routes*sizeof(float),hipMemcpyHostToDevice,s));
        HY4_HIP(hipMemsetAsync(part.p,0,k*routes*dim*sizeof(float),s));
        return {nullptr,jobs.p,input,gains.p,mid.p,part.p,result,nullptr,views.p+l*experts};
    }
};

void bind_feeder() {
    int place = omp_get_num_places()-1;
    if (place < 0 || place < omp_get_max_threads()) return;
    vector<int> cpus(omp_get_place_num_procs(place));
    omp_get_place_proc_ids(place,cpus.data());
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int i : cpus) CPU_SET(i,&mask);
    if (sched_setaffinity(0,sizeof(mask),&mask)) throw std::runtime_error("feeder affinity");
}
} // namespace

struct Dispatch::Impl {
    Policy policy;
    Stats& stats;
    const Placement& placement;
    vector<ExpertView> table;
    target::ColdDispatch cold[layers];
    float bias[layers][experts];
    vector<float> mid, part, out;
    vector<int> ids;
    Pinned host_data;
    float *router, *input, *gains, *peer;
    Gpu local, vii;
    Queue dma{1};
    Slot slots[2];

    Impl(Weights w, int k, int first, int end, Policy mode, Stats& counters)
        : policy(mode), stats(counters), placement(w.m.placement()), table(layers*experts), mid(k*routes*dim),
          part(mid.size()), out(k*dim), ids(k*routes),
          host_data(k*(experts+2*dim+routes)*sizeof(float)),
          local(0,k), vii(1,k) {
        if (placement.cold_format == ColdFormat::mixedbit) {
            if (policy == Policy::stream) throw std::invalid_argument("cannot stream HYCB as W4");
            policy = Policy::cpu;
        }
        router = reinterpret_cast<float*>(host_data.data());
        input = router+k*experts;
        gains = input+k*dim;
        peer = gains+k*routes;
        HY4_HIP(hipSetDevice(0));
        for (int l = std::max(first,1); l < end; ++l) {
            auto name = "model.layers."+to_string(l)+".mlp.gate.e_score_correction_bias";
            download(bias[l],w.fp(name,experts),sizeof(bias[l]));
        }
        bind(w.m,first,end);
    }

    void bind(const Model& model, int first, int end) {
        for (int l = std::max(first,1); l < end; ++l) {
            cold[l].bind(model,l);
            for (int e = 0; e < experts; ++e)
                if (!cold[l].owns(e)) table[l*experts+e] = from_model(model,l,e).view;
        }
        for (Gpu* g : {&vii,&local}) {
            HY4_HIP(hipSetDevice(g->queue.device));
            upload(g->views.p,table.data(),table.size()*sizeof(ExpertView));
            if (!placement.expert_profile.empty()) verify_views(g->views.p,table);
        }
    }
    ~Impl() { (void)hipSetDevice(1); }

    void stream(const Schedule& a, int l, int k) {
        auto m = vii.begin(l,k,a.peer,vii.x.p,gains,vii.out.p);
        auto s = vii.queue.s;
        size_t bytes = k*dim*sizeof(float);
        HY4_HIP(hipMemcpyAsync(vii.x.p,input,bytes,hipMemcpyHostToDevice,s));
        gpu_tiles(m,a.hot_tiles,s);
        for (size_t i = 0; i < a.packets.size(); ++i) {
            auto& slot = slots[i%2];
            const auto& packet = a.packets[i];
            slot.copy(packet,table.data()+l*experts,dma.s,i>=2);
            slot.uploaded.wait(s);
            m.views = nullptr;
            m.weights = slot.weights.p;
            m.jobs = vii.jobs.p+packet.start;
            gpu_tiles(m,packet.tiles,s);
            slot.consumed.record(s);
        }
        gpu_reduce(m,k,s);
        HY4_HIP(hipMemcpyAsync(peer,vii.out.p,bytes,hipMemcpyDeviceToHost,s));
        sync(s);
    }

    void residual(const Schedule& a, int l, int k) {
        MoE m{nullptr,a.cpu.jobs.data(),input,gains,mid.data(),part.data(),out.data(),
              nullptr,table.data()+l*experts};
        cold[l].grouped(a.cpu.jobs,k,m,a.offsets,a.mask.data());
    }

    void crossover(int l) {
        // Identical frozen router, gains and latent prefixes. Include staging,
        // both DMA directions, both GEMMs and reduction; exclude scheduling.
        for (int k : {128,256,512,1024}) {
            Schedule a(k,ids.data(),placement.owner[l-1],Policy::cpu,true);
            Schedule b(k,ids.data(),placement.owner[l-1],Policy::stream,true);
            if (!a.cold || a.cpu.hits != b.peer.hits) throw std::logic_error("empty/mismatched sweep");
            auto cpu = [&] { auto t = Clock::now(); residual(a,l,k); return elapsed(t); };
            auto gpu = [&] { auto t = Clock::now(); stream(b,l,k); return elapsed(t); };
            cpu(); gpu();
            double ct[2], gt[2], err = 0, norm = 0, peak = 0;
            for (int i : {0,1}) {
                if (i == 0) { ct[i] = cpu(); gt[i] = gpu(); }
                else { gt[i] = gpu(); ct[i] = cpu(); }
                for (int d = 0; d < k*dim; ++d) {
                    double diff = double(out[d])-peer[d];
                    if (!std::isfinite(diff)) throw std::runtime_error("nonfinite cold output");
                    peak = std::max(peak,std::abs(diff));
                    err += diff*diff;
                    norm += double(out[d])*out[d];
                }
            }
            if (!(norm > 0) || std::sqrt(err/norm)>5e-5) throw std::runtime_error("cold parity");
            std::cout << "{\"B\":" << k << ",\"cold\":" << a.cold << ",\"hits\":" << a.cpu.hits
                      << ",\"panel_bytes\":" << b.streamed*sizeof(Expert)
                      << ",\"avx2_us\":[" << ct[0] << ',' << ct[1]
                      << "],\"vii_us\":[" << gt[0] << ',' << gt[1] << "],\"max_abs\":" << peak
                      << ",\"rel_l2\":" << std::sqrt(err/norm) << "}\n";
        }
        HY4_HIP(hipSetDevice(0));
    }

    void run(const Run& r, int l, const float* logits, const float* x, float* merged, bool sweep,
             const std::function<void()>& shared) {
        auto start = Clock::now();
        int k = r.k;
        size_t bytes = k*dim*sizeof(float);
        HY4_HIP(hipMemcpyAsync(router,logits,k*experts*sizeof(float),hipMemcpyDeviceToHost,r.s));
        HY4_HIP(hipMemcpyAsync(input,x,bytes,hipMemcpyDeviceToHost,r.s));
        sync(r.s);
        stats.ready_us += elapsed(start); // prior queued owner work plus D2H
        start = Clock::now();
        // The shared FFN only needs the normalized input. Let the owner
        // stream produce it while we plan and run the routed experts.
        shared();
        for (int t = 0; t < k; ++t)
            choose(router+t*experts,bias[l],ids.data()+t*routes,gains+t*routes);
        if (sweep) {
            if (placement.cold_format == ColdFormat::mixedbit)
                throw std::invalid_argument("stream crossover requires W4");
            if (k != 1024) throw std::invalid_argument("sweep needs 1024 rows");
            crossover(l);
            start = Clock::now();
        }
        Schedule a(k,ids.data(),placement.owner[l-1],policy);
        stats.cold += a.cold;
        stats.streamed += a.streamed;
        stats.hits[0] += a.local.hits;
        stats.hits[1] += a.peer.hits;
        stats.hits[2] += a.cpu.hits;
        auto m = local.begin(l,k,a.local,x,gains,merged);
        gpu_tiles(m,int(a.local.jobs.size()),local.queue.s);
        gpu_reduce(m,k,local.queue.s);
        auto feeder = std::async(std::launch::async,[&] {
            bind_feeder();
            stream(a,l,k);
        });
        auto cpu = Clock::now();
        residual(a,l,k);
        stats.cpu_us += elapsed(cpu);
        auto wait = Clock::now();
        feeder.get();
        stats.peer_wait_us += elapsed(wait);
        for (int i = 0; i < k*dim; ++i) peer[i] += out[i];
        HY4_HIP(hipMemcpyAsync(local.x.p,peer,bytes,hipMemcpyHostToDevice,r.s));
        sync(local.queue.s);
        add_shard(local.x.p,merged,k,r.s);
        sync(r.s);
        stats.moe_us += elapsed(start);
    }
};

Dispatch::Dispatch(Weights w, int k, int first, int end, Policy m, Stats& stats)
    : p(std::make_unique<Impl>(w,k,first,end,m,stats)) {}
Dispatch::~Dispatch() = default;
void Dispatch::rebind(const Model& model) { p->bind(model,1,layers); }
void Dispatch::run(const Run& r, int l, const float* logits, const float* x, float* y, bool sweep,
                   const std::function<void()>& shared) {
    p->run(r,l,logits,x,y,sweep,shared);
}
} // namespace hy4::prefill
