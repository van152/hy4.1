#include "dispatch.hpp"
#ifdef HY4_TURBO_HIP
#include "turbo.hpp"
#endif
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
    Buffer<Expert> weights;
    explicit Slot(Expert* view) : weights(panel,view) {}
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
    Buffer<QuantExpertView> qtable{layers*experts};
    bool compact = false;
    Buffer<Job> jobs;
    Pinned packed;
    Floats x, gains, scratch;
    int tile;
    // Diagnostic spans overlap across devices and the CPU; not additive.
    bool profile = std::getenv("HY4_PP_PROFILE");
    hipEvent_t marks[4]{};
    double upload_us = 0, compute_us = 0, download_us = 0;
    void mark(int i) {
        if (profile) HY4_HIP(hipEventRecord(marks[i],queue.s));
    }
    void collect(int k, bool last) {
        if (!profile) return;
        HY4_HIP(hipSetDevice(queue.device));
        auto span = [&](int i) {
            float ms;
            HY4_HIP(hipEventElapsedTime(&ms,marks[i],marks[i+1]));
            return 1000.*ms;
        };
        upload_us += span(0);
        compute_us += span(1);
        if (queue.device) download_us += span(2);
        if (last) {
            std::cerr << "gpu" << queue.device << "[stage,moe,read]="
                      << upload_us/k << "," << compute_us/k << "," << download_us/k << " ";
            upload_us = compute_us = download_us = 0;
        }
    }
    Gpu(int d, int k, int rows)
        : queue(d), jobs(k*routes), packed(k*routes*sizeof(Job)),
          x(k*dim), gains(k*routes),
          scratch(d ? std::max(2*std::min(k,rows)*routes*dim,
                               k >= tile_rows ? int(128*2*routes*dim+2*panel*sizeof(Expert)/sizeof(float)) : 0)
                    : std::max(k*Memory::row_floats,2*std::min(k,rows)*routes*dim+phase_floats)),
          tile(rows) {
        if (profile) for (auto& event : marks) HY4_HIP(hipEventCreate(&event));
    }
    ~Gpu() {
        if (profile) {
            (void)hipSetDevice(queue.device);
            for (auto event : marks) if (event) (void)hipEventDestroy(event);
        }
    }

    MoE begin(int l, int k, const Schedule::Station& station, const float* input,
              const float* scale, float* result, const uint8_t* qt = nullptr,
              const std::byte* mapped_jobs = nullptr, const float* mapped_gains = nullptr) {
        HY4_HIP(hipSetDevice(queue.device));
        auto s = queue.s;
        mark(0);
        if (!station.jobs.empty()) {
            size_t bytes = station.jobs.size()*sizeof(Job);
            size_t extra = station.rows.size()*sizeof(uint32_t);
            if (bytes+extra > packed.size()) throw std::logic_error("resident job staging");
            std::memcpy(packed.data(),station.jobs.data(),bytes);
            if (extra) std::memcpy(packed.data()+bytes,station.rows.data(),extra);
            bytes += extra;
            if (mapped_jobs) pull_packet(jobs.p,mapped_jobs,bytes,s);
            else HY4_HIP(hipMemcpyAsync(jobs.p,packed.data(),bytes,hipMemcpyHostToDevice,s));
        }
        if (mapped_gains) pull_packet(gains.p,mapped_gains,k*routes*sizeof(float),s);
        else HY4_HIP(hipMemcpyAsync(gains.p,scale,k*routes*sizeof(float),hipMemcpyHostToDevice,s));
        auto part = scratch.p+std::min(k,tile)*routes*dim;
        if (!station.packed()) HY4_HIP(hipMemsetAsync(part,0,std::min(k,tile)*routes*dim*sizeof(float),s));
        MoE m{nullptr,jobs.p,input,gains.p,scratch.p,part,result,nullptr,
              compact ? nullptr : views.p+l*experts};
        if (compact) {
            m.qviews = qtable.p+l*experts;
            m.qtype[0] = qt[0]; m.qtype[1] = qt[1]; m.qtype[2] = qt[2];
            m.batch = k;
        }
        return m;
    }

#ifdef HY4_TURBO_HIP
    void resident(MoE m, int k, const Schedule::Station& station) {
        auto s = queue.s;
        mark(1);
        if (station.packed()) {
            const auto* rows = reinterpret_cast<const uint32_t*>(m.jobs+station.jobs.size());
            gpu_quant_live(m,int(station.jobs.size()),station.narrow[0],station.hits,rows,
                           size_t(2)*tile*routes*dim,s);
            mark(2);
            return;
        }
        int done = 0;
        for (int off = 0; off < k; off += tile) {
            int n = std::min(tile,k-off);
            int count = station.ends[off/tile]-done;
            if (off) HY4_HIP(hipMemsetAsync(m.part,0,n*routes*dim*sizeof(float),s));
            if (compact) {
                m.batch = n;
                gpu_quant_tiles(m,count,s,station.narrow[off/tile]);
            } else if (queue.device) peer_tiles(m,x.p+off*dim,n,count,s);
            else owner_tiles(m,count/2,s);
            gpu_reduce(m,n,s);
            done += count;
            m.jobs += count;
            m.x += n*dim;
            m.out += n*dim;
            m.gains += n*routes;
        }
        mark(2);
    }
#endif
};

// Gains come back in expert ID order, not score order. Spend the first
// part of the mass budget on DDR misses, the remainder on the global tail.
void trim(const Schedule::Owners& owner, const int* ids, float* gains, float cold, float total) {
    int order[routes];
    std::iota(order,order+routes,0);
    std::sort(order,order+routes,[&](int a,int b) {
        return gains[a] == gains[b] ? a < b : gains[a] < gains[b];
    });
    float mass = std::accumulate(gains,gains+routes,0.f), drop = 0;
    if (!(mass > 0)) return;
    for (int j : order) {
        if (drop+gains[j] > mass*cold || gains[j] >= .10f*mass) break;
        if (owner[ids[j]] == host) {
            drop += gains[j];
            gains[j] = 0.f;
        }
    }
    for (int j : order) {
        if (drop+gains[j] > mass*total || gains[j] >= .10f*mass) break;
        drop += gains[j];
        gains[j] = 0.f;
    }
    for (int j = 0; j < routes; ++j) gains[j] *= mass/(mass-drop);
}

// A cold panel used by fewer than eight rows cannot fill one AVX tile.
// Spend a separate, bounded fraction of the remaining mass on those
// panels only. Never remove the top route or a quarter of the row.
void trim_rare(const Schedule::Owners& owners, const int* counts, const int* ids,
               float* gains, float cap) {
    float mass = std::accumulate(gains,gains+routes,0.f);
    if (!(mass > 0)) return;
    int strongest = int(std::max_element(gains,gains+routes)-gains);
    float drop = 0;
    for (;;) {
        int next = -1;
        for (int j = 0; j < routes; ++j) {
            if (!gains[j] || j == strongest || owners[ids[j]] != host ||
                counts[ids[j]] >= max_batch || gains[j] >= .25f*mass) continue;
            if (next < 0 || gains[j] < gains[next]) next = j;
        }
        if (next < 0 || drop+gains[next] > cap*mass) break;
        drop += gains[next];
        gains[next] = 0;
    }
    if (drop) for (int j = 0; j < routes; ++j) gains[j] *= mass/(mass-drop);
}

float budget(const char* key, float fallback) {
    auto arg = std::getenv(key);
    if (!arg) return fallback;
    char* end;
    float value = std::strtof(arg,&end);
    if (end == arg || *end || !(value >= 0.f && value < 1.f))
        throw std::invalid_argument(string(key)+": expected fraction in [0,1)");
    return value;
}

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
    bool enabled;
    struct Limits {
        cold::GatePolicy gate;
        float cold, tail, rare;
    };
    Limits normal{cold::prefill_policy(),budget("HY4_PP_COLD",0.f),
                  budget("HY4_PP_TAIL",0.f),budget("HY4_PP_RARE",0.f)};
    // Large W4/Q8 prefill: mild tail pruning with zero rare-route drop and
    // >=10% route protection. Set HY4_PP_COLD=0 HY4_PP_TAIL=0 for exact.
    Limits bulk{std::getenv("HY4_PP_GATE") ? normal.gate : cold::GatePolicy{41,7},
                budget("HY4_PP_COLD",.20f),budget("HY4_PP_TAIL",.25f),budget("HY4_PP_RARE",0.f)};
    bool trace = std::getenv("HY4_PP_TRACE") || std::getenv("HY4_PP_PROFILE");
    static int resident_tile(bool turbo, Policy mode) {
#ifdef HY4_TURBO_HIP
        if (turbo && mode != Policy::stream) return tile_rows;
#else
        (void)turbo;
        (void)mode;
#endif
        return device_rows;
    }
    Policy policy;
    Stats& stats;
    const Placement& placement;
    vector<ExpertView> table;
    vector<QuantExpertView> qtable;
    std::array<std::array<uint8_t,3>,layers> qtypes{};
    target::ColdDispatch cold[layers];
    float bias[layers][experts];
    vector<float> mid, part, out;
    vector<int> ids;
    Pinned host_data;
    float *router, *input, *gains, *peer;
    Gpu local;
    Fence partials_ready, consumed, merged_ready;
    bool outstanding = false;
    Gpu vii;
    Fence peer_ready;
    Queue dma{1};
    float* mapped_cpu = nullptr;
    // Wide turbo batches run all misses on CPU. Only a short (<128)
    // reference tail can stream panels, so borrow the unused end of VII's arena.
    Expert* slot_view(int k, int i) {
        if (k < tile_rows || vii.tile != tile_rows) return nullptr;
        return reinterpret_cast<Expert*>(vii.scratch.p+128*2*routes*dim)+i*panel;
    }
    Slot slots[2];

    Impl(Weights w, int k, int first, int end, Policy mode, Stats& counters, bool turbo)
        : enabled(turbo), policy(mode), stats(counters), placement(w.m.placement()), table(layers*experts),
          qtable(layers*experts),
          part((turbo && placement.cold_format == ColdFormat::w4 && bulk.gate.up_rows ? std::min(k,tile_rows) : k)*routes*dim),
          out(k*dim), ids(k*routes),
          host_data(k*(experts+2*dim+routes)*sizeof(float)),
          local(0,k,resident_tile(turbo,mode)),
          vii(1,k,local.tile), slots{Slot(slot_view(k,0)),Slot(slot_view(k,1))} {
        if (placement.cold_format == ColdFormat::mixedbit) {
            if (policy == Policy::stream) throw std::invalid_argument("cannot stream HYCB as W4");
            policy = Policy::cpu;
        }
        router = reinterpret_cast<float*>(host_data.data());
        input = router+k*experts;
        gains = input+k*dim;
        peer = gains+k*routes;
        HY4_HIP(hipSetDevice(0));
#ifdef HY4_TURBO_HIP
        if (enabled && k >= 128 && enable_peer_access(1,0)) {
            void* alias;
            HY4_HIP(hipHostGetDevicePointer(&alias,host_data.data(),0));
            mapped_cpu = static_cast<float*>(alias)+(peer-router);
        }
#endif
        for (int l = std::max(first,1); l < end; ++l) {
            auto name = "model.layers."+to_string(l)+".mlp.gate.e_score_correction_bias";
            download(bias[l],w.fp(name,experts),sizeof(bias[l]));
        }
        if (placement.cold_format == ColdFormat::gguf_q) {
            local.compact = vii.compact = true;
            for (int l = 1; l < layers; ++l) qtypes[l] = w.c.expert_qtype(l);
        }
        bind(w.m,first,end);
    }

    void bind(const Model& model, int first, int end) {
        if (placement.cold_format == ColdFormat::gguf_q) {
            for (int l = std::max(first,1); l < end; ++l) {
                cold[l].bind(model,l);
                for (int e = 0; e < experts; ++e) qtable[l*experts+e] = from_model_quant(model,l,e);
            }
            for (Gpu* g : {&vii,&local}) {
                HY4_HIP(hipSetDevice(g->queue.device));
                upload(g->qtable.p,qtable.data(),qtable.size()*sizeof(QuantExpertView));
            }
            return;
        }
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
    ~Impl() {
        // A failed lookahead may have left the final host read in flight.
        if (outstanding) {
            (void)hipSetDevice(0);
            (void)hipEventSynchronize(merged_ready.event);
        }
        (void)hipSetDevice(1);
        // An exception can bypass the normal event waits. Do not release
        // any mapped staging slot while the peer may still be using it.
        if (input_map) (void)hipStreamSynchronize(vii.queue.s);
    }

    Event gate_ready;
    std::byte* gate_map[2]{};
    const std::byte *input_map = nullptr, *job_map = nullptr;

    void map_peer() {
        if (input_map) return;
        auto alias = [](const Pinned& storage) {
            void* mapped;
            HY4_HIP(hipHostGetDevicePointer(&mapped,storage.data(),0));
            return static_cast<std::byte*>(mapped);
        };
        for (int i : {0,1}) gate_map[i] = alias(slots[i].stage);
        job_map = alias(vii.packed);
        input_map = alias(host_data);
    }

    void submit_gate(const Schedule& a, int l, GatePlan pick, Stream s) {
        // Borrow both idle W4 staging slots, never their packed format.
        // Slot 0: whole gate/up pairs sized by format, then Job metadata.
        // Slot 1: any remaining pairs. The return reuses slot 0 in order.
        const GQuant type = GQuant(qtypes[l][0]);
        const int split = GatePlan::slot_capacity(type);
        const int width = gq_tensor_bytes(type);
        const int left = std::min(split,pick.groups);
        const size_t bytes = pick.groups*2*width, first = left*2*width;
        const size_t meta = pick.jobs*sizeof(Job);
        const size_t result = size_t(pick.jobs)*max_batch*2*dim*sizeof(float);
        if (first+meta > slots[0].stage.size() || bytes-first > slots[1].stage.size() ||
            result > slots[0].stage.size() ||
            bytes+meta+result > size_t(2*tile_rows*routes*dim)*sizeof(float))
            throw std::logic_error("insufficient host gate staging");
        auto table = qtable.data()+l*experts;
        auto header = slots[0].stage.data()+first;
        for (int i = 0; i < pick.groups; ++i) {
            for (int j = a.offsets[i]; j < a.offsets[i+1]; ++j) {
                Job job = a.cpu.jobs[j];
                job.expert = i; // local to this submission; do not mutate a
                std::memcpy(header+j*sizeof(Job),&job,sizeof(Job));
            }
        }
        // Independent fixed-size ranges provide enough parallel copies even
        // when there are just a few large CPU panels.
        constexpr int ranges = 16;
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < pick.groups*2*ranges; ++b) {
            int e = b/(2*ranges), part = b/ranges%2, off = b%ranges*(width/ranges);
            auto v = table[a.cpu.jobs[a.offsets[e]].expert];
            auto dst = slots[e/split].stage.data()+(e%split*2+part)*width;
            std::memcpy(dst+off,(part ? v.up : v.gate)+off,width/ranges);
        }
        // Keep all transfers on the compute queue. Interleaved SDMA copies
        // caused periodic stalls on this peer. The normal resident pass
        // reclaims scratch only after this stream has returned the results.
        auto raw = reinterpret_cast<std::byte*>(vii.scratch.p);
        pull_packet(raw,gate_map[0],first,s);
        if (bytes > first) pull_packet(raw+first,gate_map[1],bytes-first,s);
        pull_packet(raw+bytes,gate_map[0]+first,meta,s);
        auto out = reinterpret_cast<float*>(raw+bytes+meta);
        host_gate(type,reinterpret_cast<uint8_t*>(raw),reinterpret_cast<Job*>(raw+bytes),
                  vii.x.p,out,pick.jobs,s);
        pull_packet(gate_map[0],out,result,s);
        gate_ready.record(s);
        stats.gate_groups += pick.groups;
        stats.gate_hits += pick.hits;
        stats.gate_bytes += bytes+meta+result;
    }

    void stream(const Schedule& a, int l, int k, const float* inputs, bool async = false,
                const GatePlan* gate = nullptr) {
        // Only resident turbo batches can bypass the host readback. The
        // streamed and crossover paths still need the original host result.
        bool direct = async && mapped_cpu;
        auto s = vii.queue.s;
        size_t bytes = k*dim*sizeof(float);
        if (gate) {
            HY4_HIP(hipSetDevice(1));
            map_peer();
            auto host = reinterpret_cast<const float*>(input_map);
            pull_packet(vii.x.p,host+(inputs-router),bytes,s);
            if (gate->groups) submit_gate(a,l,*gate,s);
        }
        auto m = vii.begin(l,k,a.peer,vii.x.p,gains,direct ? local.x.p : vii.x.p,qtypes[l].data(),
                           gate ? job_map : nullptr,
                           gate ? reinterpret_cast<const float*>(input_map)+(gains-router) : nullptr);
        if (!gate) HY4_HIP(hipMemcpyAsync(vii.x.p,inputs,bytes,hipMemcpyHostToDevice,s));
#ifdef HY4_TURBO_HIP
        if (async) {
            vii.resident(m,k,a.peer);
            if (!direct) HY4_HIP(hipMemcpyAsync(peer,vii.x.p,bytes,hipMemcpyDeviceToHost,s));
            vii.mark(3);
            if (direct) peer_ready.record(s);
            return;
        }
#endif
        if (m.qviews) gpu_quant_tiles(m,a.hot_tiles,s);
        else gpu_tiles(m,a.hot_tiles,s);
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
        HY4_HIP(hipMemcpyAsync(peer,vii.x.p,bytes,hipMemcpyDeviceToHost,s));
        if (!async) sync(s);
    }

    void residual(const Schedule& a, int l, int k, const float* inputs, float* result,
                  cold::GatePolicy gate = {}, int offset = 0, int submitted = 0,
                  const std::function<void()>& issue = {}, bool reuse = false) {
        // The grouped gate pass consumes FP32 mid into Q8 before Down writes
        // any part. The reference path needs both arrays simultaneously.
        bool grouped = gate.up_rows != 0 && placement.cold_format == ColdFormat::w4;
        if (grouped && a.cpu.hits > packed_routes) {
            // An unusually cold layer can exceed the packed arena. Split
            // the CPU pass only; the owner and peer jobs are already queued.
            for (int t = 0; t < k; t += tile_rows) {
                int n = std::min(k-t,tile_rows);
                Schedule block(n,ids.data()+t*routes,placement.owner[l-1],Policy::cpu,
                               true,gains+t*routes);
                residual(block,l,n,inputs,result,gate,t);
            }
            return;
        }
        float* active = grouped ? part.data() : nullptr;
        if (reuse && placement.cold_format == ColdFormat::gguf_q)
            active = spare_mid(part.data(),part.size(),k);
        if (!active) {
            mid.resize(k*routes*dim);
            active = mid.data();
        }
        MoE m{nullptr,a.cpu.jobs.data(),inputs+offset*dim,gains+offset*routes,
              active,part.data(),result+offset*dim,
              nullptr,placement.cold_format == ColdFormat::gguf_q ? nullptr : table.data()+l*experts};
        if (placement.cold_format == ColdFormat::gguf_q) {
            m.qviews = qtable.data()+l*experts;
            m.qtype[0] = qtypes[l][0]; m.qtype[1] = qtypes[l][1]; m.qtype[2] = qtypes[l][2];
        }
        if (submitted || issue) {
            cpu_grouped_q(m,a.offsets,a.mask.data(),k,submitted,[&] {
                gate_ready.finish();
                return reinterpret_cast<const float*>(slots[0].stage.data());
            },issue);
        } else if (grouped)
            cold::gate_grouped(m,a.offsets,a.mask.data(),k,gate);
        else cold[l].grouped(a.cpu.jobs,k,m,a.offsets,a.mask.data());
    }

    void crossover(int l) {
        // Identical frozen router, gains and latent prefixes. Include staging,
        // both DMA directions, both GEMMs and reduction; exclude scheduling.
        for (int k : {128,256,512,1024}) {
            Schedule a(k,ids.data(),placement.owner[l-1],Policy::cpu,true);
            Schedule b(k,ids.data(),placement.owner[l-1],Policy::stream,true);
            if (!a.cold || a.cpu.hits != b.peer.hits) throw std::logic_error("empty/mismatched sweep");
            auto cpu = [&] { auto t = Clock::now(); residual(a,l,k,input,out.data()); return elapsed(t); };
            auto gpu = [&] { auto t = Clock::now(); stream(b,l,k,input); return elapsed(t); };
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

    void stage(const Run& r, const float* logits, const float* x, int row) {
        if (row < 0 || row+r.k > int(ids.size()/routes))
            throw std::logic_error("invalid prefill staging");
        HY4_HIP(hipMemcpyAsync(router+row*experts,logits,r.k*experts*sizeof(float),hipMemcpyDeviceToHost,r.s));
        HY4_HIP(hipMemcpyAsync(input+row*dim,x,r.k*dim*sizeof(float),hipMemcpyDeviceToHost,r.s));
    }

    void run(const Run& r, int l, const float* logits, const float* x, float* merged, bool sweep,
             const std::function<void()>& shared, bool wide,
             const std::function<void()>& ahead, bool final, int staged) {
        auto start = Clock::now();
        int k = r.k;
        size_t bytes = k*dim*sizeof(float);
        if (staged < 0) {
            stage(r,logits,x,0);
            sync(r.s);
            staged = 0;
        } else {
            if (k != device_rows || (staged != 0 && staged != k) || int(ids.size()) < 2*k*routes)
                throw std::logic_error("invalid staged half");
            // The prior merge already fenced the readback on r.s. Local
            // experts must not overwrite merged until the previous half's
            // routed up-projection consumes it. No CPU wait is necessary.
            consumed.record(r.s);
            consumed.join(local.queue.s);
        }
        stats.ready_us += elapsed(start); // blocking portion only
        const float* inputs = input+staged*dim;
        start = Clock::now();
        // Owner attention has retired (its scratch is now local MoE storage).
        // Launch shared MLP before host routing; neither shard depends on it.
        shared();
        bool turbo = enabled && k >= 128 && !sweep;
        // A short final chunk can still enter turbo (128..device_rows-1).
        // Keep the instruction and generation boundary on all selected routes
        // without splitting the batch or changing reusable prefix tiles.
        const int trim_rows = final ? std::max(0,k-16) : k;
        const auto& limits = wide ? bulk : normal;
        const auto& owners = placement.owner[l-1];
        std::exception_ptr failure;
        #pragma omp parallel for if(turbo)
        for (int t = 0; t < k; ++t) {
            try {
                choose(router+(staged+t)*experts,bias[l],ids.data()+t*routes,gains+t*routes);
                if (turbo && t < trim_rows) trim(owners,ids.data()+t*routes,gains+t*routes,limits.cold,limits.tail);
            } catch (...) {
                #pragma omp critical
                failure = std::current_exception();
            }
        }
        if (failure) std::rethrow_exception(failure);
        int counts[experts]{};
        if (turbo && limits.rare > 0) {
            for (int j = 0; j < k*routes; ++j)
                if (gains[j]) ++counts[ids[j]];
            #pragma omp parallel for
            for (int t = 0; t < trim_rows; ++t)
                trim_rare(owners,counts,ids.data()+t*routes,gains+t*routes,limits.rare);
        }
        if (sweep) {
            if (local.tile == tile_rows)
                throw std::invalid_argument("crossover requires HY4_PP_TURBO=0");
            if (placement.cold_format != ColdFormat::w4)
                throw std::invalid_argument("stream crossover requires W4");
            if (k != 1024) throw std::invalid_argument("sweep needs 1024 rows");
            crossover(l);
            start = Clock::now();
        }
        bool paired = false;
#ifdef HY4_TURBO_HIP
        paired = turbo;
#endif
        const bool pack = r.agent_pair && paired && local.compact && local.tile == tile_rows &&
                          mapped_cpu && k == device_rows;
        Schedule a(k,ids.data(),owners,turbo && policy == Policy::split ? Policy::cpu : policy,
                   false,turbo ? gains : nullptr,paired,local.compact,pack,
                   turbo && limits.rare > 0 ? counts : nullptr);
        if (a.local.jobs.size() > size_t(k*routes)) throw std::logic_error("owner job capacity");
        for (const auto* s : {&a.local,&a.peer}) if (s->packed()) {
            ++stats.live_tiles;
            stats.saved_jobs += s->separate-s->jobs.size();
        }
        if (trace) stats.schedule_us += elapsed(start);
        stats.cold += a.cold;
        stats.streamed += a.streamed;
        stats.hits[0] += a.local.hits;
        stats.hits[1] += a.peer.hits;
        stats.hits[2] += a.cpu.hits;
        auto m = local.begin(l,k,a.local,x,gains,merged,qtypes[l].data());
#ifdef HY4_TURBO_HIP
        if (paired) local.resident(m,k,a.local);
        else
#endif
        {
            if (m.qviews) gpu_quant_tiles(m,int(a.local.jobs.size()),local.queue.s);
            else gpu_tiles(m,int(a.local.jobs.size()),local.queue.s);
            gpu_reduce(m,k,local.queue.s);
        }
        // The next VII pass may overwrite local.x, and the next CPU pass
        // may overwrite peer. Both are inputs to the previous merge. Routing
        // and submission of local work above touch neither of those buffers.
        if (outstanding) {
            HY4_HIP(hipEventSynchronize(merged_ready.event));
            outstanding = false;
        }
        // With no panel DMA to feed, queue the entire VII pass including
        // readback before entering OpenMP. No extra thread on core zero.
        std::future<void> feeder;
        GatePlan pick;
        if (turbo && !a.streamed) {
            bool assist = r.agent_pair && local.compact && mapped_cpu && k == device_rows &&
                          vii.tile == tile_rows && qtypes[l][0] == qtypes[l][1];
            if (assist) pick = GatePlan::choose(a,GQuant(qtypes[l][0]));
            stream(a,l,k,inputs,true,assist ? &pick : nullptr);
        } else feeder = std::async(std::launch::async,[&] {
            bind_feeder();
            stream(a,l,k,inputs);
        });
        std::function<void()> issue;
        if (ahead) {
            // The next attention tile may recycle local mid/part, but not
            // this half's shared result or its reduced expert output.
            HY4_HIP(hipSetDevice(0));
            partials_ready.record(local.queue.s);
            partials_ready.join(r.s);
            if (r.agent_bulk && r.agent_pair && local.compact && mapped_cpu &&
                turbo && !a.streamed && !trace && !a.cpu.jobs.empty()) {
                // The next D2H writes the other half of host_data. Submit
                // it on the same thread and stream as the serial path.
                issue = [&] {
                    DeviceGuard restore;
                    HY4_HIP(hipSetDevice(0));
                    ahead();
                };
            } else ahead();
            HY4_HIP(hipSetDevice(1));
        }
        auto begin = Clock::now();
        // The unused pinned readback is now the CPU partial. Both buffers
        // remain live through the merge on r.s, including recursive tiles.
        bool direct = turbo && !a.streamed && mapped_cpu;
        residual(a,l,k,inputs,direct ? peer : out.data(),turbo ? limits.gate : cold::GatePolicy{},
                 0,pick.groups,issue,r.agent_reuse);
        auto cold_us = elapsed(begin);
        if (feeder.valid()) feeder.get();
        else {
            if (!direct || trace) sync(vii.queue.s);
            HY4_HIP(hipSetDevice(0));
            if (direct) peer_ready.join(r.s);
        }
        if (trace) {
            stats.cpu_us += cold_us;
            stats.peer_us += elapsed(begin)-cold_us;
        }
        begin = Clock::now();
        // Only on the steady-state, equal-half pipeline: acquire the next
        // D2H and peer writes BEFORE the merge. partials_ready already
        // ordered local work before ahead() on r.s. The routed projection
        // follows the merge on r.s; consumed prevents early output reuse.
        const bool defer = direct && local.compact && ahead && k == device_rows &&
                           staged >= 0 && !trace;
        if (direct) {
            if (defer) sync(r.s);
            else sync(local.queue.s);
            merge_shards(merged,local.x.p,mapped_cpu,true,k,r.s);
        } else {
            #pragma omp parallel for if(turbo)
            for (int i = 0; i < k*dim; ++i) peer[i] += out[i];
            HY4_HIP(hipMemcpyAsync(local.x.p,peer,bytes,hipMemcpyHostToDevice,r.s));
            sync(local.queue.s);
            add_shard(local.x.p,merged,k,r.s);
        }
        if (defer) {
            merged_ready.record(r.s);
            outstanding = true;
        } else sync(r.s);
        stats.moe_us += elapsed(start);
        if (trace) stats.merge_us += elapsed(begin);
        if (paired && !a.streamed && local.profile) {
            vii.collect(k,l == layers-1);
            local.collect(k,l == layers-1);
        }
    }
};

Dispatch::Dispatch(Weights w, int k, int first, int end, Policy m, Stats& stats, bool turbo)
    : p(std::make_unique<Impl>(w,k,first,end,m,stats,turbo)) {}
Dispatch::~Dispatch() = default;
void Dispatch::rebind(const Model& model) { p->bind(model,1,layers); }
int Dispatch::tile_size() const { return p->local.tile; }
float* Dispatch::scratch() { return p->local.scratch.p; }
void Dispatch::stage(const Run& r, const float* logits, const float* x, int row) {
    p->stage(r,logits,x,row);
}
void Dispatch::run(const Run& r, int l, const float* logits, const float* x, float* y, bool sweep,
                   const std::function<void()>& shared, bool wide,
                   const std::function<void()>& ahead, bool final, int staged) {
    p->run(r,l,logits,x,y,sweep,shared,wide,ahead,final,staged);
}
} // namespace hy4::prefill
