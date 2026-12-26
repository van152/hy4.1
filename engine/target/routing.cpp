#include "runtime.hpp"
#include "cold.hpp"
#include "decode.hpp"
#include <cmath>
#include <cstdlib>
#include <numeric>

namespace hy4::target {
namespace {
constexpr int n = max_batch*dim;
constexpr int nr = max_batch*routes;
constexpr int cpu = 2;

} // namespace

Resident from_model(const Model& m, int layer, int id) {
    auto p = "model.layers."+to_string(layer)+".mlp.experts.";
    auto a = m.weight(p+"gate_up_proj_packed",id);
    auto b = m.weight(p+"down_proj_packed",id);
    int d = a.values.device;
    if (d != m.placement().owner.at(layer-1).at(id) || d != b.values.device ||
        d != a.scales.device || d != b.scales.device)
        throw std::runtime_error("split expert");
    return {d,{reinterpret_cast<const uint32_t (*)[dim/8]>(a.values.data),
               reinterpret_cast<const uint16_t (*)[dim/128]>(a.scales.data),
               reinterpret_cast<const uint32_t (*)[dim/8]>(b.values.data),
               reinterpret_cast<const uint16_t (*)[dim/128]>(b.scales.data)}};
}

namespace {
// Remote A0: [x | gains | jobs]. Local B25: [CPU result | gains | jobs];
// the two packets use disjoint pinned ranges until their streams retire.
constexpr size_t packet_bytes = (n+nr)*sizeof(float)+nr*sizeof(Job);
struct Device {
    int id;
    Buffer<ExpertView> table;
    Buffer<std::byte> packet{packet_bytes};
    Floats mid{n*routes}, part{n*routes}, out{n};
    hipEvent_t begin{}, end{};
    explicit Device(int d) : id(d), table(layers*experts) {
        HY4_HIP(hipEventCreate(&begin));
        HY4_HIP(hipEventCreate(&end));
    }
    ~Device() {
        (void)hipSetDevice(id);
        (void)hipEventDestroy(end);
        (void)hipEventDestroy(begin);
    }

    void launch(const Run& r, int layer, const Plan& plan, float* staging,
                const float* local_x, float* merged, Stream s, bool residual = false) {
        int inputs = local_x && !residual ? 0 : r.k*dim;
        int floats = inputs+r.k*routes;
        size_t job_bytes = plan.jobs.size()*sizeof(Job);
        std::memcpy(staging+floats,plan.jobs.data(),job_bytes);
        r.copy(packet.p,staging,floats*sizeof(float)+job_bytes,hipMemcpyHostToDevice,s,inputs != 0);
        auto base = reinterpret_cast<const float*>(packet.p);
        auto jobs = reinterpret_cast<const Job*>(base+floats);
        if (r.profile) HY4_HIP(hipEventRecord(begin,s));
        gpu_moe(plan,{nullptr,jobs,local_x ? local_x : base,base+inputs,mid.p,part.p,merged,
                      nullptr,table.p+layer*experts},s);
        if (r.profile) HY4_HIP(hipEventRecord(end,s));
    }

    void record(Profile& profile) {
        float ms;
        HY4_HIP(hipEventElapsedTime(&ms,begin,end));
        profile.gpu_us[id] += 1000.*ms;
    }
};

float route_fraction(const char* key, float fallback, bool allow_auto = false) {
    const char* text = std::getenv(key);
    if (!text) return fallback;
    if (allow_auto && !std::strcmp(text,"auto")) return -1.f;
    char* end;
    float fraction = std::strtof(text,&end);
    if (end == text || *end || !(fraction >= 0.f && fraction <= 1.f))
        throw std::invalid_argument(string(key)+": expected a fraction in [0,1]"+(allow_auto ? " or auto" : ""));
    return fraction;
}

int block_limit() {
    const char* text = std::getenv("HY4_BLOCK_NEW_COLD");
    if (!text) return -1;
    char* end;
    auto n = std::strtol(text,&end,10);
    if (end == text || *end || n < 0 || n > routes)
        throw std::invalid_argument("HY4_BLOCK_NEW_COLD: 0..16");
    return int(n);
}

struct Layer {
    float bias[experts];
    int slot[3][experts];

    // choose() emits expert-ID order, not descending gain. Credit both GPUs
    // first, then keep the strongest CPU routes until both limits hold.
    void prune(const int* ids, float* gains, float budget, float keep_gain) const {
        int cold[routes], count = 0;
        float total = 0, kept = 0;
        for (int j = 0; j < routes; ++j) {
            total += gains[j];
            if (slot[cpu][ids[j]] < 0) kept += gains[j];
            else cold[count++] = j;
        }
        std::sort(cold,cold+count,[&](int a, int b) {
            return gains[a] == gains[b] ? a < b : gains[a] > gains[b];
        });
        const float floor = total*(1.f-budget);
        const float protect = total*keep_gain;
        int i = 0;
        while (i < count && (kept == 0.f || kept < floor || gains[cold[i]] >= protect))
            kept += gains[cold[i++]];
        if (i == count) return;
        while (i < count) gains[cold[i++]] = 0.f;
        const float scale = total/kept;
        for (int j = 0; j < routes; ++j) gains[j] *= scale;
    }
};

void select_routes(const float* logits, const float* bias, int* ids, float* gains,
                   const int* cpu_slot = nullptr, const bool* paid = nullptr, int limit = routes) {
    float prob[experts], score[experts];
    int order[experts];
    std::iota(order,order+experts,0);
    for (int i = 0; i < experts; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite router logit");
        prob[i] = 1.f/(1.f+std::exp(-logits[i]));
        score[i] = prob[i]+bias[i];
        if (!std::isfinite(score[i])) throw std::runtime_error("nonfinite router score");
    }
    auto better = [&](int a,int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    };
    auto end = order+experts;
    if (limit < routes) {
        // Only the N strongest previously unpaid panels can possibly win.
        // Merge those with both GPUs and every paid panel before top-16.
        auto fresh = std::partition(order,end,[&](int id) {
            return cpu_slot[id] < 0 || paid[id];
        });
        auto keep = fresh+std::min<int>(limit,end-fresh);
        if (keep < order+routes) throw std::runtime_error("insufficient resident/paid experts");
        if (fresh != keep) std::partial_sort(fresh,keep,end,better);
        end = keep;
    }
    std::partial_sort(order,order+routes,end,better);
    std::sort(order,order+routes);
    float total = 0;
    for (int j = 0; j < routes; ++j) total += prob[order[j]];
    for (int j = 0; j < routes; ++j) {
        ids[j] = order[j];
        gains[j] = (prob[ids[j]]/(total+1.e-20f))*3.998f;
    }
}

} // namespace

void choose(const float* logits, const float* bias, int* ids, float* gains) {
    select_routes(logits,bias,ids,gains);
}

struct Routing::Impl {
    Weights weights;
    Topology topology;
    RouteFn observe;
    // E.g. .25/.05 drops at most 25% in total and no single route worth >=5%.
    const float budget = route_fraction("HY4_COLD_PRUNE",0.f,true);
    const float keep_gain = route_fraction("HY4_COLD_KEEP_GAIN",1.f);
    const int new_cold = block_limit();
    const bool single_queue = [] {
        auto q = std::getenv("GPU_MAX_HW_QUEUES");
        return q && !std::strcmp(q,"1");
    }();
    Layer map[layers];
    ColdDispatch cold[layers];
    vector<ExpertView> table;
    vector<float> mid, part;
    float out[n];
    Pinned bounce{sizeof(float)*(max_batch*experts+n)+2*packet_bytes};
    Device first{0};
    Queue copy{0}, hot{0};
    Fence latent, plans, hot_done, return_done;
    Queue remote{1};
    Fence peer_done, tail_latent, tail_plans;
    Device second{1};

    Impl(Weights w, PlacementFn place, RouteFn trace)
        : weights(w), topology(w.m.placement().topology), observe(std::move(trace)), table(layers*experts), mid(n*routes), part(n*routes) {
        if (place && w.m.placement().cold_format == ColdFormat::mixedbit)
            throw std::invalid_argument("mixedbit requires frozen model placement");
        HY4_HIP(hipSetDevice(0));
        for (int l = 1; l < layers; ++l) {
            auto name = "model.layers."+to_string(l)+".mlp.gate.e_score_correction_bias";
            int d = layer_device(topology,l);
            HY4_HIP(hipSetDevice(d));
            Weights local{w.c,w.m,d};
            download(map[l].bias,local.fp(name,experts),sizeof(map[l].bias));
        }
        bind(place);
    }

    void bind(const PlacementFn& place) {
        const auto& placement = weights.m.placement();
        const bool profiled = !placement.expert_profile.empty();
        std::array<size_t,2> resident{};
        for (int l = 1; l < layers; ++l) {
            int d = layer_device(topology,l);
            cold[l].bind(weights.m,l);
            for (int id = 0; id < experts; ++id) {
                auto a = cold[l].owns(id) ? Resident{host,{}} :
                         place ? place(l,id) : from_model(weights.m,l,id);
                int owner = a.device == host ? cpu : a.device;
                if (a.device < host || a.device > 1 || (!cold[l].owns(id) &&
                    (!a.view.gu || !a.view.down || !a.view.gu_scale || !a.view.down_scale)))
                    throw std::invalid_argument("invalid expert placement");
                if (topology == Topology::B25 && owner != cpu && owner != d)
                    throw std::invalid_argument("nonlocal B25 placement hook");
                if (owner != cpu) ++resident[owner];
                table[l*experts+id] = a.view;
                for (int d = 0; d < 3; ++d) map[l].slot[d][id] = owner == d ? id : -1;
            }
        }
        if (profiled && resident != placement.gpu_slots)
            throw std::runtime_error("profile owner count mismatch");
        for (auto* device : {&second,&first}) {
            HY4_HIP(hipSetDevice(device->id));
            vector<ExpertView> local(table.size());
            for (int l = 1; l < layers; ++l)
                for (int id = 0; id < experts; ++id)
                    if (map[l].slot[device->id][id] >= 0)
                        local[l*experts+id] = table[l*experts+id];
            upload(device->table.p,local.data(),local.size()*sizeof(ExpertView));
            if (profiled) verify_views(device->table.p,local);
        }
    }

    // No host routing, readback, peer or CPU fallback. The device table
    // contains nulls for every nonlocal expert, including host-resident IDs.
    void screen(const Run& r, int layer, const float* packet, float* merged) {
        int d = tail_device(topology);
        auto& local = d ? second : first;
        Weights w{weights.c,weights.m,d};
        auto bias = w.fp("model.layers."+to_string(layer)+".mlp.gate.e_score_correction_bias",experts);
        auto gains = reinterpret_cast<float*>(local.packet.p);
        auto jobs = reinterpret_cast<Job*>(gains+nr);
        gpu_hot(packet,bias,jobs,gains,
                {nullptr,nullptr,packet+r.k*experts,nullptr,local.mid.p,local.part.p,
                 merged,nullptr,local.table.p+layer*experts},r.k,r.s);
    }

    void apply(const Run& r, int layer, const float* packet, float* merged,
               const std::function<void()>& shared) {
        int ids[nr];
        auto router = reinterpret_cast<float*>(bounce.data());
        auto x = router+r.k*experts, gains = x+r.k*dim;
        auto local = router+max_batch*experts+packet_bytes/sizeof(float);
        auto peer = local+packet_bytes/sizeof(float);
        size_t bytes = r.k*dim*sizeof(float);
        int owner = layer_device(topology,layer);
        // With one hardware queue, cross-stream events serialize work that
        // is already ordered. Launch shared projection over host routing
        // immediately after the required router readback instead.
        const bool separate = r.overlap && (!single_queue || topology == Topology::B25);
        Stream dma = separate ? (owner ? remote.s : copy.s) : r.s;
        auto& published = owner ? tail_latent : latent;
        auto& routed = owner ? tail_plans : plans;
        if (separate) {
            // r.s joined the preceding layer's copies before this point.
            published.record(r.s);
            published.join(dma);
        }
        r.copy(router,packet,r.k*(experts+dim)*sizeof(float),hipMemcpyDeviceToHost,dma,true);
        if (separate) {
            routed.record(dma);
            shared(); // reads FFN input, never the packet or routed scratch
            r.wait(routed);
        } else {
            r.wait(r.s);
            if (r.overlap) shared();
        }

        const Layer& m = map[layer];
        auto start = Clock::now();
        float prune = budget;
        if (prune < 0.f) {
            // Morph publishes the new profile *after* rebind. Read the committed
            // name here: pruning prose cost more rejected rows than it saved.
            const auto& profile = weights.m.placement().expert_profile;
            prune = profile == "code" ? .25f : profile == "math" ? .15f : 0.f;
        }
        const bool reuse = new_cold >= 0 && r.k > 1 && VerifyBlock::active(r.stats);
        bool paid[experts]{};
        for (int b = 0; b < r.k; ++b) {
            int* row = ids+b*routes;
            float* gain = gains+b*routes;
            if (reuse && b) {
                select_routes(router+b*experts,m.bias,row,gain,m.slot[cpu],paid,new_cold);
            } else {
                choose(router+b*experts,m.bias,row,gain);
                if (prune) m.prune(row,gain,prune,keep_gain);
            }
            // A pruned anchor route never enters Plan c and cannot be reused.
            if (reuse) for (int j = 0; j < routes; ++j)
                if (m.slot[cpu][row[j]] >= 0 && gain[j] > 0) paid[row[j]] = true;
        }
        Plan a(r.k,ids,m.slot[0]), b(r.k,ids,m.slot[1]);
        Plan c(r.k,ids,m.slot[cpu],prune ? gains : nullptr);
        if (r.profile) {
            r.profile->us[Profile::dispatch] += elapsed(start);
            r.profile->jobs[0] += a.jobs.size();
            r.profile->jobs[1] += b.jobs.size();
            r.profile->jobs[cpu] += c.jobs.size();
            for (const auto& j : c.jobs) ++r.profile->cold_m[j.count-1];
        }
        if (observe) observe(layer,r.pos,r.k,ids,gains);
        if (r.trace && layer <= 2) {
            auto p = "L"+to_string(layer)+".";
            r.trace(p+"route_ids",ids,r.k*routes*sizeof(int));
            r.trace(p+"route_weights",gains,r.k*routes*sizeof(float));
        }

        if (r.stats) r.stats->cold_jobs += c.jobs.size();
        const bool split = topology == Topology::B25;
        auto& device = owner ? second : first;
        const auto& plan = owner ? b : a;
        bool home = !plan.jobs.empty(), away = !split && !b.jobs.empty();
        if (!split && home) {
            std::copy_n(gains,r.k*routes,local);
            // The host acquired plans, so the latent is already published.
            first.launch(r,layer,a,local,packet+r.k*experts,merged,separate ? hot.s : r.s);
            if (separate) hot_done.record(hot.s);
        }
        if (!r.overlap && !r.profile) shared();
        if (away) {
            HY4_HIP(hipSetDevice(1));
            second.launch(r,layer,b,x,nullptr,second.out.p,remote.s);
            r.copy(peer,second.out.p,bytes,hipMemcpyDeviceToHost,remote.s,true);
            if (separate) peer_done.record(remote.s);
        }
        auto before = Clock::now();
        cold[layer].run(c,{nullptr,c.jobs.data(),x,gains,mid.data(),part.data(),out,nullptr,
                           table.data()+layer*experts});
        double us = elapsed(before);
        if (r.stats) r.stats->cpu_us += us;
        if (r.profile) {
            r.profile->cpu_us += us;
            r.profile->us[Profile::parallel_moe] += us;
        }
        if (split) {
            // Pay one H2D including *all* dispatch metadata. CPU no longer
            // needs x, so its result goes immediately before the gains.
            std::copy_n(out,r.k*dim,x);
            if (!home) {
                r.copy(merged,x,bytes,hipMemcpyHostToDevice,r.s,true);
                return;
            }
            device.launch(r,layer,plan,x,packet+r.k*experts,merged,r.s,true);
            if (r.profile) { r.wait(r.s); device.record(*r.profile); }
            r.timed(Profile::dispatch,[&] {
                add_shard(reinterpret_cast<const float*>(device.packet.p),merged,r.k,r.s);
            });
            return;
        }
        if (away) {
            if (separate) r.wait(peer_done);
            else r.wait(remote.s);
            if (r.profile) second.record(*r.profile);
            HY4_HIP(hipSetDevice(0));
        }
        if (home && r.profile) {
            r.wait(r.s);
            first.record(*r.profile);
        }
        r.timed(Profile::dispatch,[&] {
            if (away) {
                for (int i = 0; i < r.k*dim; ++i) peer[i] += out[i];
            } else std::copy_n(out,r.k*dim,peer);
        },false);
        // The peer+CPU partial and local expert write disjoint device
        // buffers. Always join both before the original ordered add/norm.
        r.copy(home ? first.out.p : merged,peer,bytes,hipMemcpyHostToDevice,dma,true);
        if (separate) {
            return_done.record(dma);
            return_done.join(r.s);
            if (home) hot_done.join(r.s);
        }
        if (home) r.timed(Profile::dispatch,[&] { add_shard(first.out.p,merged,r.k,r.s); });
    }
};

Routing::Routing(Weights w, PlacementFn p, RouteFn f)
    : impl_(std::make_unique<Impl>(w,std::move(p),std::move(f))) {}
Routing::~Routing() = default;
void Routing::rebind() { impl_->bind({}); }
void Routing::screen(const Run& r, int layer, const float* packet, float* merged) {
    impl_->screen(r,layer,packet,merged);
}
void Routing::drain(Stream compute, Stream tail) noexcept {
    (void)hipSetDevice(1);
    (void)hipStreamSynchronize(impl_->remote.s);
    if (tail) (void)hipStreamSynchronize(tail);
    (void)hipSetDevice(0);
    (void)hipStreamSynchronize(impl_->hot.s);
    (void)hipStreamSynchronize(impl_->copy.s);
    (void)hipStreamSynchronize(compute);
}
void Routing::apply(const Run& r, int layer, const float* packet, float* merged,
                    const std::function<void()>& shared) {
    impl_->apply(r,layer,packet,merged,shared);
}
} // namespace hy4::target
