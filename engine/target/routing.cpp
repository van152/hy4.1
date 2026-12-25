#include "runtime.hpp"
#include <cmath>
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
// GPU0 already has the latent. GPU1 needs [x | gains | jobs] together;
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
                const float* local_x, float* merged, Stream s) {
        int inputs = local_x ? 0 : r.k*dim;
        int floats = inputs+r.k*routes;
        size_t job_bytes = plan.jobs.size()*sizeof(Job);
        std::memcpy(staging+floats,plan.jobs.data(),job_bytes);
        r.copy(packet.p,staging,floats*sizeof(float)+job_bytes,hipMemcpyHostToDevice,s);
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

struct Layer {
    float bias[experts];
    int slot[3][experts];
};

} // namespace

void choose(const float* logits, const float* bias, int* ids, float* gains) {
    float prob[experts], score[experts];
    int order[experts];
    std::iota(order,order+experts,0);
    for (int i = 0; i < experts; ++i) {
        prob[i] = 1.f/(1.f+std::exp(-logits[i]));
        score[i] = prob[i]+bias[i];
        if (!std::isfinite(score[i])) throw std::runtime_error("nonfinite router score");
    }
    std::partial_sort(order,order+routes,order+experts,[&](int a,int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    std::sort(order,order+routes);
    float total = 0;
    for (int j = 0; j < routes; ++j) total += prob[order[j]];
    for (int j = 0; j < routes; ++j) {
        ids[j] = order[j];
        gains[j] = (prob[ids[j]]/(total+1.e-20f))*3.998f;
    }
}

struct Routing::Impl {
    RouteFn observe;
    Layer map[layers];
    vector<ExpertView> table;
    vector<float> mid, part;
    float out[n];
    Pinned bounce{sizeof(float)*(max_batch*experts+n)+2*packet_bytes};
    Device first{0};
    Queue copy{0}, hot{0};
    Fence latent, plans, hot_done, return_done;
    Queue remote{1};
    Fence peer_done;
    Device second{1};

    Impl(Weights w, PlacementFn place, RouteFn trace)
        : observe(std::move(trace)), table(layers*experts), mid(n*routes), part(n*routes) {
        HY4_HIP(hipSetDevice(0));
        for (int l = 1; l < layers; ++l) {
            auto name = "model.layers."+to_string(l)+".mlp.gate.e_score_correction_bias";
            download(map[l].bias,w.fp(name,experts),sizeof(map[l].bias));
            for (int id = 0; id < experts; ++id) {
                auto a = place ? place(l,id) : from_model(w.m,l,id);
                int owner = a.device == host ? cpu : a.device;
                if (a.device < host || a.device > 1 || !a.view.gu || !a.view.down ||
                    !a.view.gu_scale || !a.view.down_scale)
                    throw std::invalid_argument("invalid expert placement");
                table[l*experts+id] = a.view;
                for (int d = 0; d < 3; ++d) map[l].slot[d][id] = owner == d ? id : -1;
            }
        }
        for (auto* device : {&second,&first}) {
            HY4_HIP(hipSetDevice(device->id));
            upload(device->table.p,table.data(),table.size()*sizeof(ExpertView));
        }
    }

    void apply(const Run& r, int layer, const float* packet, float* merged,
               const std::function<void()>& shared) {
        int ids[nr];
        auto router = reinterpret_cast<float*>(bounce.data());
        auto x = router+r.k*experts, gains = x+r.k*dim;
        auto local = router+max_batch*experts+packet_bytes/sizeof(float);
        auto peer = local+packet_bytes/sizeof(float);
        size_t bytes = r.k*dim*sizeof(float);
        Stream dma = r.overlap ? copy.s : r.s;
        if (r.overlap) {
            // The preceding layer joined both GPU0 queues onto r.s. Reaching
            // this fence also releases its local and peer staging ranges.
            latent.record(r.s);
            latent.join(dma);
        }
        r.copy(router,packet,r.k*(experts+dim)*sizeof(float),hipMemcpyDeviceToHost,dma);
        if (r.overlap) {
            plans.record(dma);
            shared(); // reads FFN input, never the packet or routed scratch
            r.wait(plans);
        } else r.wait(r.s);

        const Layer& m = map[layer];
        auto start = Clock::now();
        for (int b = 0; b < r.k; ++b)
            choose(router+b*experts,m.bias,ids+b*routes,gains+b*routes);
        Plan a(r.k,ids,m.slot[0]), b(r.k,ids,m.slot[1]), c(r.k,ids,m.slot[cpu]);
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
        bool home = !a.jobs.empty(), away = !b.jobs.empty();
        if (home) {
            std::copy_n(gains,r.k*routes,local);
            // The host acquired plans, so the latent is already published.
            first.launch(r,layer,a,local,packet+r.k*experts,merged,r.overlap ? hot.s : r.s);
            if (r.overlap) hot_done.record(hot.s);
        }
        if (!r.overlap && !r.profile) shared();
        if (away) {
            HY4_HIP(hipSetDevice(1));
            second.launch(r,layer,b,x,nullptr,second.out.p,remote.s);
            r.copy(peer,second.out.p,bytes,hipMemcpyDeviceToHost,remote.s);
            if (r.overlap) peer_done.record(remote.s);
        }
        auto before = Clock::now();
        if (!c.jobs.empty()) {
            cpu_moe(c,{nullptr,c.jobs.data(),x,gains,mid.data(),part.data(),out,nullptr,
                       table.data()+layer*experts});
        } else std::fill_n(out,r.k*dim,0.f);
        double us = elapsed(before);
        if (r.stats) r.stats->cpu_us += us;
        if (r.profile) {
            r.profile->cpu_us += us;
            r.profile->us[Profile::parallel_moe] += us;
        }
        if (away) {
            if (r.overlap) r.wait(peer_done);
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
        r.copy(home ? first.out.p : merged,peer,bytes,hipMemcpyHostToDevice,dma);
        if (r.overlap) {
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
void Routing::drain(Stream compute) noexcept {
    (void)hipSetDevice(1);
    (void)hipStreamSynchronize(impl_->remote.s);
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
