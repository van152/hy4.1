#include "runtime.hpp"
#include <cmath>
#include <numeric>

namespace hy4::target {
namespace {
constexpr int n = max_batch*dim;
constexpr int nr = max_batch*routes;
constexpr int cpu = 2;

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

struct Device {
    Queue q;
    Buffer<ExpertView> table{layers*experts};
    Buffer<Job> jobs{nr};
    Floats x{n}, gains{nr}, mid{n*routes}, part{n*routes}, out{n};
    hipEvent_t begin{}, end{};
    explicit Device(int d) : q(d) {
        HY4_HIP(hipEventCreate(&begin));
        HY4_HIP(hipEventCreate(&end));
    }
    ~Device() {
        (void)hipSetDevice(q.device);
        (void)hipEventDestroy(end);
        (void)hipEventDestroy(begin);
    }

    void launch(const Run& r, int layer, const Plan& plan, const float* latent, float* merged) {
        HY4_HIP(hipSetDevice(q.device));
        if (r.profile) HY4_HIP(hipEventRecord(begin,q.s));
        gpu_moe(plan,{nullptr,jobs.p,latent,gains.p,mid.p,part.p,merged,nullptr,
                      table.p+layer*experts},q.s);
        if (r.profile) HY4_HIP(hipEventRecord(end,q.s));
    }

    void wait(const Run& r) {
        HY4_HIP(hipSetDevice(q.device));
        sync(q.s);
        if (r.profile) {
            float ms;
            HY4_HIP(hipEventElapsedTime(&ms,begin,end));
            r.profile->gpu_us[q.device] += 1000.*ms;
        }
    }
};

struct Layer {
    float bias[experts];
    int slot[3][experts];
};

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
} // namespace

struct Routing::Impl {
    RouteFn observe;
    Layer map[layers];
    vector<ExpertView> table;
    vector<float> mid, part;
    float out[n];
    Pinned bounce{sizeof(float)*(max_batch*experts+2*n+nr)};
    Device first{0}, second{1};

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
            HY4_HIP(hipSetDevice(device->q.device));
            upload(device->table.p,table.data(),table.size()*sizeof(ExpertView));
        }
    }

    void apply(const Run& r, int layer, const float* logits, const float* latent, float* merged) {
        int ids[nr];
        auto router = reinterpret_cast<float*>(bounce.data());
        auto x = router+max_batch*experts, gains = x+n, peer = gains+nr;
        size_t bytes = r.k*dim*sizeof(float);
        r.transfer(router,logits,r.k*experts*sizeof(float),hipMemcpyDeviceToHost,r.s);
        r.transfer(x,latent,bytes,hipMemcpyDeviceToHost,r.s);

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

        // Only activations, jobs and partial sums cross PCIe. No peer DMA required.
        auto send = [&](Device& d, const Plan& plan) {
            HY4_HIP(hipSetDevice(d.q.device));
            r.transfer(d.jobs.p,plan.jobs.data(),plan.jobs.size()*sizeof(Job),hipMemcpyHostToDevice,d.q.s);
            r.transfer(d.gains.p,gains,r.k*routes*sizeof(float),hipMemcpyHostToDevice,d.q.s);
        };
        send(first,a);
        send(second,b);
        r.transfer(second.x.p,x,bytes,hipMemcpyHostToDevice,second.q.s);

        r.timed(Profile::parallel_moe,[&] {
            first.launch(r,layer,a,latent,merged);
            second.launch(r,layer,b,second.x.p,second.out.p);
            auto before = Clock::now();
            cpu_moe(c,{nullptr,c.jobs.data(),x,gains,mid.data(),part.data(),out,nullptr,
                       table.data()+layer*experts});
            if (r.profile) r.profile->cpu_us += elapsed(before);
            first.wait(r);
            second.wait(r);
        },false);

        r.transfer(peer,second.out.p,bytes,hipMemcpyDeviceToHost,second.q.s);
        HY4_HIP(hipSetDevice(0));
        r.timed(Profile::dispatch,[&] {
            for (int i = 0; i < r.k*dim; ++i) peer[i] += out[i];
        },false);
        r.transfer(first.x.p,peer,bytes,hipMemcpyHostToDevice,r.s);
        r.timed(Profile::dispatch,[&] { add_shard(first.x.p,merged,r.k,r.s); });
    }
};

Routing::Routing(Weights w, PlacementFn p, RouteFn f)
    : impl_(std::make_unique<Impl>(w,std::move(p),std::move(f))) {}
Routing::~Routing() = default;
void Routing::apply(const Run& r, int layer, const float* logits, const float* latent, float* merged) {
    impl_->apply(r,layer,logits,latent,merged);
}
} // namespace hy4::target
