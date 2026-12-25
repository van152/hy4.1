#include "bench.hpp"

namespace bench {
namespace {
constexpr int pool = 128;

void load_experts(const Manifest& m, Expert* weights) {
    auto read = [&](string name, auto field) {
        using T = std::remove_all_extents_t<std::remove_reference_t<decltype(weights[0].*field)>>;
        size_t n = sizeof(weights[0].*field)/sizeof(T);
        auto src = m.load<T>(name, pool*n, experts*n);
        for (int i = 0; i < pool; ++i)
            std::memcpy(weights[i].*field, src.data()+i*n, n*sizeof(T));
    };
    read("gate_up", &Expert::gu);
    read("gate_up_s", &Expert::gu_scale);
    read("down", &Expert::down);
    read("down_s", &Expert::down_scale);
}

// Scalar offset-binary decode, independent of the SIMD path and grouped route schedule.
double row_dot(const uint32_t* w, const uint16_t* s, const float* x) {
    double a = 0;
    for (int g = 0; g < dim/128; ++g) {
        double t = 0;
        for (int i = 0; i < 128; ++i) {
            int code = (w[g*16+i/8] >> (4*(i%8))) & 15;
            t += (code-8)*double(x[g*128+i]);
        }
        a += t*bf16(s[g]);
    }
    return a;
}

F reference(const Expert* w, const vector<int>& ids, const F& gains, F x, bool a8) {
    if (a8) for (size_t i = 0; i < x.size(); i += dim) round_ref(x.data()+i,dim);
    F parts(ids.size()*dim), y(x.size());
    #pragma omp parallel for
    for (int r = 0; r < int(ids.size()); ++r) {
        const Expert& e = w[ids[r]];
        auto in = x.data() + (r/routes)*dim;
        float mid[dim];
        for (int d = 0; d < dim; ++d) {
            double a = std::min(10., row_dot(e.gu[d], e.gu_scale[d], in));
            double u = std::clamp(row_dot(e.gu[dim+d], e.gu_scale[dim+d], in), -10., 10.);
            mid[d] = a*u/(1.+std::exp(-a));
        }
        if (a8) round_ref(mid,dim);
        for (int d = 0; d < dim; ++d)
            parts[r*dim+d] = row_dot(e.down[d], e.down_scale[d], mid);
    }
    for (int i = 0; i < int(y.size()); ++i) {
        double a = 0;
        for (int r = i/dim*routes; r < (i/dim+1)*routes; ++r)
            a += double(parts[r*dim + i%dim])*gains[r];
        y[i] = a;
    }
    return y;
}

// Simulate a uniform router on 512 IDs, remapping the union into the loaded pool.
vector<int> routing(int k, int shared) {
    vector<int> ids, remap(experts, -1);
    int next = 0;
    for (int t = 0; t < k; ++t) {
        vector<int> choices;
        for (int r = 0; r < experts; ++r) choices.push_back(r);
        std::shuffle(choices.begin(), choices.end(), rng);
        for (int r = 0; r < routes; ++r) {
            int id = shared < 0 ? choices[r] : r < shared ? r : t*(routes-shared)+r;
            if (remap[id] < 0) remap[id] = next++;
            ids.push_back(remap[id]);
        }
        std::shuffle(ids.end()-routes, ids.end(), rng);
    }
    return ids;
}

void run(Expert* weights, Expert* cache, int k, int shared, bool a8) {
    auto ids = routing(k, shared);
    Plan plan(k, ids.data());
    size_t unique = plan.jobs.size();
    auto label = "_k" + std::to_string(k) + "_u" + std::to_string(unique);
    auto x = random(k*dim, 4.f), gains = random(ids.size(), .2f);
    for (float& g : gains) g += .25f;
    if (a8) label += "_a8";
    auto ref = reference(weights, ids, gains, x, a8);
    if (device == "dual+avx2") return hybrid(weights,ids,x,gains,ref,label,a8);
    // Rotate the active weights across disjoint sets so the small cases don't hit LLC.
    int sets = pool / unique;
    vector<Job> jobs;
    for (int s = 0; s < sets; ++s)
        for (auto j : plan.jobs) {
            j.expert += s*unique;
            jobs.push_back(j);
        }
    size_t bytes = unique*sizeof(Expert);
    int iter = 0;
    if (cpu) {
        F mid(ids.size()*dim), part(mid.size()), out(x.size()), rounded(x.size());
        MoE p{weights, jobs.data(), x.data(), gains.data(), mid.data(), part.data(), out.data(),
              a8 ? rounded.data() : nullptr};
        auto time = timed(bytes, [&] {
            p.jobs = jobs.data()+(iter++ % sets)*unique;
            cpu_moe(plan, p);
        });
        p.jobs = jobs.data();
        cpu_moe(plan, p);
        report("moe_cpu"+label, time, out, ref);

        // A partial plan must ignore stale peer routes, even for E4M3 QDQ.
        // Compare with a full plan with the peer gains masked out.
        std::array<int,experts> slots;
        for (int i = 0; i < experts; ++i) slots[i] = i%2 ? i : -1;
        auto masked = gains;
        for (size_t r = 0; r < ids.size(); ++r)
            if (slots[ids[r]] < 0) masked[r] = 0;
        p.gains = masked.data();
        cpu_moe(plan, p);
        auto expected = out;
        p.gains = gains.data();
        for (bool empty : {false, true}) {
            if (empty) {
                slots.fill(-1);
                std::fill(expected.begin(), expected.end(), 0.f);
            }
            Plan subset(k, ids.data(), slots.data());
            p.jobs = subset.jobs.data();
            for (auto* buf : {&mid, &part, &out}) std::fill(buf->begin(), buf->end(), NAN);
            cpu_moe(subset, p);
            if (out != expected) throw std::runtime_error("partial CPU panel mismatch: "+label);
        }
        return;
    }

    Buffer<Job> dj(jobs);
    Buffer<> dx(x), dg(gains), mid(ids.size()*dim), part(mid.n), out(x.size()), rounded(x.size());
    MoE p{cache, dj.p, dx.p, dg.p, mid.p, part.p, out.p, a8 ? rounded.p : nullptr};
    for (bool copy : {false, true}) {
        auto step = [&](int set) {
            size_t off = set*unique;
            p.jobs = dj.p+off;
            if (copy) {
                for (size_t i = 0; i < unique; ++i) {
                    int id = jobs[off+i].expert;
                    HIP(hipMemcpyAsync(cache+id, weights+id, sizeof(Expert),
                                       hipMemcpyHostToDevice, stream));
                }
            }
            gpu_moe(plan, p, stream);
        };
        auto time = timed(bytes, [&] { step(iter++ % sets); }, copy ? 1 : 8);
        // Explicitly invalidate before the check: stale resident weights cannot pass a missed copy.
        if (copy) HIP(hipMemsetAsync(cache, 0, bytes, stream));
        HIP(hipMemsetAsync(out.p, 0xff, out.n*sizeof(float), stream));
        step(0);
        HIP(hipStreamSynchronize(stream));
        report((copy ? "moe_h2d" : "moe_vram")+label, time, out.get(), ref);
    }
}
} // namespace

void moe(const Manifest& m, bool a8) {
    std::unique_ptr<Expert[]> weights(new Expert[pool]);
    load_experts(m, weights.get());
    std::unique_ptr<Buffer<Expert>> cache;
    if (!cpu && device != "dual+avx2") {
        HIP(hipHostRegister(weights.get(), pool*sizeof(Expert), hipHostRegisterDefault));
        cache = std::make_unique<Buffer<Expert>>(pool);
        cache->put(weights.get());
    }
    Expert* device_weights = cache ? cache->p : nullptr;
    run(weights.get(), device_weights, 1, 0, a8);
    for (int shared : {16, 8, -1, 0})
        run(weights.get(), device_weights, 8, shared, a8);
    // Include the non-power-of-two panels; each of 16 experts gets all m rows.
    if (cpu)
        for (int m = 2; m < max_batch; ++m)
            run(weights.get(), nullptr, m, routes, a8);
    if (cache) HIP(hipHostUnregister(weights.get()));
}
} // namespace bench
