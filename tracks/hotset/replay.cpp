// Replay the L2 bench_hybrid.cpp schedule with changing routes and placement.
// Input already on GPU0, route IDs on host. Time Plan creation, job uploads,
// hybrid compute, both partial reductions, synchronization and all promotions.
#include "trace.hpp"
#include "bench.hpp"
#include <iostream>

namespace {
using namespace bench;
namespace hs = hotset;
constexpr int rows = max_batch, width = dim + routes;
static_assert(hs::bytes == sizeof(Expert) && hs::experts == experts && hs::routes == routes);

struct Sample {
    float x[dim], gains[routes], ref[dim];
};
static_assert(sizeof(Sample) == (2*dim + routes)*sizeof(float));

struct Layer {
    int l;
    std::unique_ptr<Expert[]> bank{new Expert[experts]};
    vector<Sample> data;
    Layer(int id, int count) : l(id), data(count) {
        string base = "build/" + std::to_string(l+1);
        std::ifstream input(base + ".f32", std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(data.data()), count*sizeof(Sample)) ||
            input.peek() != EOF) throw std::runtime_error("invalid activations " + base);
        std::ifstream ranges(base + ".tsv");
        // Read four logical tensors in bounded sequential chunks. Keep a
        // canonical source bank for A/B reloads, not a production RAM arena.
        auto load = [&](auto field) {
            size_t offset;
            string file;
            if (!(ranges >> offset >> file)) throw std::runtime_error("missing range");
            std::ifstream f(file, std::ios::binary);
            f.seekg(offset);
            size_t bytes = sizeof(bank[0].*field);
            constexpr int chunk = 16;
            vector<char> buf(chunk*bytes);
            for (int i = 0; i < experts; i += chunk) {
                if (!f.read(buf.data(), buf.size())) throw std::runtime_error("short weight read");
                for (int j = 0; j < chunk; ++j)
                    std::memcpy(bank[i+j].*field, buf.data()+j*bytes, bytes);
            }
        };
        load(&Expert::gu);
        load(&Expert::gu_scale);
        load(&Expert::down);
        load(&Expert::down_scale);
    }
};

struct Device {
    int id;
    Buffer<Expert> w;
    Buffer<Job> jobs{rows*routes};
    Buffer<> input{rows*width}, mid{rows*routes*dim}, part{mid.n}, out{rows*dim}, peer{out.n};
    hipStream_t q{};

    static int select(int gpu, int n) {
        HIP(hipSetDevice(gpu));
        return std::max(1, n);
    }
    Device(int id, const Layer& layer, const hs::Layout& layout)
        : id(id), w(select(id, id ? layout.gpu1() : layout.gpu0)) {
        HIP(hipStreamCreate(&q));
        for (int j = 0; j < (id ? layout.gpu1() : layout.gpu0); ++j) {
            int e = layout.ids[j+(id ? layout.gpu0 : 0)];
            HIP(hipMemcpy(w.p+j, layer.bank.get()+e, sizeof(Expert), hipMemcpyHostToDevice));
        }
    }
    void run(const Plan& plan) {
        if (!plan.jobs.empty())
            HIP(hipMemcpyAsync(jobs.p, plan.jobs.data(), plan.jobs.size()*sizeof(Job),
                               hipMemcpyHostToDevice, q));
        MoE p{w.p, jobs.p, input.p, input.p + plan.batch*dim, mid.p, part.p, out.p};
        gpu_moe(plan, p, q);
        HIP(hipGetLastError());
    }
    ~Device() {
        (void)hipSetDevice(id);
        (void)hipStreamDestroy(q);
    }
};

struct Session {
    const Layer& layer;
    const hs::Config& cfg;
    hs::Policy policy;
    Device a, b;
    hs::Slots host_ids{};
    F mid = F(rows*routes*dim), part = F(mid.size()), out = F(rows*dim);
    float* bounce{};
    Expert* pinned{};

    Session(const Layer& s, const hs::Config& c)
        : layer(s), cfg(c), policy(c.layout[s.l], c.mode, c.ways),
          a(0, s, c.layout[s.l]), b(1, s, c.layout[s.l]) {
        for (int e = 0; e < experts; ++e)
            if (policy.backing(e) >= 0) host_ids[policy.backing(e)] = e;
        HIP(hipHostMalloc((void**)&bounce, rows*sizeof(Sample), hipHostMallocPortable));
        if (c.ways) HIP(hipHostMalloc((void**)&pinned, sizeof(Expert), hipHostMallocPortable));
    }
    ~Session() {
        if (pinned) (void)hipHostFree(pinned);
        (void)hipHostFree(bounce);
    }

    void step(const hs::Trace& tr, int start, int k, bool warm) {
        const int* ids = tr.ids[layer.l].data() + start*routes;
        const auto* s = layer.data.data() + start;
        size_t in_bytes = k*width*sizeof(float), out_bytes = k*dim*sizeof(float);
        float* staging = bounce + k*width;
        for (int i = 0; i < k; ++i) {
            std::copy_n(s[i].x, dim, bounce + i*dim);
            std::copy_n(s[i].gains, routes, bounce + k*dim + i*routes);
        }
        HIP(hipSetDevice(0));
        HIP(hipMemcpy(a.input.p, bounce, in_bytes, hipMemcpyHostToDevice));

        using Clock = std::chrono::steady_clock;
        auto begin = Clock::now();
        auto demand = hs::unique(ids, k);
        Plan p0(k, ids, policy.slots(0)), p1(k, ids, policy.slots(1)), pc(k, ids, policy.slots(2));
        for (auto& j : pc.jobs) j.expert = host_ids[j.expert];
        HIP(hipMemcpyAsync(bounce, a.input.p, in_bytes, hipMemcpyDeviceToHost, a.q));
        HIP(hipStreamSynchronize(a.q));
        a.run(p0);
        HIP(hipSetDevice(1));
        HIP(hipMemcpyAsync(b.input.p, bounce, in_bytes, hipMemcpyHostToDevice, b.q));
        b.run(p1);
        HIP(hipMemcpyAsync(staging, b.out.p, out_bytes, hipMemcpyDeviceToHost, b.q));
        cpu_moe(pc, {layer.bank.get(), pc.jobs.data(), bounce, bounce+k*dim,
                     mid.data(), part.data(), out.data()});
        HIP(hipStreamSynchronize(b.q));
        for (int i = 0; i < k*dim; ++i) staging[i] += out[i];
        HIP(hipSetDevice(0));
        HIP(hipMemcpyAsync(a.peer.p, staging, out_bytes, hipMemcpyHostToDevice, a.q));
        add_shard(a.peer.p, a.out.p, k, a.q);
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(a.q));
        if (warm) return;

        int fills = policy.finish(demand, [&](int e, int src, int dst) {
            if (host_ids[src] != e) throw std::logic_error("backing mismatch");
            std::memcpy(pinned, layer.bank.get()+e, sizeof(Expert));
            HIP(hipSetDevice(1));
            HIP(hipMemcpy(b.w.p+dst, pinned, sizeof(Expert), hipMemcpyHostToDevice));
            HIP(hipSetDevice(0));
        });
        double us = std::chrono::duration<double, std::micro>(Clock::now()-begin).count();

        // Readback and oracle comparison are deliberately outside timing.
        HIP(hipMemcpy(staging, a.out.p, out_bytes, hipMemcpyDeviceToHost));
        double peak = 0;
        for (int i = 0; i < k; ++i) {
            double error = 0, power = 0;
            for (int j = 0; j < dim; ++j) {
                double v = s[i].ref[j], d = staging[i*dim+j] - v;
                error += d*d;
                power += v*v;
            }
            double rel = std::sqrt(error/std::max(1e-30, power));
            if (!(rel <= 2e-5)) throw std::runtime_error("merge parity: " + std::to_string(rel));
            peak = std::max(peak, rel);
        }
        if (p0.jobs.size() + p1.jobs.size() + pc.jobs.size() != demand.size())
            throw std::logic_error("lost job");
        std::printf("%s %d %d %d %zu %zu %zu %d %.3f %.6g\n", cfg.name.c_str(), k,
                    layer.l+1, start, p0.jobs.size(), p1.jobs.size(), pc.jobs.size(), fills, us, peak);
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc < 5 || argc > 9) throw std::invalid_argument("FIRST_LAYER COUNT K POLICY...");
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]), k = std::stoi(argv[3]);
    if (first < 1 || count < 1 || count > 4 || first > hs::layers-count+1 || k < 1 || k > rows)
        throw std::invalid_argument("layer range or K");
    std::ifstream f("build/test.txt");
    hs::Trace tr(f);
    vector<Layer> batch;
    for (int i = 0; i < count; ++i) batch.emplace_back(first-1+i, tr.rows);
    vector<hs::Config> configs;
    for (int arg = 4; arg < argc; ++arg) configs.emplace_back(argv[arg]);
    vector<vector<std::unique_ptr<Session>>> runs(configs.size());
    for (size_t j = 0; j < configs.size(); ++j) {
        for (auto& layer : batch)
            runs[j].emplace_back(std::make_unique<Session>(layer, configs[j]));
        // Warm both devices without changing the initial residency.
        for (int i = 0; i < 4; ++i)
            for (auto& s : runs[j]) s->step(tr, (i % (tr.requests.front().length / k))*k, k, true);
    }
    // Avoid comparing multi-second phases at different DDR contention or
    // clock states. Rotate the first policy but keep each trace chronological.
    int quantum = (rows/k)*k;
    size_t turn = 0;
    for (const auto& req : tr.requests) {
        for (int j = 0; j+k <= req.length; j += quantum) {
            for (size_t r = 0; r < runs.size(); ++r) {
                auto& run = runs[(r+turn) % runs.size()];
                for (int i = j; i+k <= std::min(req.length, j+quantum); i += k)
                    for (auto& s : run) s->step(tr, req.start+i, k, false);
            }
            ++turn;
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
