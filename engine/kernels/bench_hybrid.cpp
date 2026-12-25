#include "bench.hpp"

namespace bench {
namespace {
constexpr int pool = 128;

// 25/25/50% placement. Device pools are dense; CPU addresses use the original IDs.
Plan shard(int k, const vector<int>& ids, int owner) {
    int slot[experts];
    for (int i = 0; i < experts; ++i) {
        int where = std::min(i%4,2);
        slot[i] = where == owner ? (owner == 2 ? i : i/4) : -1;
    }
    return Plan(k,ids.data(),slot);
}

vector<Job> rotate(const Plan& plan, int sets, int stride) {
    vector<Job> result;
    for (int i = 0; i < sets; ++i)
        for (auto j : plan.jobs) {
            j.expert += i*stride;
            result.push_back(j);
        }
    return result;
}

struct DeviceShard {
    int id;
    const Plan& plan;
    Buffer<Expert> w;
    Buffer<Job> jobs;
    Buffer<> input, mid, part, out, rounded;
    hipStream_t queue{};
    DeviceShard(int device_id, const Plan& plan, const Expert* host, int sets, int stride)
        : id(device_id), plan(plan), w(pool/4), jobs(rotate(plan,sets,stride)),
          input(plan.batch*(dim+routes)), mid(plan.batch*routes*dim), part(mid.n),
          out(plan.batch*dim), rounded(out.n) {
        HIP(hipStreamCreate(&queue));
        for (int i = 0; i < pool/4; ++i)
            HIP(hipMemcpy(w.p+i,host+4*i+id,sizeof(Expert),hipMemcpyHostToDevice));
    }
    void enqueue(int set, bool a8) {
        MoE p{w.p,jobs.p+set*plan.jobs.size(),input.p,input.p+out.n,
              mid.p,part.p,out.p,a8 ? rounded.p : nullptr};
        gpu_moe(plan,p,queue);
        HIP(hipGetLastError());
    }
    ~DeviceShard() {
        (void)hipSetDevice(id);
        (void)hipStreamDestroy(queue);
    }
};
} // namespace

void hybrid(const Expert* weights, const vector<int>& ids, const F& x, const F& gains,
            const F& ref, const string& label, bool a8) {
    int k = int(x.size()/dim);
    auto a = shard(k,ids,0), b = shard(k,ids,1), c = shard(k,ids,2);
    int u = int(a.jobs.size()+b.jobs.size()+c.jobs.size());
    int sets = pool/u;
    if (sets > 1 && u%4) throw std::invalid_argument("rotation changes owners");
    auto jobs = rotate(c,sets,u);
    HIP(hipSetDevice(0));
    DeviceShard first(0,a,weights,sets,u/4);
    F input = x;
    input.insert(input.end(),gains.begin(),gains.end());
    first.input.put(input.data());
    size_t in_bytes = input.size()*sizeof(float), out_bytes = x.size()*sizeof(float);
    float* bounce;
    HIP(hipHostMalloc(reinterpret_cast<void**>(&bounce),in_bytes+out_bytes,hipHostMallocPortable));
    auto staging = bounce+input.size();
    HIP(hipSetDevice(1));
    DeviceShard second(1,b,weights,sets,u/4);
    F mid(ids.size()*dim), part(mid.size()), out(x.size()), q(x.size());
    MoE host{weights,jobs.data(),bounce,bounce+x.size(),mid.data(),part.data(),out.data(),
             a8 ? q.data() : nullptr};
    // GPU0 starts and finishes with device data. Timed wall includes the
    // activation/gain broadcast, both partial-result copies and final reduction.
    auto step = [&](int set) {
        HIP(hipSetDevice(0));
        HIP(hipMemcpyAsync(bounce,first.input.p,in_bytes,hipMemcpyDeviceToHost,first.queue));
        HIP(hipStreamSynchronize(first.queue));
        first.enqueue(set,a8);

        HIP(hipSetDevice(1));
        HIP(hipMemcpyAsync(second.input.p,bounce,in_bytes,hipMemcpyHostToDevice,second.queue));
        second.enqueue(set,a8);
        HIP(hipMemcpyAsync(staging,second.out.p,out_bytes,hipMemcpyDeviceToHost,second.queue));
        host.jobs = jobs.data()+set*c.jobs.size();
        cpu_moe(c,host);
        HIP(hipStreamSynchronize(second.queue));
        for (size_t i = 0; i < x.size(); ++i) staging[i] += out[i];

        HIP(hipSetDevice(0));
        // The rounded input is dead at this point in GPU0 stream order.
        HIP(hipMemcpyAsync(first.rounded.p,staging,out_bytes,hipMemcpyHostToDevice,first.queue));
        add_shard(first.rounded.p,first.out.p,k,first.queue);
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(first.queue));
    };
    int iter = 0;
    auto t = timed(u*sizeof(Expert),[&]{step(iter++ % sets);},1,9,true);
    step(0);
    report("moe_hybrid"+label,t,first.out.get(),ref);
    HIP(hipHostFree(bounce));
}
} // namespace bench
