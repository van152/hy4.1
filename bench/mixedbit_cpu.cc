// CPU audit bridge for mixedbit_gate.py. No HIP, no streaming in timed regions.
// One caller, at most one layer resident. The audit deliberately keeps BOTH
// formats to compare identical latents/routes, unlike production placement.
#include "../engine/core/cpu_affinity.hpp"
#include "../engine/core/expert_plan.hpp"
#include "../engine/core/mixedbit_cache.hpp"
#include <chrono>
#include <exception>

#ifdef HY4_PAIRED
namespace hy4::cold { void before_moe(const Plan&, const View*, MoE); }
#endif

namespace {
using namespace hy4;
using namespace hy4::mixedbit;
using Clock = std::chrono::steady_clock;
using Slots = std::array<int, experts>;

struct Audit {
    Catalog catalog;
    Shard cache;
    Placement placement;
    std::unique_ptr<Expert[]> raw;
    std::unique_ptr<Buffer[]> panels;
    cold::View views[experts];
#ifdef HY4_INTERVENE
    std::array<std::vector<uint8_t>,experts> identity;
    cold::View gu[experts], down[experts], reference[experts];
#endif
    std::array<Slots,3> slots;
    float mid[max_batch*routes*dim], part[max_batch*routes*dim], tmp[max_batch*dim];
    int layer = 0;

    Audit(const char* model, const char* path, const char* bank, const char* profile,
          int gpu0, int gpu1) : catalog(model), cache(path) {
        if (cache.size() != file_bytes || gpu0 < 0 || gpu1 < 0 ||
            size_t(gpu0)+gpu1 >= records) throw std::invalid_argument("HYCB size/slots");
        auto order = profile_order(bank,profile);
        allocate_hot(order,placement,1,42,gpu0,gpu1,0);
    }

    void stage(int l) {
        layer = 0;
        if (!raw) raw.reset(new Expert[experts]);
        if (!panels) panels.reset(new Buffer[experts]);
        auto inputs = sources(catalog,l);
        auto key = stamp(inputs);
        std::exception_ptr failure;
        #pragma omp parallel for schedule(dynamic)
        for (int id = 0; id < experts; ++id) {
            try {
                auto& record = panels[id];
                auto* dst = reinterpret_cast<std::byte*>(&raw[id]);
                for (auto* t : inputs) {
                    size_t n = t->bytes/experts;
                    std::memcpy(dst,t->file->read(t->offset+id*n,n,record.data,stride),n);
                    dst += n;
                }
                cache.read(index(l,id)*stride,stride,record.data,stride);
                verify(record.data,key,l,id);
                views[id] = cold::validate(reinterpret_cast<const uint8_t*>(record.data),
                                           cold::example_bytes,l,id);
                int owner = placement.owner.at(l-1)[id];
#ifdef HY4_INTERVENE
                if (owner == host) {
                    identity[id] = cold::pack(raw[id],l,id).bytes;
                    reference[id] = cold::validate(identity[id].data(),identity[id].size(),l,id);
                    gu[id] = down[id] = views[id];
                    std::copy_n(reference[id].banks+3,3,gu[id].banks+3);
                    std::copy_n(reference[id].banks,3,down[id].banks);
                }
#endif
                for (int d : {0,1,2}) slots[d][id] = owner == (d == 2 ? host : d) ? id : -1;
            } catch (...) {
                #pragma omp critical
                { if (!failure) failure = std::current_exception(); }
            }
        }
        if (failure) std::rethrow_exception(failure);
        if (stamp(inputs) != key) throw std::runtime_error("changed source");
        layer = l;
    }

    // Logical GPU partitions also run on CPU here, always original W4.
    // Only the cold partition's kernel call is timed. Preserve A0 add order.
    void run(int l, int rows, int k, int mixed, bool cold_only, const int* ids,
             const float* x, const float* gains, float* out, double* stats) {
        if (l != layer || !layer || rows < 1 || (k != 1 && k != 8))
            throw std::invalid_argument("audit input");
        const cold::View* selected = views;
#ifdef HY4_INTERVENE
        if (mixed == 2) selected = gu;
        if (mixed == 3) selected = down;
        if (mixed == 4) selected = reference;
        if (mixed >= 2 && mixed <= 4) mixed = 1;
#endif
        if (mixed != 0 && mixed != 1
#ifdef HY4_PAIRED
            && !(mixed == 2 && cold_only)
#endif
        ) throw std::invalid_argument("unknown audit format");
        stats[0] = stats[1] = 0;
        for (int i = 0; i < rows; i += k) {
            int size = std::min(k,rows-i);
            auto dst = out+i*dim;
            for (int d : {2,1,0}) {
                if (cold_only && d != 2) break;
                Plan p(size,ids+i*routes,slots[d].data());
                if (p.jobs.empty()) {
                    if (d == 2) std::fill_n(dst,size*dim,0.f);
                    continue;
                }
                MoE args{raw.get(),p.jobs.data(),x+i*dim,gains+i*routes,mid,part,d == 2 ? dst : tmp};
                auto begin = Clock::now();
#ifdef HY4_PAIRED
                if (mixed == 2) cold::before_moe(p,views,args);
                else
#endif
                if (d == 2 && mixed) cold::moe(p,selected,args);
                else cpu_moe(p,args);
                if (d == 2) {
                    stats[0] += std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
                    stats[1] += p.jobs.size();
                } else {
                    for (int j = 0; j < size*dim; ++j) dst[j] += tmp[j];
                }
            }
        }
    }
};
std::unique_ptr<Audit> audit;
template<class F> const char* checked(F f) {
    static std::string error;
    try { f(); return nullptr; }
    catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}
} // namespace

extern "C" const char* audit_init(const char* model, const char* cache, const char* bank,
                                  const char* profile, int gpu0, int gpu1) {
    return checked([&] {
        auto cpus = affinity::startup();
        if (cpus.count != 9) throw std::runtime_error("expected 9 healthy cores");
        affinity::verify_openmp(cpus);
        audit = std::make_unique<Audit>(model,cache,bank,profile,gpu0,gpu1);
    });
}
extern "C" const char* audit_stage(int l) {
    return checked([&] { audit->stage(l); });
}
extern "C" void audit_release() {
    audit->layer = 0;
    audit->raw.reset();
    audit->panels.reset();
#ifdef HY4_INTERVENE
    for (auto& buf : audit->identity) std::vector<uint8_t>().swap(buf);
#endif
}
extern "C" const char* audit_run(int l, int rows, int k, int mixed, int cold_only,
                                 const int* ids, const float* x, const float* gains,
                                 float* out, double* stats) {
    return checked([&] { audit->run(l,rows,k,mixed,cold_only,ids,x,gains,out,stats); });
}
