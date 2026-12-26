// CPU-only companion to panel_cpu.py. Baseline, candidate and all policies
// share each staged W4 bank; no checkpoint reads in the timed region.
#include "cpu_affinity.hpp"
#include "expert_plan.hpp"
#include "moe.hpp"
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>

namespace hy4 { void baseline_moe(const Plan&, MoE); }

namespace {
using namespace hy4;
using namespace std;
using Clock = chrono::steady_clock;
using Floats = vector<float>;

struct Bank {
    unique_ptr<Expert[]> weights;
    ExpertView views[experts]{};
    void stage(const Catalog& c, int layer, const int* ids, int rows) {
        string prefix = "model.layers."+to_string(layer)+".mlp.experts.";
        array<const Tensor*,4> tensors{
            &c.at(prefix+"gate_up_proj_packed"), &c.at(prefix+"gate_up_proj_scale"),
            &c.at(prefix+"down_proj_packed"), &c.at(prefix+"down_proj_scale")};
        size_t bytes = 0;
        for (auto t : tensors) bytes += t->bytes;
        if (bytes != experts*sizeof(Expert)) throw runtime_error("unexpected W4 bank");
        // Keep only the active experts; one block across all 41 layers fits
        // without reserving the full model. Recheck headroom before each load.
        array<int,experts> slot{};
        slot.fill(-1);
        int count = 0;
        for (int i = 0; i < rows*routes; ++i) {
            auto& s = slot.at(ids[i]);
            if (s < 0) s = count++;
        }
        ifstream mem("/proc/meminfo");
        string key;
        size_t kib = 0;
        while (mem >> key && key != "MemAvailable:") getline(mem,key);
        if (!(mem >> kib) || !ram_fits(kib*KiB,count*sizeof(Expert),4*GiB))
            throw runtime_error("insufficient host memory for W4 replay");
        weights.reset(new Expert[count]);
        exception_ptr failure;
        #pragma omp parallel
        {
            unique_ptr<void,decltype(&free)> scratch(aligned_alloc(page,reader_scratch),free);
            #pragma omp for schedule(dynamic)
            for (int e = 0; e < experts; ++e) if (slot[e] >= 0) try {
                auto& w = weights[slot[e]];
                auto dst = reinterpret_cast<byte*>(&w);
                for (auto t : tensors) {
                    size_t n = t->bytes/experts;
                    memcpy(dst,t->file->read(t->offset+e*n,n,scratch.get(),reader_scratch),n);
                    dst += n;
                }
                views[e] = {w.gu,w.gu_scale,w.down,w.down_scale};
            } catch (...) {
                #pragma omp critical
                if (!failure) failure = current_exception();
            }
        }
        if (failure) rethrow_exception(failure);
    }
};

// Like the target, a single caller reuses the same scratch on all layers.
struct Scratch {
    float mid[max_batch*routes*dim], part[max_batch*routes*dim];
};

struct Metric {
    int64_t ns = 0;
    array<int,max_batch> panels{};
};

struct Layer {
    int layer, rows;
    vector<int> ids;
    Floats x, gains;

    Layer(int expected, int n) {
        auto read = [](auto* p, size_t count) {
            if (!cin.read(reinterpret_cast<char*>(p),sizeof(*p)*count))
                throw runtime_error("short panel stream");
        };
        read(&layer,1);
        read(&rows,1);
        if (layer != expected || rows != n) throw runtime_error("wrong panel header");
        ids.resize(rows*routes);
        x.resize(rows*dim);
        gains.resize(rows*routes);
        read(ids.data(),ids.size());
        read(x.data(),x.size());
        read(gains.data(),gains.size());
    }

    void run(const Bank& w, Scratch& tmp, const Placement& p, int device, int first, int count,
             int k, bool old, float* y, Metric* m = nullptr) const {
        int slots[experts];
        for (int e = 0; e < experts; ++e)
            slots[e] = p.owner[layer-1][e] == device ? e : -1;
        auto kernel = old ? baseline_moe : cpu_moe;
        for (int j = 0; j < count; j += k) {
            int r = first+j;
            Plan plan(min(count-j,k),ids.data()+r*routes,slots);
            MoE call{nullptr,plan.jobs.data(),x.data()+r*dim,gains.data()+r*routes,
                     tmp.mid,tmp.part,y+j*dim,nullptr,w.views};
            auto start = Clock::now();
            kernel(plan,call);
            auto stop = Clock::now();
            if (m) {
                m->ns += chrono::duration_cast<chrono::nanoseconds>(stop-start).count();
                for (auto& job : plan.jobs) ++m->panels[job.count-1];
            }
        }
    }

    // For L0 only: run both nominal GPU shards on CPU too, in target merge order.
    void merge(const Bank& w, Scratch& tmp, const Placement& p) const {
        Floats out(rows*dim), ref(out.size()), now(out.size()), serial(out.size());
        for (int d : {host,1,0}) {
            run(w,tmp,p,d,0,rows,8,true,ref.data());
            run(w,tmp,p,d,0,rows,8,false,now.data());
            run(w,tmp,p,d,0,rows,1,false,serial.data());
            if (memcmp(now.data(),ref.data(),out.size()*sizeof(float)) ||
                memcmp(now.data(),serial.data(),out.size()*sizeof(float)))
                throw runtime_error("shard mismatch at layer "+to_string(layer));
            for (size_t i = 0; i < out.size(); ++i) out[i] += now[i];
        }
        cout.write(reinterpret_cast<char*>(out.data()),out.size()*sizeof(float)).flush();
    }
};

Placement placement(const string& key) {
    Placement p;
    if (key == "global" || key == "code") {
        auto order = profile_order("profiles.bin",key);
        allocate_hot(order,p,1,42,1550,4030,0);
    } else {
        ifstream order(key);
        allocate_hot(order,p,1,42,1550,4030,0);
    }
    return p;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3 && argc < 6)
        throw invalid_argument("panel_cpu MODEL ROWS [REPEATS K1_ROWS ORDER...]");
    auto cpus = affinity::startup();
    if (cpus.count != 9) throw runtime_error("expected nine physical cores");
    affinity::verify_openmp(cpus);
    Catalog c(argv[1]);
    int rows = stoi(argv[2]);
    if (rows < 1 || rows > 1024) throw invalid_argument("rows");
    auto tmp = make_unique<Scratch>();
    if (argc == 3) {
        auto p = placement("global");
        for (int l = 1; l <= moe_layers; ++l) {
            Layer z(l,rows);
            Bank bank;
            bank.stage(c,l,z.ids.data(),rows);
            z.merge(bank,*tmp,p);
        }
        return 0;
    }
    int repeats = stoi(argv[3]), serial = stoi(argv[4]);
    if (rows%8 || repeats < 1 || (serial != 1 && serial != 8)) throw invalid_argument("shape");
    vector<Placement> policies;
    for (int a = 5; a < argc; ++a) policies.push_back(placement(argv[a]));
    vector<int> order(policies.size());
    iota(order.begin(),order.end(),0);
    vector<Layer> layers;
    for (int l = 1; l <= moe_layers; ++l) layers.emplace_back(l,rows);
    if (cin.peek() != EOF) throw runtime_error("trailing data");
    Floats outputs[2] = {Floats(moe_layers*8*dim),Floats(moe_layers*8*dim)};
    for (int first = 0; first < rows; first += 8) {
        vector<Bank> banks(moe_layers);
        for (int j = 0; j < moe_layers; ++j)
            banks[j].stage(c,j+1,layers[j].ids.data()+first*routes,8);
        // One untimed warm-up. Rotate policies and alternate version order.
        for (int r = -1; r < repeats; ++r) {
            rotate(order.begin(),order.begin()+1,order.end());
            for (int p : order) for (int k : {1,8}) {
                int n = k == 1 ? serial : 8;
                Metric m[2]{};
                int64_t wall[2]{};
                for (int t = 0; t < 2; ++t) {
                    int v = (r+1+first/8+t)%2;
                    // Wall includes slot masks, Plan, CPU kernels and counters,
                    // not staging, other model operations or either GPU shard.
                    auto start = Clock::now();
                    for (int i = 0; i < n; i += k)
                        for (int j = 0; j < moe_layers; ++j)
                            layers[j].run(banks[j],*tmp,policies[p],host,first+i,k,k,v == 0,
                                          outputs[v].data()+(i*moe_layers+j*k)*dim,&m[v]);
                    wall[v] = chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
                }
                if (m[0].panels != m[1].panels ||
                    memcmp(outputs[0].data(),outputs[1].data(),moe_layers*n*dim*sizeof(float)))
                    throw runtime_error("cold mismatch at block "+to_string(first/8));
                if (r < 0) continue;
                cout << first/8 << ' ' << r << ' ' << p << ' ' << k << ' ' << m[0].ns
                     << ' ' << m[1].ns << ' ' << wall[0] << ' ' << wall[1];
                for (int value : m[0].panels) cout << ' ' << value;
                cout << '\n';
            }
        }
        cout.flush();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
