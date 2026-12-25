#include "runtime.hpp"
#include "spec.hpp"
#include "../server/worker.hpp"
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include "../core/cpu_affinity.hpp"
#include <sys/resource.h>
#include <thread>

namespace {
using namespace hy4;
using namespace hy4::target;
using std::cout;

// The loader already charges alignment, staging, metadata, page tables,
// reader stacks and the 2 GiB reserve. Also reserve space for the live
// target: OMP + Engram + telemetry stacks, pinned packets, routing buffers,
// returned logits, trace/replay vectors and per-request state (cap <= 4096).
void ready(const Budget& budget, const Placement& placement) {
    if (placement.host_charge > budget.host_limit || available_ram() < budget.host_reserve)
        throw std::runtime_error("target host budget exhausted");
    for (int d : {0,1}) {
        const auto g = gpu_info(d);
        if (std::min(g.hip_free,g.total-g.used) < budget.gpu_reserve[d])
            throw std::runtime_error("target runtime VRAM reserve exhausted on "+g.name);
    }
}

class Monitor {
    string paths[2];
    size_t high[2]{}, low = SIZE_MAX, samples = 0;
    std::atomic<bool> stop{false};
    std::thread worker;
    void sample() {
        for (int d : {0,1}) {
            size_t n;
            if (!(std::ifstream(paths[d]) >> n)) throw std::runtime_error("VRAM telemetry");
            high[d] = std::max(high[d],n);
        }
        low = std::min(low,available_ram());
        ++samples;
    }
public:
    Monitor() {
        for (int d : {0,1})
            paths[d] = "/sys/bus/pci/devices/"+gpu_info(d).pci+"/mem_info_vram_used";
        sample();
        worker = std::thread([this] {
            try {
                while (!stop.load()) {
                    sample();
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            } catch (...) { stop = true; }
        });
    }
    ~Monitor() {
        stop = true;
        if (worker.joinable()) worker.join();
    }
    void report() {
        if (stop.exchange(true)) throw std::runtime_error("peak sampling failed");
        worker.join();
        sample();
        rusage ru{};
        if (getrusage(RUSAGE_SELF,&ru)) throw std::runtime_error("getrusage");
        cout << R"({"vram_peak_bytes":[)" << high[0] << ',' << high[1]
             << R"(],"samples":)" << samples << R"(,"maxrss_KiB":)" << ru.ru_maxrss
             << R"(,"min_available_bytes":)" << low << "}\n";
    }
};

struct Measurement {
    bool profile;
    explicit Measurement(bool enable) : profile(enable) {}
    Profile p;
    StepStats stats;
    vector<double> calls;
    vector<int> predictions;
    vector<float> run(Target& t, const vector<int>& ids, Trace trace = {}) {
        auto start = Clock::now();
        auto result = t.append(ids,profile && !trace ? &p : nullptr,trace,&stats);
        predictions.insert(predictions.end(),stats.top1.begin(),stats.top1.begin()+ids.size());
        calls.push_back(elapsed(start));
        return result;
    }
    template<class T> static void print(const vector<T>& values) {
        cout << "[";
        for (size_t i = 0; i < values.size(); ++i) cout << (i ? "," : "") << values[i];
        cout << "]";
    }
    void report(const string& mode) const {
        const char* labels[] = {"embed","engram_io","engram_compute","ihc","swa_proj","swa_mla",
                                "dsa_proj","dsa_index","dsa_mla","dense_shared","router_latent",
                                "dispatch","parallel_moe","pcie_sync","lm_head"};
        static_assert(std::size(labels) == Profile::count);
        double total = std::accumulate(calls.begin(),calls.end(),0.);
        cout << R"({"mode":")" << mode << R"(","tokens":)" << predictions.size()
             << R"(,"wall_us":)" << total << R"(,"tok_s":)" << 1.e6*predictions.size()/total
             << R"(,"calls_us":)";
        print(calls);
        cout << R"(,"top1":)";
        print(predictions);
        cout << R"(,"host_wait_us":)" << stats.wait_us << R"(,"waits":)" << stats.waits
             << R"(,"aio_wait_us":)" << stats.aio_wait_us << R"(,"cpu_us":)" << stats.cpu_us
             << R"(,"cold_bytes":)" << stats.cold_jobs*sizeof(Expert)
             << R"(,"copy_bytes":)" << stats.bytes
             << R"(,"graph_launches":)" << stats.graph_launches
             << R"(,"graph_build_us":)" << stats.graph_build_us;
        if (!profile) {
            cout << "}\n";
            return;
        }
        cout << R"(,"us":{)";
        double accounted = 0;
        for (int i = 0; i < Profile::count; ++i) {
            cout << '"' << labels[i] << "\":" << p.us[i] << ',';
            accounted += p.us[i];
        }
        cout << R"("other":)" << total-accounted
             << R"(},"nested_moe_us":[)" << p.gpu_us[0] << ',' << p.gpu_us[1] << ',' << p.cpu_us
             << R"(],"unique_jobs":[)" << p.jobs[0] << ',' << p.jobs[1] << ',' << p.jobs[2]
             << R"(],"pcie_bytes":)" << p.transfers << "}\n";
    }
};

void exercise(Target& target, const vector<int>& prompt, int blocks, const Trace& trace, bool profile) {
    Measurement prefill(profile), decode(profile), verify(profile);
    prefill.run(target,prompt,trace);
    int next = prefill.predictions.back();
    if (!trace) prefill.report("prefill");
    double maxdiff = 0, sum = 0;
    int matches = 0;
    for (int iter = 0; iter < blocks; ++iter) {
        int saved = target.length();
        vector<int> candidates;
        vector<float> serial;
        serial.reserve(8*vocab);
        for (int j = 0; j < 8; ++j) {
            candidates.push_back(next);
            auto y = decode.run(target,{next});
            serial.insert(serial.end(),y.begin(),y.end());
            next = decode.predictions.back();
        }
        target.rewind(saved);
        auto packed = verify.run(target,candidates);
        auto state = target.capture();
        if (state.k != 8 || state.length != saved+8 || !state.hidden || !state.kv.back())
            throw std::runtime_error("invalid target capture");
        for (int i = 0; i < 8; ++i)
            matches += decode.predictions[iter*8+i] == verify.predictions[iter*8+i];
        for (size_t i = 0; i < packed.size(); ++i) {
            double d = std::abs(double(packed[i])-serial[i]);
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite verify difference");
            maxdiff = std::max(maxdiff,d);
            sum += d;
        }
        if (trace) {
            trace("greedy",serial.data(),serial.size()*sizeof(float));
            trace("verify",packed.data(),packed.size()*sizeof(float));
        }
        next = verify.predictions.back();
    }
    decode.report("decode_k1");
    verify.report("verify_k8");
    cout << R"({"replay_max":)" << maxdiff << R"(,"replay_mean":)" << sum/(blocks*8*vocab)
         << R"(,"top1_matches":)" << matches << "}\n";
    if (matches != 8*blocks || maxdiff > 0.01)
        throw std::runtime_error("K8 replay diverged from serial decode");
    if (trace) {
        target.rewind(0);
        vector<float> single;
        for (int id : prompt) {
            auto y = target.append({id});
            single.insert(single.end(),y.begin(),y.end());
        }
        trace("incremental",single.data(),single.size()*sizeof(float));
    }
}

void report(const Generation& g, const string& mode) {
    size_t cold = 0, copies = 0, waits = 0;
    double cpu = 0, sync = 0;
    for (const auto& r : g.rounds) {
        cold += r.stats.cold_jobs*sizeof(Expert);
        copies += r.stats.bytes;
        waits += r.stats.waits;
        cpu += r.stats.cpu_us;
        sync += r.stats.wait_us;
        if (mode == "serial") continue;
        cout << R"({"pos":)" << r.position << R"(,"anchor":)" << r.anchor
             << R"(,"width":)" << r.predictions.size() << R"(,"commit":)" << r.committed
             << R"(,"budget":)" << r.budget << R"(,"beam":)" << r.beam
             << R"(,"leaf_slot":)" << r.leaf_slot << R"(,"sibling":)" << r.sibling
             << R"(,"leaf_hit":)" << r.leaf_hit
             << R"(,"suffix_order":)" << r.suffix_order << R"(,"shared":)" << r.shared
             << R"(,"agreement":)" << r.agreement << R"(,"price":)" << r.price
             << R"(,"forecast_bytes":)" << r.forecast_bytes << R"(,"draft_us":)" << r.draft_us
             << R"(,"draft_readback_us":)" << r.readback_us
             << R"(,"verify_us":)" << r.verify_us << R"(,"round_us":)" << r.wall_us
             << R"(,"cold_bytes":)" << r.stats.cold_jobs*sizeof(Expert)
             << R"(,"copy_bytes":)" << r.stats.bytes << R"(,"cpu_us":)" << r.stats.cpu_us
             << R"(,"waits":)" << r.stats.waits << R"(,"sync_us":)" << r.stats.wait_us
             << R"(,"aio_us":)" << r.stats.aio_wait_us << R"(,"target":)";
        Measurement::print(r.predictions);
        if (r.audited) {
            cout << R"(,"pre_norm":)";
            Measurement::print(vector<int>(std::begin(r.pre_norm.ids),std::end(r.pre_norm.ids)));
        }
        if (r.drafted) {
            if (r.beam > 1) {
                cout << R"(,"greedy":)";
                Measurement::print(vector<int>(std::begin(r.greedy.ids),std::end(r.greedy.ids)));
            }
            cout << R"(,"draft":)";
            Measurement::print(vector<int>(std::begin(r.draft.ids),std::end(r.draft.ids)));
            cout << R"(,"confidence":)";
            Measurement::print(vector<float>(std::begin(r.draft.confidence),std::end(r.draft.confidence)));
        } else if (r.budget > 1) {
            cout << R"(,"suffix":)";
            Measurement::print(vector<int>(r.draft.ids,r.draft.ids+r.budget-1));
        }
        cout << "}\n";
    }
    size_t decoded = g.tokens.size()-1;
    cout << R"({"mode":")" << mode << R"(","rounds":)" << g.rounds.size()
         << R"(,"decoded":)" << decoded << R"(,"prefill_us":)" << g.prefill_us
         << R"(,"wall_us":)" << g.decode_us << R"(,"cpu_us":)" << cpu
         << R"(,"sync_us":)" << sync << R"(,"waits":)" << waits
         << R"(,"cold_bytes":)" << cold << R"(,"copy_bytes":)" << copies
         << R"(,"tok_s":)" << (decoded ? 1e6*decoded/g.decode_us : 0.)
         << R"(,"AL":)" << (decoded ? double(decoded)/g.rounds.size() : 0.)
         << R"(,"tokens":)";
    Measurement::print(g.tokens);
    cout << "}\n";
}

int number(const char* text) {
    size_t end;
    int n = std::stoi(text,&end);
    if (text[end]) throw std::invalid_argument("expected integer");
    return n;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace hy4;
    using namespace hy4::target;
    cout << std::unitbuf << std::setprecision(12);
    if (argc < 4) throw std::invalid_argument("target MODEL parity DIR | bench BLOCKS | speed BLOCKS | serve CAP | {decode|spec|check|check8|audit} N ID...");
    string mode = argv[2];
    bool worker = mode == "serve";
    bool speculative = worker || mode == "spec" || mode == "check" || mode == "check8" || mode == "audit";
    Trace trace;
    int count = 1;
    vector<int> prompt{802,8778,299,12749,341};
    if (mode == "parity" && argc == 4) {
        trace = [dir=string(argv[3])](const string& key,const void* data,size_t n) {
            std::ofstream out(dir+"/"+key+".bin",std::ios::binary);
            out.exceptions(std::ios::failbit|std::ios::badbit);
            out.write(static_cast<const char*>(data),n);
            out.close();
        };
        trace("ids",prompt.data(),prompt.size()*sizeof(int));
    } else if ((mode == "bench" || mode == "speed") && argc == 4) {
        count = number(argv[3]);
        if (count < 1 || count > 8) throw std::invalid_argument("expected 1..8 blocks");
    } else if (worker && argc == 4) {
        count = number(argv[3]);
        if (count < 2 || count > 4096) throw std::invalid_argument("expected capacity 2..4096");
    } else if (!worker && (mode == "decode" || speculative) && argc >= 5) {
        count = number(argv[3]);
        prompt.clear();
        for (int i = 4; i < argc; ++i) {
            int id = number(argv[i]);
            if (id < 0 || id >= vocab || id == 120002 || id == 120120 || id == 120124)
                throw std::invalid_argument("invalid unpadded text token");
            prompt.push_back(id);
        }
        if (count <= 0 || count > 4096 || prompt.size()+count > 4096)
            throw std::invalid_argument("invalid decode length");
    } else throw std::invalid_argument("bad target arguments");
    int cap = worker ? count : std::max(512,int(prompt.size())+count);
    const char* size = std::getenv("HY4_LC_BEAM");
    const char* swap = std::getenv("HY4_LC_LEAF_SWAP");
    int beam = size ? number(size) : 1;
    int leaf = swap ? number(swap) : 0;
    if ((beam != 1 && beam != 2 && beam != 4) || (leaf && (leaf != 1 || beam == 1)))
        throw std::invalid_argument("HY4_LC_BEAM=1|2|4; HY4_LC_LEAF_SWAP=1 requires beam 2/4");
    const auto cores = affinity::startup();
    Catalog catalog(argv[1]);
    Monitor monitor;
    auto start = Clock::now();
    Budget budget;
    static_assert(host_ceiling == 57*GiB);
    budget.host_limit = 57*GiB;
    budget.host_reserve = 2*GiB;
    budget.extra_host_bytes = 192*MiB;
    budget.readers = cores.count;
    budget.omit_vision = true;
    budget.omit_draft = !speculative;
    budget.gpu_overhead = 512*MiB;
    if (const char* path = std::getenv("HY4_RANKS")) {
        std::ifstream file(path);
        for (int l = 1; l < layers; ++l)
            for (int& rank : budget.expert_rank[l])
                if (!(file >> rank)) throw std::runtime_error("missing expert ranks");
        if (!(file >> std::ws).eof()) throw std::runtime_error("extra expert ranks");
    }
    Model model(catalog,budget);
    auto& p = model.placement();
    cout << R"({"load_s":)" << elapsed(start)/1e6 << R"(,"ranked":)"
         << !budget.expert_rank.empty() << R"(,"experts":[)" << p.gpu_experts[0]
         << ',' << p.gpu_experts[1] << ',' << experts-p.gpu_experts[0]-p.gpu_experts[1]
         << R"(],"payload_bytes":[)" << p.gpu_bytes[0] << ',' << p.gpu_bytes[1] << ',' << p.host_bytes
         << R"(],"host_limit":)" << budget.host_limit << R"(,"host_charge":)" << p.host_charge
         << R"(,"cores":)" << cores.count << R"(,"lc_beam":)" << beam
         << R"(,"leaf_swap":)" << leaf << R"(,"capacity":)" << cap << "}\n";
    Target target(catalog,model,cap);
    if (const char* graphs = std::getenv("HY4_GRAPH")) target.enable_graphs(string(graphs) == "1");
    affinity::verify_openmp(cores);
    if (!speculative) ready(budget,p);
    if (speculative) {
        HY4_HIP(hipSetDevice(0));
        hy4::runtime::Weights w(catalog,&model);
        hy4::runtime::DFly draft(w,hy4::runtime::Activations::dynamic_fp8,beam);
        ready(budget,p);
        if (worker) {
            hy4::server::serve(target,cap,[&](const vector<int>& ids, int n, Options opt) {
                opt.leaf_swap = leaf;
                return generate(target,ids,n,&draft,opt);
            },std::cin,cout);
            return 0;
        }
        Options opt;
        opt.leaf_swap = leaf;
        opt.adaptive = mode != "check8";
        opt.audit = mode == "audit";
        if (const char* input = std::getenv("HY4_PRE_NORM")) opt.pre_norm = string(input) == "1";
        if (opt.audit) {
            report(generate(target,prompt,count,&draft,opt),"audit");
            monitor.report();
            return 0;
        }
        cout << R"({"fusion":")" << (opt.pre_norm ? "pre" : "post") << "\"}\n";
        Generation reference{};
        if (mode != "spec") {
            reference = generate(target,prompt,count);
            report(reference,"serial");
            target.rewind(0);
        }
        auto result = generate(target,prompt,count,&draft,opt);
        report(result,mode == "check8" ? "full" : "adaptive");
        if (mode != "spec") {
            if (reference.tokens != result.tokens)
                throw std::runtime_error("speculative greedy mismatch");
            cout << R"({"matched":)" << result.tokens.size() << "}\n";
        }
    } else if (mode == "decode") {
        StepStats stats;
        int id = 0;
        for (size_t i = 0; i < prompt.size(); i += max_batch) {
            auto end = std::min(prompt.size(),i+max_batch);
            target.append(vector<int>(prompt.begin()+i,prompt.begin()+end),nullptr,{},&stats);
            id = stats.top1[end-i-1];
        }
        for (int i = 0; i < count; ++i) {
            cout << R"({"token":)" << id << "}\n";
            if (id == 120025 || i+1 == count) break;
            target.append({id},nullptr,{},&stats);
            id = stats.top1[0];
        }
    } else exercise(target,prompt,count,trace,mode == "bench");
    monitor.report();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "target: " << e.what() << '\n';
    return 1;
}
