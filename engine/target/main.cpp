#include "runtime.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sched.h>
#include <sys/resource.h>
#include <thread>

namespace {
using namespace hy4;
using namespace hy4::target;
using std::cout;

// libgomp binds the initial thread before main. Otherwise all std::thread
// readers inherit one physical core. Only use CPUs in the OpenMP places.
class LoadAffinity {
    cpu_set_t initial{};
public:
    LoadAffinity() {
        if (sched_getaffinity(0,sizeof(initial),&initial)) throw std::runtime_error("getaffinity");
        cpu_set_t readers = initial;
        for (int p = 0; p < omp_get_num_places(); ++p) {
            vector<int> cpus(omp_get_place_num_procs(p));
            omp_get_place_proc_ids(p,cpus.data());
            for (int cpu : cpus) CPU_SET(cpu,&readers);
        }
        if (sched_setaffinity(0,sizeof(readers),&readers)) throw std::runtime_error("reader affinity");
    }
    void restore() const {
        if (sched_setaffinity(0,sizeof(initial),&initial)) throw std::runtime_error("decode affinity");
    }
};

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
    vector<double> calls;
    vector<int> predictions;
    vector<float> run(Target& t, const vector<int>& ids, Trace trace = {}) {
        auto start = Clock::now();
        auto result = t.append(ids,profile && !trace ? &p : nullptr,trace);
        for (size_t i = 0; i < ids.size(); ++i) {
            auto row = result.data()+i*vocab;
            auto best = std::max_element(row,row+vocab);
            if (!std::isfinite(*best)) throw std::runtime_error("nonfinite output");
            predictions.push_back(int(best-row));
        }
        calls.push_back(elapsed(start));
        return result;
    }
    template<class T> static void print(const T& values) {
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
             << R"(],"cold_m_1_to_8":)";
        print(p.cold_m);
        cout << R"(,"pcie_bytes":)" << p.transfers << "}\n";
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
    if (argc < 4) throw std::invalid_argument("target MODEL parity DIR | bench BLOCKS | speed BLOCKS | decode N ID...");
    string mode = argv[2];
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
    } else if (mode == "decode" && argc >= 5) {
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
    int cap = std::max(512,int(prompt.size())+count);
    LoadAffinity affinity;
    Catalog catalog(argv[1]);
    Monitor monitor;
    auto start = Clock::now();
    Budget budget;
    budget.omit_vision = true;
    budget.omit_draft = true;
    budget.gpu_overhead = 512*MiB;
    if (const char* path = std::getenv("HY4_EXPERT_MAP")) budget.expert_map = path;
    Model model(catalog,budget);
    auto& p = model.placement();
    cout << R"({"load_s":)" << elapsed(start)/1e6;
    if (budget.expert_map.empty())
        cout << R"(,"experts":[)" << p.gpu_experts[0] << ',' << p.gpu_experts[1] << ','
             << experts-p.gpu_experts[0]-p.gpu_experts[1] << ']';
    cout << R"(,"expert_slots":[)" << p.gpu_slots[0] << ',' << p.gpu_slots[1] << ','
         << moe_layers*experts-p.gpu_slots[0]-p.gpu_slots[1]
         << R"(],"payload_bytes":[)" << p.gpu_bytes[0] << ',' << p.gpu_bytes[1] << ',' << p.host_bytes
         << R"(],"capacity":)" << cap << "}\n";
    affinity.restore();
    Target target(catalog,model,cap);
    if (mode == "decode") {
        vector<float> y;
        for (size_t i = 0; i < prompt.size(); i += max_batch) {
            auto end = std::min(prompt.size(),i+max_batch);
            y = target.append(vector<int>(prompt.begin()+i,prompt.begin()+end));
        }
        for (int i = 0; i < count; ++i) {
            auto row = y.end()-vocab;
            int id = int(std::max_element(row,y.end())-row);
            cout << R"({"token":)" << id << "}\n";
            if (id == 120025 || i+1 == count) break;
            y = target.append({id});
        }
    } else exercise(target,prompt,count,trace,mode == "bench");
    monitor.report();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "target: " << e.what() << '\n';
    return 1;
}
