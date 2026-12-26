#include "engine.hpp"
#include "../target/measure.hpp"
#include <iomanip>
#include <time.h>

namespace {
using namespace hy4;
using namespace hy4::target;
using namespace hy4::prefill;
using std::cout;

int number(const char* arg) {
    size_t n;
    int v = std::stoi(arg,&n);
    if (arg[n]) throw std::invalid_argument("integer argument");
    return v;
}

void run(Weights weights, const vector<int>& ids, int batch, int lo, int hi, Policy policy,
         bool audit, const string& mode, const string& dir, const string& label) {
    const int n = int(ids.size());
    const bool sweep = mode=="sweep", parity = mode=="parity", save = hi<layers && !sweep;
    std::ifstream in;
    std::ofstream out;
    if (lo) {
        in.exceptions(std::ios::failbit|std::ios::badbit);
        in.open(dir+"/in.bin",std::ios::binary|std::ios::ate);
        if (in.tellg() != std::streamoff(n*4*width*sizeof(float)))
            throw std::runtime_error("wrong iHC checkpoint size");
        in.seekg(0);
    }
    if (save) {
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(dir+"/out.bin",std::ios::binary);
    }
    vector<float> io((lo||save)?batch*4*width:0), result;
    Stats s;
    auto init = Clock::now();
    HY4_HIP(hipSetDevice(0));
    Context session(weights.c,n,batch,kv_format(n),lo,hi);
    Engine engine(weights,session,batch,lo,hi,policy,audit,s);
    double init_ms = elapsed(init)/1000;
    auto start = Clock::now();
    int chunks = 0;
    for (int b = 0; b < n; b += batch) {
        int k = std::min(batch,n-b);
        size_t bytes = k*4*width*sizeof(float);
        if (lo) in.read(reinterpret_cast<char*>(io.data()),bytes);
        int rows = parity ? k : int(hi==layers && b+k==n);
        auto y = engine.append(vector<int>(ids.begin()+b,ids.begin()+b+k),
                               lo?io.data():nullptr,save?io.data():nullptr,rows,sweep);
        if (save) out.write(reinterpret_cast<const char*>(io.data()),bytes);
        result.insert(result.end(),y.begin(),y.end());
        ++chunks;
    }
    if (save) out.close();
    int token = -1;
    uint64_t argmax_ns = 0;
    if (hi==layers) {
        if (result.size()!=size_t(parity?n:1)*vocab) throw std::logic_error("logit size");
        for (float v : result) if (!std::isfinite(v)) throw std::runtime_error("logit not finite");
        auto row = result.end()-vocab;
        token = int(std::max_element(row,result.end())-row);
        // Linux CLOCK_MONOTONIC is shared with the driver's monotonic_ns().
        // Record readiness before writing logits or blocking on the log pipe.
        timespec stamp{};
        if (clock_gettime(CLOCK_MONOTONIC,&stamp)) throw std::runtime_error("monotonic clock");
        argmax_ns = uint64_t(stamp.tv_sec)*1000000000 + stamp.tv_nsec;
    }
    double us = elapsed(start);
    if (!result.empty()) {
        std::ofstream f;
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.open(dir+"/"+label+".f32",std::ios::binary);
        f.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
        f.close();
    }
    size_t expected = size_t(n)*routes*(hi-std::max(1,lo));
    if (s.hits[0]+s.hits[1]+s.hits[2]!=expected)
        throw std::logic_error("incomplete MoE");
    cout << "{\"run\":\"" << label << "\",\"first\":" << lo << ",\"end\":" << hi
         << ",\"batch\":" << batch << ",\"policy\":\""
         << (policy == Policy::cpu ? "cpu" : policy == Policy::split ? "split" : "stream") << '"'
         << ",\"n\":" << n << ",\"blocks\":" << chunks << ",\"init_ms\":" << init_ms
         << ",\"wall_us\":" << us << ",\"first_token\":" << token << ",\"argmax_ns\":" << argmax_ns
         << ",\"dsa_ranked\":" << s.sparse << ",\"swa_evicted\":" << s.evicted
         << ",\"checked_dsa\":" << s.checked_dsa << ",\"checked_swa\":" << s.checked_swa
         << ",\"max_mla_abs\":" << s.max_mla_error
         << ",\"engram_rows\":" << s.unique_rows << ",\"io_wait_us\":" << s.wait_io_us
         << ",\"router_ready_us\":" << s.ready_us << ",\"moe_path_us\":" << s.moe_us << ",\"audit_attn_us\":" << s.attention_us
         << ",\"shared_overlap\":" << int(s.shared_overlap)
         << ",\"cpu_us\":" << s.cpu_us << ",\"peer_wait_us\":" << s.peer_wait_us
         << ",\"cold\":" << s.cold << ",\"streamed\":" << s.streamed
         << ",\"hits\":[" << s.hits[0] << ',' << s.hits[1] << ',' << s.hits[2] << "]}\n";
}
} // namespace

int main(int argc, char** argv) try {
    cout << std::unitbuf << std::setprecision(12);
    if (argc!=9) throw std::invalid_argument("MODEL mode DIR B first end cpu|stream|split audit");
    string mode=argv[2], dir=argv[3], policy=argv[7];
    int k=number(argv[4]), lo=number(argv[5]), hi=number(argv[6]);
    bool audit=number(argv[8])!=0;
    if (k<1 || k>1024 || lo<0 || hi<=lo || hi>layers ||
        (policy!="cpu" && policy!="stream" && policy!="split"))
        throw std::invalid_argument("batch, range or policy");
    std::ifstream f(dir+"/ids.txt");
    vector<int> ids;
    int id;
    while (f>>id) {
        if (id<0 || id>=vocab || id==120002 || id==120120 || id==120124 || ids.size()>=131072)
            throw std::invalid_argument("invalid ID or length");
        ids.push_back(id);
    }
    int n = int(ids.size());
    if (!f.eof() || !n || (mode=="parity" && (n!=5 || lo || hi!=layers || k!=5)) ||
        (mode=="sweep" && (n!=1024 || k!=1024 || lo || hi!=2)) ||
        (mode!="parity" && mode!="sweep" && mode!="prefill"))
        throw std::invalid_argument("mode or prompt");
    LoadAffinity affinity;
    Catalog catalog(argv[1]);
    Monitor monitor;
    auto start = Clock::now();
    Budget budget;
    budget.omit_vision = budget.omit_draft = true;
    budget.first_layer=lo;
    budget.end_layer=hi;
    // Keep the same resident limit across checkpointed intervals.
    budget.expert_limit={32,96};
    budget.gpu_overhead=384*MiB;
    Layout layout{n,k,kv_format(n)};
    layout.reserve(budget);
    expert_policy(budget);
    if (budget.cold_format == ColdFormat::mixedbit && (mode != "prefill" || policy != "cpu"))
        throw std::invalid_argument("mixedbit requires prefill mode and CPU cold");
    Model model(catalog,budget);
    auto& p=model.placement();
    cout << "{\"load_s\":" << elapsed(start)/1.e6 << ",\"gpu_experts\":["
         << p.gpu_experts[0] << ',' << p.gpu_experts[1] << "],\"expert_slots\":["
         << p.gpu_slots[0] << ',' << p.gpu_slots[1] << "],\"kv\":\"" << name(layout.format)
         << "\",\"cold_format\":\"" << (p.cold_format == ColdFormat::mixedbit ? "mixedbit" : "w4")
         << "\",\"gpu_pci\":[\"" << gpu_info(0).pci << "\",\"" << gpu_info(1).pci << "\"]"
         << ",\"host_bytes\":" << p.host_bytes << ",\"host_charge\":" << p.host_charge
         << ",\"host_limit\":" << budget.host_limit << "}\n";
    affinity.restore();
    Weights w{catalog,model};
    if (mode=="parity") {
        run(w,ids,5,0,layers,Policy::cpu,false,mode,dir,"cpu");
        run(w,ids,3,0,layers,Policy::cpu,false,mode,dir,"ragged");
        run(w,ids,5,0,layers,Policy::split,false,mode,dir,"split");
        run(w,ids,5,0,layers,Policy::stream,false,mode,dir,"stream");
    } else {
        auto chosen = policy=="cpu" ? Policy::cpu : policy=="stream" ? Policy::stream : Policy::split;
        run(w,ids,k,lo,hi,chosen,audit,mode,dir,mode);
    }
    monitor.report();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "prefill: " << e.what() << '\n';
    return 1;
}
