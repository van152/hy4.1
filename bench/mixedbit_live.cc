// A0 fixed-prefix logit screen and independent decode/verify measurements.
// Build from repo root: make -f bench/mixedbit_live.mk
#include "../engine/target/measure.hpp"
#include "../engine/target/layout.hpp"
#include "../engine/target/spec.hpp"
#include "../engine/target/runtime.hpp"
#include "../engine/core/cpu_affinity.hpp"
#include <iomanip>
#include "mixedbit_refine.hpp"

namespace {
using namespace hy4;
using namespace hy4::target;
using std::cout;

void ready() {
    if (available_ram() < 2*GiB) throw std::runtime_error("host reserve");
    for (int d : {0,1}) {
        const auto g = gpu_info(d);
        if (std::min(g.hip_free,g.total-g.used) < 768*MiB)
            throw std::runtime_error("VRAM reserve");
    }
}

void result(const char* name, const Generation& g) {
    size_t jobs = 0, rows = 0;
    double cpu = 0;
    for (auto& r : g.rounds) {
        jobs += r.stats.cold_jobs;
        rows += r.predictions.size();
        cpu += r.stats.cpu_us;
    }
    if (g.cancelled || g.rounds.empty() || !jobs || g.decode_us <= 0)
        throw std::runtime_error("empty measurement");
    cout << ",\"" << name << "\":{\"us\":" << g.decode_us << ",\"cpu_us\":" << cpu
         << ",\"jobs\":" << jobs << ",\"rows\":" << rows << ",\"rounds\":" << g.rounds.size()
         << ",\"first\":" << g.rounds.front().committed << ",\"ids\":[";
    for (size_t i = 0; i < g.tokens.size(); ++i) cout << (i ? "," : "") << g.tokens[i];
    cout << "]}";
}

void speed(Target& t, runtime::DFly& draft, const vector<int>& prompt, int n) {
    t.rewind(0);
    auto serial = generate(t,prompt,n);
    result("k1",serial);
    if (serial.tokens.size() != size_t(n) || (n-1)%8)
        throw std::runtime_error("need full K8 blocks");
    // Verify exactly the same committed sequence in unpadded blocks.
    t.rewind(0);
    for (size_t i = 0; i < prompt.size(); i += 8) {
        auto it = prompt.begin()+i;
        t.greedy({it,prompt.begin()+std::min(prompt.size(),i+8)});
    }
    StepStats stats{};
    auto start = Clock::now();
    for (int i = 0; i < n-1; i += 8) {
        auto it = serial.tokens.begin()+i;
        auto ids = t.greedy({it,it+8},&stats);
        if (ids.size() != 8 || !std::equal(ids.begin(),ids.end(),it+1))
            throw std::runtime_error("K1/K8 mismatch");
    }
    double us = elapsed(start);
    cout << ",\"k8\":{\"rows\":" << n-1 << ",\"us\":" << us
         << ",\"jobs\":" << stats.cold_jobs << ",\"cpu_us\":" << stats.cpu_us << "}";
    for (bool online : {false,true}) {
        t.rewind(0);
        Options opt;
        opt.online_width = opt.adaptive = online;
        auto spec = generate(t,prompt,n,&draft,opt);
        if (serial.tokens != spec.tokens) throw std::runtime_error("spec mismatch");
        result(online ? "online" : "full",spec);
    }
}

// A single unpruned proposal from exactly the just-scored prefix. Roll
// back all trial rows before resuming the observed continuation.
void first_round(Target& t, runtime::DFly& draft, int anchor) {
    int n = t.length();
    Queue queue(t.tail());
    runtime::HybridPlan plan;
    plan.ids[0] = anchor;
    double readback = 0;
    auto proposal = draft.propose(anchor,prefix(t.capture()),queue.s,&readback);
    if (proposal.beam > 1 || anchor == eos) throw std::runtime_error("expected greedy DFly");
    for (int i = 0; i < max_batch-1; ++i) {
        int id = proposal.ids[i];
        if (unsigned(id) >= runtime::vocab || id == eos || id == runtime::pad ||
            id == 120120 || id == 120124) break;
        plan.ids[plan.rows++] = id;
    }
    auto top = t.greedy({plan.ids,plan.ids+plan.rows});
    if (int(top.size()) != plan.rows) throw std::runtime_error("incomplete verification");
    t.rewind(n);
    cout << ",\"p" << n << "\":{\"anchor\":" << anchor << ",\"rows\":" << plan.rows
         << ",\"first\":" << 1+plan.accepted(top.data()) << "}";
}

void quality(Target& t, const vector<int>& ids, const string& path, runtime::DFly* draft) {
    t.rewind(0);
    std::ofstream out;
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.open(path,std::ios::binary);
    StepStats stats{};
    for (int i = 0; i < 48; i += 8) {
        auto it = ids.begin()+i;
        auto logits = t.append({it,it+8},nullptr,{},&stats);
        if (logits.size() != 8*runtime::vocab) throw std::runtime_error("short append");
        out.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
        if (draft && (i+8)%24 == 0)
            first_round(t,*draft,best(logits.data()+7*runtime::vocab));
    }
    out.close();
    if (!stats.cold_jobs) throw std::runtime_error("no cold routes");
    cout << ",\"jobs\":" << stats.cold_jobs;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 6) throw std::invalid_argument(
        "mixedbit_live MODEL CAP {quality|screen|speed|first|long} INPUT OUTDIR");
    const auto cores = affinity::startup();
    if (cores.count != 9) throw std::runtime_error("need 9 safe cores");
    int cap = std::stoi(argv[2]);
    string mode = argv[3];
    if (mode != "quality" && mode != "screen" && mode != "speed" && mode != "first" && mode != "long")
        throw std::invalid_argument("mode");
    Config cfg;
    if ((mode == "long" && cap != 32768 && cap != 131072) || (mode != "long" && cap != 512))
        throw std::invalid_argument("capacity does not match benchmark mode");
    cfg.greedy = GreedyMode::device;
    cfg.format = kv_format(cap);
    if (cfg.format != KVFormat::q8_0_v1) throw std::invalid_argument("need HY4_KV=q8_0");
    cfg.policy = prefill::Policy::cpu;
    cfg.chunk = cap > 4096 ? 128 : 0;
    Budget b;
    expert_policy(b);
    if (b.expert_profile != "global" || topology(std::getenv("HY4_TOPOLOGY")) != Topology::A0)
        throw std::invalid_argument("need A0 global");
    b.omit_vision = b.partial_stripes = true;
    b.readers = cores.count;
    b.extra_host_bytes = 192*MiB;
    const auto enhance = std::getenv("HY4_BENCH_HYR");
    if (enhance) {
        if (string(enhance)!="1" || b.cold_format!=ColdFormat::mixedbit)
            throw std::invalid_argument("HY4_BENCH_HYR=1 requires HYCB");
        b.extra_host_bytes += cold::refine::Reader::charge;
    }
    b.gpu_overhead = 512*MiB;
    b.ring_slots = 8;
    Layout layout{cap,cfg.chunk,cfg.format};
    layout.reserve(b);
    Catalog cat(argv[1]);
    Monitor mon;
    auto start = Clock::now();
    Model m(cat,b);
    auto& p = m.placement();
    const size_t cold = moe_layers*experts-p.gpu_slots[0]-p.gpu_slots[1];
    std::ofstream owners;
    owners.exceptions(std::ios::badbit|std::ios::failbit);
    owners.open(string(argv[5])+"/"+mode+".i8",std::ios::binary);
    for (auto& row : p.owner)
        owners.write(reinterpret_cast<const char*>(row.data()),row.size());
    owners.close();
    cout << std::unitbuf << std::setprecision(12)
         << "{\"cap\":" << cap << ",\"kv\":\"" << name(cfg.format)
         << "\",\"kv_bytes\":" << layout.cache() << ",\"load_s\":" << elapsed(start)/1e6
         << ",\"mixed\":" << int(p.cold_format == ColdFormat::mixedbit)
         << ",\"profile\":\"" << p.expert_profile << "\",\"slots\":[" << p.gpu_slots[0]
         << ',' << p.gpu_slots[1] << ',' << cold << "],\"arena\":" << p.host_arena
         << ",\"host_reserve\":" << b.host_reserve << ",\"chunk\":" << cfg.chunk
         << ",\"mode\":\"" << mode << "\",\"topology\":\"A0\""
         << ",\"host_charge\":" << p.host_charge << ",\"w4_bytes\":" << cold*sizeof(Expert)
         << ",\"payload\":" << p.host_bytes << "}\n";
    std::unique_ptr<cold::refine::Reader> reader;
    if (enhance) {
        reader = std::make_unique<cold::refine::Reader>(m,b.cold_cache+".hyr");
        cold::refine::active = reader.get();
        cout << "{\"refine_charge\":" << cold::refine::Reader::charge
             << ",\"load_bound_s\":" << elapsed(start)/1e6 << "}\n";
    }
    Target target(cat,m,cap,{},{},cfg);
    affinity::verify_openmp(cores);
    HY4_HIP(hipSetDevice(target.tail()));
    runtime::Weights w(cat,&m);
    runtime::DFly draft(w,runtime::Activations::dynamic_fp8,1);
    ready();
    std::ifstream in(argv[4]);
    string domain;
    int trials = 0;
    while (in >> domain) {
        if (domain != "code" && domain != "zh" && domain != "math" && domain != "en")
            throw std::invalid_argument("domain");
        vector<int> ids(49);
        for (auto& id : ids)
            if (!(in >> id) || unsigned(id) >= runtime::vocab) throw std::invalid_argument("IDs");
        cout << "{\"domain\":\"" << domain << "\",\"input\":[";
        for (size_t i = 0; i < ids.size(); ++i) cout << (i ? "," : "") << ids[i];
        cout << ']';
        if (mode == "quality" || mode == "screen")
            quality(target,ids,string(argv[5])+"/"+domain+".f32",mode == "screen" ? &draft : nullptr);
        else if (mode == "speed") speed(target,draft,{ids.begin(),ids.begin()+24},17);
        else if (mode == "first") {
            Options opt;
            opt.adaptive = false;
            for (int n : {24,48}) {
                target.rewind(0);
                auto g = generate(target,{ids.begin(),ids.begin()+n},9,&draft,opt);
                result(n == 24 ? "p24" : "p48",g);
            }
        } else {
            target.rewind(0);
            auto g = generate(target,{ids.begin(),ids.begin()+24},5,&draft);
            if (g.bulk_rows != 24 || g.tokens.size() != 5) throw std::runtime_error("incomplete bulk");
            cout << ",\"bulk_rows\":" << g.bulk_rows << ",\"chunks\":" << g.bulk_chunks;
            result("long",g);
        }
        if (reader) cout << ",\"cumulative_reads\":" << reader->reads << ",\"hits\":" << reader->hits
                         << ",\"bytes\":" << reader->bytes;
        cout << "}\n";
        ++trials;
    }
    if (!trials || !in.eof()) throw std::invalid_argument("input");
    ready();
    if (reader && !reader->reads) throw std::runtime_error("HYR1 not used");
    mon.report();
    cold::refine::active = nullptr;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
