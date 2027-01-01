#include "measure.hpp"
#include "layout.hpp"
#include "../kernels/cold_mixedbit.hpp"
#include "spec.hpp"
#include "lora.hpp"
#include "telemetry.hpp"
#include "../server/worker.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <optional>
#include <sstream>

// The runtime ships Jansson without development headers (as in spec.cpp).
#if __has_include(<jansson.h>)
#include <jansson.h>
#else
extern "C" {
struct json_t;
struct json_error_t;
json_t* json_load_file(const char*, size_t, json_error_t*);
void json_delete(json_t*);
json_t* json_object_get(const json_t*, const char*);
int json_unpack(json_t*, const char*, ...);
}
#endif
#include "../core/cpu_affinity.hpp"

namespace {
using namespace hy4;
using namespace hy4::target;
using std::cout;

// Workspaces and KV are already allocated. Recheck the remaining safety
// margin rather than charging those allocations twice at READY.
void ready(const Budget& budget, const Placement& placement) {
    if (placement.host_charge > budget.host_limit || available_ram() < 2*GiB)
        throw std::runtime_error("target host budget exhausted");
    std::array<size_t,2> free{};
    for (int d : {0,1}) {
        const auto g = gpu_info(d);
        free[d] = std::min(g.hip_free,g.total-g.used);
        if (free[d] < 768*MiB)
            throw std::runtime_error("target runtime VRAM reserve exhausted on "+g.name+
                                     ": "+std::to_string(free[d]/MiB)+" MiB free");
    }
    std::cerr << "target ready free bytes: " << free[0] << ',' << free[1] << '\n';
}
struct Measurement {
    bool profile, replay;
    Measurement(bool profile, bool replay) : profile(profile), replay(replay) {}
    Profile p;
    StepStats stats;
    vector<double> calls;
    vector<int> predictions;
    vector<float> run(Target& t, const vector<int>& ids, Trace trace = {}) {
        auto start = Clock::now();
        vector<float> result;
        if (replay) {
            result = t.append(ids,profile && !trace ? &p : nullptr,trace,&stats);
            predictions.insert(predictions.end(),stats.top1.begin(),stats.top1.begin()+ids.size());
        } else {
            auto top = t.greedy(ids,&stats);
            predictions.insert(predictions.end(),top.begin(),top.end());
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
        cout << R"(,"host_wait_us":)" << stats.wait_us << R"(,"waits":)" << stats.waits
             << R"(,"aio_wait_us":)" << stats.aio_wait_us << R"(,"cpu_us":)" << stats.cpu_us
             << R"(,"cold_bytes":)" << stats.cold_bytes
             << R"(,"copy_bytes":)" << stats.bytes
             << R"(,"data_legs":)" << stats.data_legs << R"(,"copies":)" << stats.copies
             << R"(,"head_bytes":)" << stats.head_bytes
             << R"(,"graph_launches":)" << stats.graph_launches
             << R"(,"graph_build_us":)" << stats.graph_build_us;
        if (!profile) {
            cout << "}\n";
            return;
        }
        cout << R"(,"engram_aio":{"rows":)" << p.aio.rows << R"(,"raw_pages":)" << p.aio.raw_pages
             << R"(,"pages":)" << p.aio.pages << R"(,"reads":)" << p.aio.reads
             << R"(,"submits":)" << p.aio.submits << R"(,"rounds":)" << p.aio_rounds
             << R"(,"late_rounds":)" << p.aio_late_rounds
             << R"(,"pending_after_l0":)" << p.aio_pending_after_l0 << '}';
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

void exercise(Target& target, const vector<int>& prompt, int blocks, const Trace& trace, bool profile, bool compact) {
    const bool replay = trace || profile || !compact;
    Measurement prefill(profile,replay), decode(profile,replay), verify(profile,replay);
    prefill.run(target,prompt,trace);
    int next = prefill.predictions.back();
    if (!trace) prefill.report("prefill");
    double maxdiff = 0, sum = 0;
    int matches = 0;
    for (int iter = 0; iter < blocks; ++iter) {
        int saved = target.length();
        vector<int> candidates;
        vector<float> serial;
        if (replay) serial.reserve(8*vocab);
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
    cout << R"({"top1_matches":)" << matches;
    if (replay)
        cout << R"(,"replay_max":)" << maxdiff << R"(,"replay_mean":)" << sum/(blocks*8*vocab);
    cout << "}\n";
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
    size_t cold = 0, copies = 0, waits = 0, screened = 0, pruned = 0, legs = 0;
    double screen_us = 0, graph_build_us = 0;
    size_t launches = 0, rescued = 0;
    double cpu = 0, sync = 0, aio = 0, draft = 0, verify = 0;
    size_t heads = 0, drafts = 0, rows = 0, bypasses = 0, injected = 0, relaxed = 0;
    for (const auto& r : g.rounds) {
        cold += r.stats.cold_bytes;
        copies += r.stats.bytes;
        waits += r.stats.waits;
        legs += r.stats.data_legs;
        screen_us += r.screen_us;
        launches += r.stats.graph_launches;
        rescued += r.rescued;
        graph_build_us += r.stats.graph_build_us;
        if (mode == "cascade" && r.proposed_rows > 1) ++screened;
        pruned += r.pruned_rows;
        cpu += r.stats.cpu_us;
        sync += r.stats.wait_us;
        aio += r.stats.aio_wait_us;
        draft += r.draft_us;
        verify += r.verify_us;
        drafts += r.drafted;
        bypasses += r.bypassed;
        injected += r.injected;
        relaxed += r.relaxed;
        heads += r.stats.head_bytes;
        rows += r.predictions.size();
        if (mode == "serial") continue;
        cout << R"({"pos":)" << r.position << R"(,"anchor":)" << r.anchor
             << R"(,"width":)" << r.predictions.size() << R"(,"commit":)" << r.committed
             << R"(,"bypassed":)" << r.bypassed
             << R"(,"injected":)" << r.injected << R"(,"relaxed":)" << r.relaxed
             << R"(,"proposed_rows":)" << r.proposed_rows << R"(,"screen_us":)" << r.screen_us
             << R"(,"pruned_rows":)" << r.pruned_rows
             << R"(,"data_legs":)" << r.stats.data_legs << R"(,"copies":)" << r.stats.copies
             << R"(,"budget":)" << r.budget << R"(,"beam":)" << r.beam
             << R"(,"leaf_slot":)" << r.leaf_slot << R"(,"sibling":)" << r.sibling
             << R"(,"leaf_hit":)" << r.leaf_hit
             << R"(,"suffix_order":)" << r.suffix_order << R"(,"shared":)" << r.shared
             << R"(,"agreement":)" << r.agreement << R"(,"price":)" << r.price
             << R"(,"forecast_bytes":)" << r.forecast_bytes << R"(,"draft_us":)" << r.draft_us
             << R"(,"draft_readback_us":)" << r.readback_us
             << R"(,"verify_us":)" << r.verify_us << R"(,"round_us":)" << r.wall_us
             << R"(,"cold_bytes":)" << r.stats.cold_bytes
             << R"(,"copy_bytes":)" << r.stats.bytes << R"(,"head_bytes":)" << r.stats.head_bytes
             << R"(,"cpu_us":)" << r.stats.cpu_us
             << R"(,"waits":)" << r.stats.waits << R"(,"sync_us":)" << r.stats.wait_us
             << R"(,"aio_us":)" << r.stats.aio_wait_us << R"(,"target":)";
        Measurement::print(r.predictions);
        static const std::array<string,2> pci{gpu_info(0).pci,gpu_info(1).pci};
        cout << R"(,"appends":[)";
        for (const auto& a : r.appends) {
            if (&a != &r.appends.front()) cout << ',';
            cout << R"({"append_id":)" << a.id << R"(,"role":")" << (a.sibling ? "sibling" : "main")
                 << R"(","target_tail_bdf":")" << pci.at(a.device) << R"(","pos":)" << a.position
                 << R"(,"rows":)" << a.ids.size() << R"(,"epoch":)" << a.epoch
                 << R"(,"status":"ok","ids":)";
            Measurement::print(a.ids);
            cout << R"(,"argmax":)";
            Measurement::print(a.argmax);
            cout << '}';
        }
        cout << ']';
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
            cout << R"(,"lc_logp":)";
            Measurement::print(r.logp);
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
         << R"(,"bulk_rows":)" << g.bulk_rows << R"(,"bulk_chunks":)" << g.bulk_chunks
         << R"(,"wall_us":)" << g.decode_us << R"(,"cpu_us":)" << cpu
         << R"(,"sync_us":)" << sync << R"(,"waits":)" << waits
         << R"(,"host_wait_us":)" << sync << R"(,"aio_wait_us":)" << aio
         << R"(,"router_us":)" << g.router_us << R"(,"peer_us":)" << g.peer_us
         << R"(,"phrase_checks":)" << g.phrase_checks << R"(,"rescued":)" << rescued
         << R"(,"graph_launches":)" << launches << R"(,"graph_build_us":)" << graph_build_us
         << R"(,"draft_us":)" << draft << R"(,"draft_calls":)" << drafts
         << R"(,"bypasses":)" << bypasses
         << R"(,"injected":)" << injected << R"(,"relaxed":)" << relaxed
         << R"(,"verify_us":)" << verify << R"(,"verify_rows":)" << rows
         << R"(,"head_bytes":)" << heads
         << R"(,"cold_bytes":)" << cold << R"(,"copy_bytes":)" << copies
         << R"(,"data_legs":)" << legs << R"(,"screen_rounds":)" << screened
         << R"(,"screen_us":)" << screen_us << R"(,"pruned_rows":)" << pruned
         << R"(,"screen_d2h_bytes":)" << screened*sizeof(unsigned)
         << R"(,"tok_s":)" << (decoded ? 1e6*decoded/g.decode_us : 0.)
         << R"(,"AL":)" << (decoded ? double(decoded)/g.rounds.size() : 0.)
         << R"(,"tokens":)";
    Measurement::print(g.tokens);
    cout << "}\n";
}

// ByteLevel: ASCII words start with a space; Han UTF-8 bytes
// map to U+00A1..FF or continuation glyphs U+0122..0143.
string word_key(const string& word) {
    if (static_cast<unsigned char>(word.front()) < 128) return u8"Ġ"+word;
    string key;
    for (unsigned char b : word) {
        int glyph = b == 173 ? 323 : b <= 160 ? b+162 : b;
        key += char(0xc0 | (glyph>>6));
        key += char(0x80 | (glyph&63));
    }
    return key;
}

// Resolve intent markers once from the loaded vocabulary. Neither a profile
// morph nor a long system prompt should select the next turn's verifier.
struct WorkloadHints {
    enum Hint : uint8_t { none, code, math, number, user };
    vector<Hint> token;

    string classify(const vector<int>& ids, const vector<runtime::Piece>& words) const {
        // Hy4 chat: start, user, middle, content..., end. Also accept raw prompts.
        size_t begin = 0;
        for (size_t i = ids.size(); i >= 3; --i)
            if (ids[i-3] == 120000 && token[ids[i-2]] == user && ids[i-1] == 120001) {
                begin = i;
                break;
            }
        int numbers = 0, han = 0, latin = 0;
        bool equation = false;
        for (size_t i = begin; i < ids.size() && ids[i] != eos; ++i) {
            int id = ids[i];
            if (token[id] == code || words[id] == runtime::Piece::snake) return "code";
            numbers += token[id] == number && (i == begin || token[ids[i-1]] != number);
            equation |= token[id] == math;
            han += words[id] == runtime::Piece::han;
            latin += words[id] == runtime::Piece::word;
        }
        if (equation || numbers >= 3) return "math";
        return han && han*3 >= latin ? "zh" : "en";
    }
};

std::vector<uint8_t> load_vocab(const string& model, WorkloadHints& hints, bool phrase) {
    std::unique_ptr<json_t,decltype(&json_delete)> doc(
        json_load_file((model+"/tokenizer.json").c_str(),0,nullptr),json_delete);
    auto tokenizer = doc ? json_object_get(doc.get(),"model") : nullptr;
    auto dictionary = tokenizer ? json_object_get(tokenizer,"vocab") : nullptr;
    if (!dictionary) throw std::runtime_error("missing workload vocabulary");
    hints.token.resize(runtime::vocab);
    auto mark = [&](const string& key, WorkloadHints::Hint hint) {
        auto entry = json_object_get(dictionary,key.c_str());
        int id;
        if (entry && !json_unpack(entry,"i",&id) && runtime::SuffixIndex::text(id))
            hints.token[id] = hint;
    };
    mark("user",WorkloadHints::user);
    for (const string word : {"code","Code","def","Python","python","JavaScript","SQL",
                              "function","import","git","bash","```","代码","编程","函数","算法"}) {
        mark(word,WorkloadHints::code);
        mark(word_key(word),WorkloadHints::code);
    }
    for (const string word : {"solve","Solve","equation","calculate","Calculate","math","=","^",
                              "方程","数学","求解","导数","积分"}) {
        mark(word,WorkloadHints::math);
        mark(word_key(word),WorkloadHints::math);
    }
    // Hy4 packs one to three digits per piece, including leading zeros.
    for (int i = 0; i < 1000; ++i) {
        string digits = to_string(i);
        mark(digits,WorkloadHints::number);
        while (digits.size() < 3) {
            digits.insert(0,1,'0');
            mark(digits,WorkloadHints::number);
        }
    }
    if (!phrase) return {};

    // Only whole paraphrases in the same group may disagree. Unlisted
    // pieces, including polarity, numbers and syntax, require exact agreement.
    std::vector<uint8_t> classes(runtime::vocab);
    uint8_t group = 0;
    for (const char* forms : {
        "often frequently commonly", "generally typically usually", "primarily mainly mostly largely",
        "called termed named", "thus therefore hence", "example instance", "large big",
        "show demonstrate illustrate", "use utilize", "help assist", "simple straightforward",
        "basic fundamental", "important key essential", "also additionally",
        "different various", "similar alike", "start begin", "starts begins", "end finish",
        "understand grasp", "describe explain", "imagine picture",
        "happens occurs", "happen occur", "looks appears seems",
        "passes travels moves", "lots plenty", "really very", "exactly precisely",
        "因为 由于", "因此 所以 因而", "通常 一般 往往 常常 经常", "但是 然而 但 不过",
        "更加 更 更为", "比如 例如 譬如", "非常 十分 很", "称为 叫做 称作", "也 亦",
        "利用 使用 采用", "很多 许多 众多", "导致 造成 引起", "各种 各类", "可以 能够 能",
        "其实 实际上 事实上", "简单 通俗 浅显", "接着 然后 随后", "首先 先",
        "同时 与此同时", "另外 此外", "类似 相似", "如果 假如 假设",
        "关键 核心", "原理 机制", "理解 了解", "是 就是",
        "发生 出现", "看起来 看上去", "解释 说明",
        "来自 来源于", "通过 经由", "产生 形成", "也就是 即"
    }) {
        ++group;
        std::istringstream in(forms);
        for (string word; in >> word;) {
            int id;
            auto entry = json_object_get(dictionary,word_key(word).c_str());
            if (entry && !json_unpack(entry,"i",&id) && runtime::SuffixIndex::text(id))
                classes[id] = group;
        }
    }
    return classes;
}

// Only regular A0 W4 generation opts into approximate routing. Controls,
// custom maps, check modes and mixedbit retain their original contract.
DecodePolicy routes_for(const string& workload, bool oak_text, bool narrow) {
    if (workload == "agent") return {.38f,.42f,2.5f,.14f,.035f,true,false,9,.02f,true};
    // Tune both prompt and verification routes for the resident text worker.
    // In particular, too much local bias loses short code identifiers.
    if (oak_text) {
        // Long Q8 trades local panels for KV. Favor the remaining GPU0
        // experts during verification without biasing bulk prefill.
        if (workload == "code") {
            // Keep more of the cold and resident tails for short identifiers.
            if (!narrow) return {.28f,.32f,4,.12f,.035f,true};
            return {.32f,.38f,4,.15f,.01f,true};
        }
        if (workload == "math") return {.30f,.34f,3,.13f,.035f,true,false,9,.02f};
        if (workload == "zh") {
            if (!narrow) return {.31f,.32f,5,.12f,.035f,true,true,10,.012f};
            return {.27f,.30f,5,.15f,.01f,true,true,10,.012f};
        }
        if (workload == "en") {
            if (!narrow) return {.34f,.38f,4,.14f,.05f,true,true,8,.02f};
            return {.30f,.32f,4,.13f,.04f,true,true,10,.02f};
        }
    }
    if (workload == "code") return {.35f,.42f,4,.15f,.045f,true};
    if (workload == "math") return {.28f,.32f,4,.14f,.035f,true,false,10,.018f};
    if (workload == "zh") return {.25f,.30f,5,.12f,.035f,true,true};
    if (workload == "en") return {.30f,.32f,4,.12f,.035f,true,true,8};
    return {};
}

DecodePolicy policy_for(const string& workload, bool oak_text = false, bool narrow = false) {
    auto policy = routes_for(workload,oak_text,narrow);
    if (workload == "en") policy.draft_mode = runtime::DraftMode::en;
    if (workload == "zh") policy.draft_mode = runtime::DraftMode::zh;
    policy.auto_prune = workload == "code" ? .25f : workload == "math" ? .15f : 0.f;
    return policy;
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
    const char* max_ctx = nullptr;
    const char* selected = target_options(argc,argv,max_ctx);
    if (argc < 3) throw std::invalid_argument("target [--profile NAME] [--max-ctx N] MODEL parity DIR | bench BLOCKS | speed BLOCKS | {serve|serve-text} [CAP] | {decode|spec|check|check8|check-width|check-bypass|check-beam|audit} N ID...");
    string mode = argv[2];
    const bool text_worker = mode == "serve-text";
    const bool worker = text_worker || mode == "serve";
    if (worker && argc == 4 && max_ctx)
        throw std::invalid_argument("use positional capacity or --max-ctx, not both");
    if (!max_ctx) max_ctx = std::getenv("HY4_MAX_CTX");
    if (!max_ctx) max_ctx = std::getenv("HY4_CAPACITY");
    const bool serving_defaults = worker || mode == "check-bypass";
    const bool compare = mode == "check-width" || mode == "check-beam" || mode == "check-bypass";
    bool speculative = worker || compare || mode == "spec" || mode == "check" || mode == "check8" || mode == "audit";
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
    } else if (worker && (argc == 4 || (argc == 3 && max_ctx))) {
        count = number(argc == 4 ? argv[3] : max_ctx);
        if (count < 2 || count > max_context)
            throw std::invalid_argument("expected capacity 2.."+to_string(max_context));
    } else if (!worker && (mode == "decode" || speculative) && argc >= 5) {
        count = number(argv[3]);
        prompt.clear();
        for (int i = 4; i < argc; ++i) {
            int id = number(argv[i]);
            if (id < 0 || id >= vocab || id == 120002 || id == 120120 || id == 120124)
                throw std::invalid_argument("invalid unpadded text token");
            prompt.push_back(id);
        }
        if (count <= 0 || prompt.size()+count > max_context)
            throw std::invalid_argument("invalid decode length");
    } else throw std::invalid_argument("bad target arguments");
    int cap = worker ? count : std::max(512,int(prompt.size())+count);
    if (!worker && max_ctx && (speculative || mode == "decode")) {
        cap = number(max_ctx);
        if (cap < int(prompt.size())+count || cap > max_context)
            throw std::invalid_argument("capacity must cover prompt + output and be <="+to_string(max_context));
    }
    auto topo = topology(std::getenv("HY4_TOPOLOGY"));
    bool screening = cascade(std::getenv("HY4_VRAM_CASCADE")) && speculative && mode != "audit";
    Budget budget;
    expert_policy(budget,selected);
    const bool mixed = budget.cold_format == ColdFormat::mixedbit;
    bool stack = (mode == "spec" || worker) && !mixed && topo == Topology::A0 &&
                 !screening && !budget.expert_profile.empty();
    if (const char* arg = std::getenv("HY4_STACK")) {
        if (string(arg) == "0") stack = false;
        else if (string(arg) != "1") throw std::invalid_argument("HY4_STACK: 0 | 1");
    }
    Config cfg;
    if (serving_defaults || stack) cfg.greedy = GreedyMode::device;
    if (mixed || topo == Topology::B25) cfg.policy = prefill::Policy::cpu;
    if (auto arg = std::getenv("HY4_GREEDY")) {
        string mode(arg);
        if (mode == "host") cfg.greedy = GreedyMode::host;
        else if (mode == "check") cfg.greedy = GreedyMode::check;
        else if (mode == "device") cfg.greedy = GreedyMode::device;
        else throw std::invalid_argument("HY4_GREEDY: device | host | check");
    }
    if (auto arg = std::getenv("HY4_OVERLAP")) {
        if (string(arg) == "0") cfg.overlap = false;
        else if (string(arg) == "1") cfg.overlap = true;
        else throw std::invalid_argument("HY4_OVERLAP: 0 | 1");
    }
    cfg.format = kv_format(cap,serving_defaults || stack);
    cfg.chunk = cap > 4096 ? 128 : 0;
    if (auto arg = std::getenv("HY4_CHUNK")) cfg.chunk = number(arg);
    if (auto arg = std::getenv("HY4_COLD")) {
        string policy(arg);
        if (mixed && policy != "cpu")
            throw std::invalid_argument("mixedbit requires CPU cold (unset HY4_COLD or use cpu)");
        if (topo == Topology::B25 && policy != "cpu")
            throw std::invalid_argument("B25 only supports owner-local + CPU cold");
        if (policy == "cpu") cfg.policy = prefill::Policy::cpu;
        else if (policy == "stream") cfg.policy = prefill::Policy::stream;
        else if (policy != "split") throw std::invalid_argument("HY4_COLD: cpu | split | stream");
    }
    bool online = serving_defaults || stack, span = stack;
    if (const char* arg = std::getenv("HY4_VEFF")) {
        span = false;
        if (string(arg) == "online") online = true;
        else if (string(arg) == "legacy") online = false;
        else if (string(arg) == "span") online = span = true;
        else throw std::invalid_argument("HY4_VEFF: span | online | legacy");
    }
    if (mode == "check-bypass" && !online)
        throw std::invalid_argument("check-bypass requires online width");
    // off is a worker-only K1 control; keep identical DFly residency.
    bool serial = false, bypass = true, check_worker = false;
    if (const char* arg = std::getenv("HY4_DRAFT")) {
        if (string(arg) == "off" && worker) serial = true;
        else if (string(arg) == "check" && text_worker) check_worker = true;
        else if (string(arg) == "always") bypass = false;
        else if (string(arg) != "auto")
            throw std::invalid_argument("HY4_DRAFT: auto | always | off (worker) | check (serve-text)");
    }
    if (worker && (screening || serial)) online = false;
    if (check_worker || serial) stack = false;
    // The core loader owns embedding placement. Respect an explicit override.
    if (stack && setenv("HY4_RECLAIM","1",0)) throw std::runtime_error("embedding placement");
    float margin = 0;
    vector<runtime::Piece> words;
    if (const char* arg = std::getenv("HY4_ACCEPT_MARGIN")) {
        size_t end;
        margin = std::stof(arg,&end);
        if (arg[end] || !(margin >= 0 && margin <= 1))
            throw std::invalid_argument("HY4_ACCEPT_MARGIN: 0..1 logit");
        if (margin > 0) {
            if (!(mode == "spec" || mode == "check" || (worker && !check_worker && !serial)))
                throw std::invalid_argument("margin requires spec, check or speculative serve");
        }
    }
    WorkloadHints hints;
    if (stack || margin > 0 || (speculative && span)) words = word_classes(argv[1]);
    std::vector<uint8_t> groups;
    // Calibrating the proposal must not relax target verification.
    bool phrase = false;
    if (auto arg = std::getenv("HY4_PHRASE")) {
        if (string(arg) == "1") phrase = stack && span && !margin;
        else if (string(arg) != "0") throw std::invalid_argument("HY4_PHRASE: 0 | 1");
    }
    if (stack) groups = load_vocab(argv[1],hints,phrase);
    const char* size = std::getenv("HY4_LC_BEAM");
    const char* swap = std::getenv("HY4_LC_LEAF_SWAP");
    int beam = size ? number(size) : 1;
    int leaf = swap ? number(swap) : 0;
    if ((beam != 1 && beam != 2 && beam != 4) || (leaf && (leaf != 1 || beam == 1)))
        throw std::invalid_argument("HY4_LC_BEAM=1|2|4; HY4_LC_LEAF_SWAP=1 requires beam 2/4");
    if (compare && (screening || (mode == "check-beam" && (beam != 1 || leaf))))
        throw std::invalid_argument("comparisons require unscreened verification; check-beam starts at B=1");
    const char* requested = std::getenv("HY4_SAFE_CORES");
    const unsigned threads = requested ? number(requested) : 12;
    if (threads != 9 && threads != 10 && threads != 12)
        throw std::invalid_argument("HY4_SAFE_CORES: 9 | 10 | 12");
    // The shared loader has only ten reader slots. Keep its affinity policy
    // separate from the physical decode team, including recovered cores 9/11.
    if (threads == 12) {
        if ((affinity::effective() & 0xfff) != 0xfff)
            throw std::runtime_error("12-core decode requires taskset -c 0-11");
        if (setenv("HY4_SAFE_CORES","10",1)) throw std::runtime_error("loader affinity");
    }
    const auto cores = affinity::startup();
    if (cores.count != std::min(threads,10u))
        throw std::runtime_error("incomplete loader CPU mask");
    Catalog catalog(argv[1]);
    if (catalog.compact_experts()) {
        if (budget.cold_format == ColdFormat::mixedbit)
            throw std::invalid_argument("compact GGUF experts cannot use HY4_COLD_FORMAT=mixedbit");
        if (screening) throw std::invalid_argument("compact experts do not support W4 screening");
        budget.cold_format = ColdFormat::gguf_q;
        cfg.policy = prefill::Policy::cpu;
    } else if (budget.cold_format == ColdFormat::gguf_q) {
        throw std::invalid_argument("HY4_COLD_FORMAT=ggufq requires compact GGUF experts");
    }
    Monitor monitor;
    auto start = Clock::now();
    budget.topology = topo;
    const auto agent = std::getenv("HY4_AGENT");
    if (agent && string(agent) != "0" && string(agent) != "1")
        throw std::invalid_argument("HY4_AGENT: 0 | 1");
    const bool agent_mode = agent && string(agent) == "1";
    const char* opt_agent = std::getenv("HY4_AGENT_OPT");
    if (opt_agent && string(opt_agent) != "0" && string(opt_agent) != "1")
        throw std::invalid_argument("HY4_AGENT_OPT: 0 | 1");
    // A long native code worker can use the Agent-specific heat order. An
    // explicit bank, other profiles, K1 checks and W4 keep their old policy.
    const bool agent_fast = agent_mode && catalog.compact_experts() && stack && text_worker &&
                            cap > 128*1024 && cfg.format == KVFormat::q8_0_v1 && threads == 12 &&
                            budget.expert_profile == "code" && !std::getenv("HY4_PROFILE_FILE") &&
                            (!opt_agent || string(opt_agent) == "1");
    bool pace_vii = false, agent_io = false, agent_reuse = false;
    if (agent_fast) {
        const char* split = std::getenv("HY4_AGENT_ENGRAM");
        if (split && string(split) != "0" && string(split) != "1")
            throw std::invalid_argument("HY4_AGENT_ENGRAM: 0 | 1");
        agent_io = !split || string(split) == "1";
        const char* reuse = std::getenv("HY4_AGENT_REUSE");
        if (reuse && string(reuse) != "0" && string(reuse) != "1")
            throw std::invalid_argument("HY4_AGENT_REUSE: 0 | 1");
        agent_reuse = agent_io && (!reuse || string(reuse) == "1");
        const char* pace = std::getenv("HY4_AGENT_VII_PACE");
        if (pace && string(pace) != "0" && string(pace) != "1")
            throw std::invalid_argument("HY4_AGENT_VII_PACE: 0 | 1");
        hipDeviceProp_t peer{};
        HY4_HIP(hipGetDeviceProperties(&peer,1));
        pace_vii = (!pace || string(pace) == "1") && !std::strncmp(peer.gcnArchName,"gfx906",6);
        budget.agent_heat = cfg.agent_fast = true;
        const char* fuse = std::getenv("HY4_AGENT_VERIFY");
        if (fuse && string(fuse) != "0" && string(fuse) != "1")
            throw std::invalid_argument("HY4_AGENT_VERIFY: 0 | 1");
        cfg.agent_verify = !fuse || string(fuse) == "1";
        const char* hc = std::getenv("HY4_AGENT_HC");
        if (hc && string(hc) != "0" && string(hc) != "1")
            throw std::invalid_argument("HY4_AGENT_HC: 0 | 1");
        cfg.agent_hc = cfg.agent_verify && (!hc || string(hc) == "1");
        const char* tile = std::getenv("HY4_AGENT_MLA_TILE");
        if (tile && string(tile) != "0" && string(tile) != "1")
            throw std::invalid_argument("HY4_AGENT_MLA_TILE: 0 | 1");
        budget.tile_mla = !tile || string(tile) == "1";
        budget.profile_file = (std::filesystem::path(budget.profile_file).parent_path()/
                               "agent.bin").string();
    }
    const char* backbone = std::getenv("HY4_BACKBONE");
    if (!backbone && agent_fast) backbone = "fp6";
    if (backbone && string(backbone) != "off" && string(backbone) != "fp6")
        throw std::invalid_argument("HY4_BACKBONE: off | fp6");
    // Only the calibrated compact Agent profile opts in to FP6.
    if (backbone && string(backbone) == "fp6" && agent_mode && !agent_fast)
        std::cerr << "hy4 agent: keeping native backbone\n";
    if (backbone && string(backbone) == "fp6" && (!agent_mode || agent_fast)) {
        hipDeviceProp_t prop{};
        HY4_HIP(hipGetDeviceProperties(&prop,0));
        if (std::strncmp(prop.gcnArchName,"gfx1201",7))
            throw std::invalid_argument("HY4_BACKBONE requires gfx1201 on GPU0");
        budget.pack_fp6 = [](const void* src, void* dst, int cols, int first, int n, void* stream) {
            pack_fp6(src,dst,cols,first,n,static_cast<hipStream_t>(stream));
        };
    }
    if (auto arg = std::getenv("HY4_BF16_PACK")) {
        budget.pack_bf16 = !catalog.compact_experts() && string(arg) == "z0";
        if (string(arg) != "z0" && string(arg) != "0")
            throw std::invalid_argument("HY4_BF16_PACK: 0 | z0");
        if (budget.pack_bf16 && topo != Topology::A0)
            throw std::invalid_argument("HY4_BF16_PACK=z0 requires A0");
    }
    // Long Q8 sessions move W4 experts out of VRAM. Keep the live RAM
    // floor, but allow the extra GiB available on headless oak.
    if (threads == 12 && (!worker || text_worker) && !mixed && topo == Topology::A0 &&
        cfg.format == KVFormat::q8_0_v1 && cap > 128*1024)
        budget.host_limit = host_ceiling;
    budget.host_reserve = 2*GiB;
    budget.extra_host_bytes = 192*MiB;
    // Three extra readers (4 MiB pages + metadata) on each of bulk
    // and decode, plus four request-local threads with 8 MiB stacks.
    if (agent_io) budget.extra_host_bytes += 64*MiB;
    // Bound the previous-tile raw rows and sorted indices for four sites.
    static_assert(runtime::engram_layers.size()*EngramCarry::tile*heads*
                  (sizeof(Row)+sizeof(EngramCarry::Entry)) <= 32*MiB);
    if (agent_reuse) budget.extra_host_bytes += 32*MiB;
    budget.readers = cores.count;
    budget.partial_stripes = true;
    budget.omit_vision = true;
    budget.omit_draft = !speculative;
    // The 2K pipe borrows 128 MiB of the lazy driver allowance on oak.
    // Both physical per-device and READY reserves still apply.
    budget.gpu_overhead = agent_fast ? 384*MiB : 512*MiB;
    if (const char* path = std::getenv("HY4_RANKS")) {
        std::ifstream file(path);
        for (int l = 1; l < layers; ++l)
            for (int& rank : budget.expert_rank[l])
                if (!(file >> rank)) throw std::runtime_error("missing expert ranks");
        if (!(file >> std::ws).eof()) throw std::runtime_error("extra expert ranks");
    }
    // Match the A0 CLI's load concurrency for short text. Keep the
    // smaller ring when charging bulk prefill or the vision server.
    const bool fast_load = !worker || (text_worker && !cfg.chunk && cap <= 4096);
    budget.ring_slots = fast_load && topo == Topology::A0 ? 32 : target_ring(budget);
    // Leave space for lazy ROCm allocations on oak. Both launchers use
    // serve-text; the loader still clips these ceilings to live VRAM.
    const bool oak_text = text_worker && threads == 12 && topo == Topology::A0 && !mixed &&
                          !budget.expert_profile.empty() && cfg.format == KVFormat::q8_0_v1;
    const char* graph = std::getenv("HY4_GRAPH");
    const bool graphs = graph ? string(graph) == "1" : oak_text && stack;
    auto draft_path = runtime::DraftPath::direct;
    if (agent_fast && beam == 1) {
        const char* arg = std::getenv("HY4_AGENT_DRAFT");
        if (!arg || string(arg) == "graph")
            draft_path = graphs ? runtime::DraftPath::graph : runtime::DraftPath::lanes;
        else if (string(arg) == "lanes") draft_path = runtime::DraftPath::lanes;
        else if (string(arg) != "direct")
            throw std::invalid_argument("HY4_AGENT_DRAFT: direct | lanes | graph");
    }
    const bool auto_slots = !std::getenv("HY4_BASE_SLOTS");
    const bool long_text = cap > 32768 && threads == 12 &&
                           (text_worker || mode == "spec") &&
                           cfg.format == KVFormat::q8_0_v1 && reclaim(budget);
    const char* turbo = std::getenv("HY4_PP_TURBO");
    if (long_text && cap > 128*1024 && stack && !std::getenv("HY4_CHUNK") &&
        (!turbo || string(turbo) == "1")) {
        const bool grouped = cfg.policy != prefill::Policy::stream && cold::prefill_policy().up_rows;
        // Native Agent slot caps are placement limits, not a request for
        // the legacy 512-row route policy. Charge the same two-half arena
        // before clipping either placement. HY4_CHUNK still wins above.
        if (agent_fast) cfg.chunk = 2*prefill::device_rows;
        else if (auto_slots && catalog.compact_experts()) cfg.chunk = prefill::device_rows;
        else if (auto_slots) cfg.chunk = grouped ? 2*prefill::device_rows : 512;
        // For the legacy fixed-residency path, stay below the
        // wide-batch DSA and route-trimming threshold for agent prompts.
        else if (worker && agent_mode && grouped) cfg.chunk = 512;
    }
    const bool tiled = oak_text && reclaim(budget) && cfg.policy != prefill::Policy::stream &&
                       (!turbo || string(turbo) == "1");
    Layout layout{cap,cfg.chunk,cfg.format};
    layout.prefix = text_worker && !check_worker && topo == Topology::A0 &&
                    cfg.format == KVFormat::q8_0_v1 && cfg.chunk && cfg.chunk%4 == 0;
    cfg.prefix = layout.prefix = layout.spare_rows() >= runtime::window;
    // Incremental Agent mode keeps the accepted KV tail. Do not advertise
    // canonical bulk history tiles (or accept cache commands) in this mode.
    cfg.agent_session = agent_fast && cfg.prefix;
    if (auto arg = std::getenv("HY4_AGENT_CONTINUE")) {
        if (string(arg) == "0") cfg.agent_session = false;
        else if (string(arg) != "1" || !cfg.agent_session)
            throw std::invalid_argument("HY4_AGENT_CONTINUE=1 requires a prefix-capable native agent session");
    }
    if (cfg.agent_session) budget.extra_host_bytes += Layout::anchor_bytes;
    const bool canonical = cfg.prefix && !cfg.agent_session;
    if (auto_slots && budget.cold_format != ColdFormat::gguf_q) {
        if (oak_text && cap == 4096) budget.base_slots = {budget.pack_fp6 ? 1460u : 1250u,4150};
        if (oak_text && cap == 32768) budget.base_slots = {1280,4150};
        if (long_text) {
            // The full A0 cache grows on GPU0 only. Preserve the 32K
            // driver margin and use the headless VII for 205 more panels.
            Layout base{32768,cfg.chunk,cfg.format};
            size_t extra = layout.cache()-base.cache();
            size_t panels = (extra+expert_bytes-1)/expert_bytes;
            if (tiled && cap > 128*1024) {
                // Size the desktop slot ceiling for the largest supported
                // prefill even with HY4_CHUNK set. Smaller tiles must not
                // reinvest their slack or change decode expert ownership.
                panels += (2*prefill::device_rows*76*KiB+expert_bytes-1)/expert_bytes;
                budget.base_slots = {1280-std::min<size_t>(1280,panels),4300u};
            } else {
                if (cfg.chunk == 256) panels += 16;
                if (cfg.chunk >= 512) panels += 64;
                budget.base_slots = {1280-std::min<size_t>(1280,panels),
                                     cfg.chunk >= 512 ? 4370u : 4355u};
            }
        }
    }
    layout.reserve(budget,worker,text_worker,tiled);
    Model model(catalog,budget);
    auto& p = model.placement();
    if (p.fp6_savings || p.z0_savings)
        std::cerr << "hy4 packed savings: " << p.fp6_savings+p.z0_savings
                  << " bytes (fp6=" << p.fp6_savings << " z0=" << p.z0_savings << ")\n";
    cout << R"({"load_s":)" << elapsed(start)/1e6 << R"(,"ranked":)" << !budget.expert_rank.empty();
    cout << R"(,"topology":")" << (topo == Topology::B25 ? "B25" : "A0")
         << R"(","cold_format":")" << (budget.cold_format == ColdFormat::gguf_q ? "ggufq" :
                                        mixed ? "mixedbit" : "w4")
         << R"(","vram_cascade":)" << screening;
    if (topo == Topology::B25)
        cout << R"(,"slot_cap":[)" << budget.slot_cap[0] << ',' << budget.slot_cap[1] << ']';
    if (!p.expert_profile.empty())
        cout << R"(,"profile":")" << p.expert_profile << R"(","profile_epoch":)" << p.profile_epoch;
    if (topo == Topology::A0 && budget.expert_map.empty() && budget.expert_order.empty() &&
        p.expert_profile.empty() && !(p.gpu_slots[0]%moe_layers) && !(p.gpu_slots[1]%moe_layers))
        cout << R"(,"experts":[)" << p.gpu_experts[0] << ',' << p.gpu_experts[1] << ','
             << experts-p.gpu_experts[0]-p.gpu_experts[1] << ']';
    cout << R"(,"expert_slots":[)" << p.gpu_slots[0] << ',' << p.gpu_slots[1] << ','
         << moe_layers*experts-p.gpu_slots[0]-p.gpu_slots[1]
         << R"(],"payload_bytes":[)" << p.gpu_bytes[0] << ',' << p.gpu_bytes[1] << ',' << p.host_bytes
         << R"(],"host_limit":)" << budget.host_limit << R"(,"host_charge":)" << p.host_charge
         << R"(,"host_slack":)" << budget.host_limit-p.host_charge
         << R"(,"greedy":")" << (cfg.greedy == GreedyMode::host ? "host" :
                                  cfg.greedy == GreedyMode::device ? "device" : "check")
         << R"(","overlap":)" << cfg.overlap << R"(,"graph":)" << graphs
         << R"(,"host_arena":)" << p.host_arena << R"(,"host_no_thp":)" << p.host_no_thp
         << R"(,"async_load":)" << budget.async_load << R"(,"ring_slots":)" << budget.ring_slots
         << R"(,"load_jobs":)" << p.load.jobs << R"(,"load_spans":)" << p.load.spans
         << R"(,"cores":)" << threads << R"(,"load_cores":)" << cores.count << R"(,"lc_beam":)" << beam
         << R"(,"leaf_swap":)" << leaf << R"(,"capacity":)" << cap << R"(,"chunk":)" << cfg.chunk
         << R"(,"prefix_chunk":)" << (canonical ? cfg.chunk : 0)
         << R"(,"agent_heat":)" << budget.agent_heat
         << R"(,"agent_mla_tile":)" << budget.tile_mla
         << R"(,"agent_vii_pace":)" << pace_vii
         << R"(,"agent_verify":)" << cfg.agent_verify
         << R"(,"agent_hc":)" << cfg.agent_hc
         << R"(,"agent_io":)" << agent_io
         << R"(,"agent_reuse":)" << agent_reuse
         << R"(,"agent_draft":")" << (draft_path == runtime::DraftPath::graph ? "graph" :
                                     draft_path == runtime::DraftPath::lanes ? "lanes" : "direct") << '"'
         << R"(,"agent_continue":)" << cfg.agent_session
         << R"(,"cache_bytes":)" << layout.cache()
         << R"(,"full_prefill":true,"vision":)" << (worker && !text_worker ? "true" : "false")
         << R"(,"veff":")" << (online ? (span ? "span" : "online") : "legacy") << '"'
         << R"(,"stack":)" << stack << R"(,"accept_margin":)" << margin
         << R"(,"resident_draft":)" << (budget.omit_draft ? "false" : "true")
         << R"(,"reinvest":)" << budget.reinvest;
    if (worker)
        cout << R"(,"fusion":"post","draft_policy":")"
             << (serial ? "off" : online && bypass ? "auto" : "always") << '"'
             << R"(,"check_serial":)" << check_worker
             << R"(,"sampling":)" << (check_worker ? "false" : "true");
    const auto& lora0 = hy4::target::LoraBank::instance(0);
    if (lora0.active)
        cout << R"(,"lora":")" << lora0.source << R"(","lora_pairs":)" << lora0.pair_count;
    cout << R"(,"kv":")" << name(cfg.format)
         << R"(","mla_bytes":)" << layout.mla() << R"(,"kv_credit":)" << budget.kv_credit << "}\n";
    Target target(catalog,model,cap,{},{},cfg);
    target.enable_graphs(graphs);
    // The loader is built without OpenMP and inherits this thread's mask.
    // Verify/bind singleton OpenMP workers only after its reader pool exits.
    if (threads == 12) {
        if (setenv("HY4_SAFE_CORES","12",1)) throw std::runtime_error("decode affinity");
        omp_set_dynamic(0);
        omp_set_num_threads(12);
        int bad = 0;
        #pragma omp parallel reduction(+:bad)
        {
            int cpu = omp_get_thread_num();
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu,&mask);
            if (omp_get_num_threads() != 12 || sched_setaffinity(0,sizeof(mask),&mask) ||
                affinity::effective() != affinity::bit(cpu) || !affinity::probe(1).correct())
                ++bad;
        }
        if (bad) throw std::runtime_error("12-core OpenMP pin/probe failed");
    } else affinity::verify_openmp(cores);
    if (!speculative) ready(budget,p);
    if (speculative) {
        HY4_HIP(hipSetDevice(target.tail()));
        hy4::runtime::Weights w(catalog,&model);
        std::optional<hy4::runtime::DFly> draft;
        draft.emplace(w,hy4::runtime::Activations::dynamic_fp8,beam);
        ready(budget,p);
        if (worker) {
            hy4::server::Reference reference;
            if (check_worker)
                reference = [&](const vector<int>& ids, int n) { return generate(target,ids,n).tokens; };
            const auto log = std::getenv("HY4_SERVER_STATS");
            const bool stats = log && string(log) == "1";
            hy4::server::serve(target,cap,[&](const vector<int>& ids, int n, Options opt) {
                opt.online_width = online;
                opt.span = online && span;
                string workload = "control";
                if (const char* input = std::getenv("HY4_PRE_NORM")) opt.pre_norm = string(input) == "1";
                if (stack) {
                    // All served turns start in reasoning. Choose the long Agent
                    // path by hardware and live length, not a template token.
                    const bool long_agent = agent_mode && oak_text && ids.size() >= 2048;
                    workload = long_agent ? "agent" : hints.classify(ids,words);
                    opt.policy = policy_for(workload,oak_text,p.gpu_slots[0] < 1024);
                    opt.policy.agent_heat = agent_fast && long_agent;
                    opt.policy.pace_vii = pace_vii && long_agent;
                    opt.policy.agent_io = agent_io && long_agent;
                    opt.policy.agent_reuse = agent_reuse && long_agent;
                    if (long_agent) opt.draft_path = draft_path;
                    // Let the VII carry more routes on expanded Z0 placements.
                    // Keep the local bias on cached Agent follow-ups.
                    const bool expanded = oak_text && cap == 4096 && p.z0_savings && p.fp6_savings &&
                                          p.gpu_slots[0] >= 1024;
                    if ((p.z0_savings && long_agent && !target.length()) ||
                        (expanded && (workload == "zh" || workload == "math"))) {
                        opt.policy.local = .12f;
                        opt.policy.peer = .05f;
                    }
                    // Agent on long DSA prefixes benefits from L65's wider proposals.
                    const bool prose = opt.policy.draft_mode != runtime::DraftMode::standard;
                    opt.wall_width = opt.span && oak_text && prose;
                    if (expanded && prose) opt.policy.wide_warmup = 16;
                    // Graph captures are width-specific.
                    opt.policy.all_widths = oak_text && (agent_mode || opt.wall_width);
                }
                opt.margin = margin;
                opt.words = words.data();
                opt.groups = groups.empty() ? nullptr : groups.data();
                opt.bypass = bypass;
                opt.cascade = screening;
                opt.leaf_swap = leaf;
                const auto replay_before = draft->graph_launches();
                auto result = generate(target,ids,n,serial ? nullptr : &*draft,opt);
                hy4::target::ExpertTelemetry::instance().flush();
                if (stats && !result.cancelled) {
                    size_t calls = 0, skipped = 0, gated = 0, rows = 0, injected = 0, relaxed = 0, wide = 0;
                    size_t head_bytes = 0;
                    double cpu = 0, sync = 0, aio = 0, draft_time = 0, build = 0;
                    size_t launches = 0, rescued = 0, cold_jobs = 0, cold_bytes = 0, accepted = 0;
                    size_t selected[3]{}, active[3]{}, draft_rows = 0, draft_hits = 0;
                    double verify = 0, verify_k[max_batch]{};
                    int samples[max_batch]{};
                    for (const auto& r : result.rounds) {
                        head_bytes += r.stats.head_bytes;
                        verify += r.verify_us;
                        if (!r.leaf_hit && !r.stats.graph_build_us && r.verify_us > 0) {
                            int k = int(r.predictions.size())-1;
                            verify_k[k] += r.verify_us;
                            ++samples[k];
                        }
                        accepted += r.committed-1;
                        // Exclude suffix splices, sibling probes and near-tie rescues
                        // from pure DFly acceptance. All rows still count in verify_rows.
                        if (r.drafted && !r.injected && !r.leaf_hit && !r.relaxed) {
                            draft_rows += r.predictions.size()-1;
                            draft_hits += r.committed-1;
                        }
                        cold_jobs += r.stats.cold_jobs;
                        cold_bytes += r.stats.cold_bytes;
                        for (int d = 0; d < 3; ++d) {
                            selected[d] += r.stats.selected[d];
                            active[d] += r.stats.active[d];
                        }
                        cpu += r.stats.cpu_us;
                        sync += r.stats.wait_us;
                        aio += r.stats.aio_wait_us;
                        launches += r.stats.graph_launches;
                        rescued += r.rescued;
                        build += r.stats.graph_build_us;
                        draft_time += r.draft_us;
                        calls += r.drafted;
                        skipped += r.bypassed;
                        gated += r.bypassed && !r.injected;
                        injected += r.injected;
                        relaxed += r.relaxed;
                        wide += r.predictions.size() == max_batch;
                        rows += r.predictions.size();
                    }
                    // Includes pipe ACK time. Never print tokens or send
                    // diagnostics down the lock-step stdout protocol.
                    std::ostringstream report;
                    report << R"(hy4 turn: {"decoded":)" << result.tokens.size()-1
                              << R"(,"temperature":)" << opt.sampling.temperature
                              << R"(,"top_p":)" << opt.sampling.top_p
                              << R"(,"repetition_penalty":)" << opt.sampling.repetition
                              << R"(,"presence_penalty":)" << opt.sampling.presence
                              << R"(,"think_limit":)" << opt.think_limit
                              << R"(,"think_capped":)" << int(result.think_capped)
                              << R"(,"head_bytes":)" << head_bytes
                              << R"(,"serial_checked":)" << (check_worker ? result.tokens.size() : 0)
                              << R"(,"rounds":)" << result.rounds.size() << R"(,"verify_rows":)" << rows
                              << R"(,"agent":)" << opt.policy.agent << R"(,"accepted":)" << accepted
                              << R"(,"draft_rows":)" << draft_rows << R"(,"draft_hits":)" << draft_hits
                              << R"(,"verify_us":)" << verify
                              << R"(,"cold_jobs":)" << cold_jobs << R"(,"cold_bytes":)" << cold_bytes
                              << R"(,"selected_routes":[)" << selected[0] << ',' << selected[1] << ',' << selected[2] << ']'
                              << R"(,"active_routes":[)" << active[0] << ',' << active[1] << ',' << active[2] << ']'
                              << R"(,"draft_graph_launches":)" << (draft->graph_launches()-replay_before)
                              << R"(,"draft_calls":)" << calls << R"(,"bypasses":)" << skipped
                              << R"(,"gated":)" << gated
                              << R"(,"injected":)" << injected << R"(,"relaxed":)" << relaxed
                              << R"(,"k8":)" << wide << R"(,"prefill_us":)" << result.prefill_us
                              << R"(,"cpu_us":)" << cpu << R"(,"host_wait_us":)" << sync
                              << R"(,"phrase_checks":)" << result.phrase_checks << R"(,"rescued":)" << rescued
                              << R"(,"graph_launches":)" << launches << R"(,"graph_build_us":)" << build
                              << R"(,"router_us":)" << result.router_us
                              << R"(,"peer_us":)" << result.peer_us
                              << R"(,"vii_markers":)" << result.vii_markers
                              << R"(,"engram_split_bulk":)" << result.io_bulk
                              << R"(,"engram_split_short":)" << result.io_short
                              << R"(,"prompt_reads":)" << result.gathered
                              << R"(,"prompt_reused":)" << result.reused
                              << R"(,"prompt_io_wait_us":)" << result.prompt_io_wait_us
                              << R"(,"aio_wait_us":)" << aio << R"(,"draft_us":)" << draft_time
                              << R"(,"decode_us":)" << result.decode_us
                              << R"(,"residency":")" << p.expert_profile << '"'
                              << R"(,"workload":")" << workload << '"'
                              << R"(,"wall_width":)" << opt.wall_width
                              << R"(,"verify_samples":[)";
                    for (int i = 0; i < max_batch; ++i)
                        report << (i ? "," : "") << samples[i];
                    report << R"(],"verify_mean_us":[)";
                    for (int i = 0; i < max_batch; ++i)
                        report << (i ? "," : "") << verify_k[i]/std::max(1,samples[i]);
                    report << "]}\n";
                    std::cerr << report.str();
                }
                return result;
            },std::cin,cout,[&](const string& name) { return target.morph(model,name); },
               !text_worker,reference,canonical);
            return 0;
        }
        // CLI only: advance a long prompt across watchdog windows. Never
        // expose a file path to the HTTP worker or alter its reuse policy.
        if (mode == "spec") {
            if (auto path = std::getenv("HY4_PREFILL_IN"))
                target.prefix_file(path,prompt,false);
            if (auto path = std::getenv("HY4_PREFILL_OUT")) {
                int base = target.length(), n = int(prompt.size());
                if (!cfg.chunk || n%cfg.chunk) throw std::invalid_argument("save whole prefill chunks");
                auto begin = Clock::now();
                for (int i = base; i < n; i += cfg.chunk)
                    target.prefill({prompt.begin()+i,prompt.begin()+i+cfg.chunk},false);
                double us = elapsed(begin);
                target.prefix_file(path,prompt,true);
                cout << R"({"prefix":)" << n << R"(,"bulk_rows":)" << n-base
                     << R"(,"prefill_us":)" << us << "}\n";
                return 0;
            }
        }
        Options opt;
        if (stack) opt.policy = policy_for(hints.classify(prompt,words));
        opt.cascade = screening;
        opt.leaf_swap = leaf;
        opt.trace_appends = true;
        opt.adaptive = mode != "check8";
        opt.online_width = online && opt.adaptive && !screening && mode != "audit";
        opt.bypass = bypass;
        opt.span = span && opt.online_width;
        opt.words = words.data();
        opt.groups = groups.empty() ? nullptr : groups.data();
        opt.margin = mode == "spec" ? margin : 0;
        opt.audit = mode == "audit";
        if (const char* input = std::getenv("HY4_PRE_NORM")) opt.pre_norm = string(input) == "1";
        if (opt.audit) {
            report(generate(target,prompt,count,&*draft,opt),"audit");
            monitor.report();
            return 0;
        }
        cout << R"({"fusion":")" << (opt.pre_norm ? "pre" : "post") << "\"}\n";
        Generation reference{};
        if (mode != "spec") {
            reference = generate(target,prompt,count);
            report(reference,"serial");
        }
        // Hold placement, serial labels and prompt constant. Rebuild history,
        // KV and causal forecasts for every trial; never reuse a verified tip.
        auto trial = [&] {
            if (mode != "spec") target.rewind(0);
            if (compare)
                cout << R"({"trial":true,"lc_beam":)" << beam << R"(,"leaf_swap":)" << opt.leaf_swap
                     << R"(,"bypass":)" << (opt.bypass && opt.online_width)
                     << R"(,"veff":")" << (opt.span ? "span" : opt.online_width ? "online" : "legacy") << "\"}\n";
            auto result = generate(target,prompt,count,&*draft,opt);
            report(result,opt.margin ? "relaxed" : screening ? "cascade" :
                          mode == "check8" ? "full" : opt.span ? "span" : "adaptive");
            if (mode == "spec" || opt.margin) return;
            if (reference.tokens != result.tokens)
                throw std::runtime_error("speculative greedy mismatch");
            cout << R"({"matched":)" << result.tokens.size() << "}\n";
        };
        trial();
        if (mode == "check" && margin > 0) {
            opt.margin = margin;
            trial();
        } else if (mode == "check-width") {
            opt.online_width = !opt.online_width;
            opt.span = span && opt.online_width;
            trial();
        } else if (mode == "check-bypass") {
            opt.bypass = !opt.bypass;
            trial();
        } else if (mode == "check-beam") {
            for (int size : {2,4}) {
                beam = size;
                draft.emplace(w,hy4::runtime::Activations::dynamic_fp8,beam);
                ready(budget,p);
                trial();
            }
            opt.leaf_swap = true;
            trial();
        }
    } else if (mode == "decode") {
        int id = generate(target,prompt,1).tokens.front();
        for (int i = 0; i < count; ++i) {
            cout << R"({"token":)" << id << "}\n";
            if (id == eos || i+1 == count) break;
            id = target.greedy({id}).front();
        }
    } else exercise(target,prompt,count,trace,mode == "bench",cfg.greedy == GreedyMode::device);
    monitor.report();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "target: " << e.what() << '\n';
    return 1;
}
