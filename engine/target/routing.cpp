#include "runtime.hpp"
#include "cold.hpp"
#include "decode.hpp"
#include "telemetry.hpp"
#include "../core/cpu_affinity.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <immintrin.h>

namespace hy4::target {
// Peer mappings are directional and shared by decode and prefill for the
// lifetime of the HIP context. Never disable a mapping another user owns.
bool enable_peer_access(int device, int peer) {
    const char* mode = std::getenv("HY4_P2P");
    if (mode && !std::strcmp(mode,"0")) return false;
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(device));
    HY4_HIP(hipGetLastError());
    int can = 0;
    auto status = hipDeviceCanAccessPeer(&can,device,peer);
    if (status == hipSuccess && can) status = hipDeviceEnablePeerAccess(peer,0);
    if (status != hipSuccess) (void)hipGetLastError();
    return can && (status == hipSuccess || status == hipErrorPeerAccessAlreadyEnabled);
}

namespace {
constexpr int n = max_batch*dim;
constexpr int nr = max_batch*routes;
constexpr int cpu = 2;

} // namespace

Resident from_model(const Model& m, int layer, int id) {
    auto p = "model.layers."+to_string(layer)+".mlp.experts.";
    auto a = m.weight(p+"gate_up_proj_packed",id);
    auto b = m.weight(p+"down_proj_packed",id);
    int d = a.values.device;
    if (d != m.placement().owner.at(layer-1).at(id) || d != b.values.device ||
        d != a.scales.device || d != b.scales.device)
        throw std::runtime_error("split expert");
    return {d,{reinterpret_cast<const uint32_t (*)[dim/8]>(a.values.data),
               reinterpret_cast<const uint16_t (*)[dim/128]>(a.scales.data),
               reinterpret_cast<const uint32_t (*)[dim/8]>(b.values.data),
               reinterpret_cast<const uint16_t (*)[dim/128]>(b.scales.data)}};
}

QuantExpertView from_model_quant(const Model& m, int layer, int id) {
    auto a = m.view(Catalog::expert_quant_name(layer,0),id);
    auto b = m.view(Catalog::expert_quant_name(layer,1),id);
    auto c = m.view(Catalog::expert_quant_name(layer,2),id);
    int d = m.placement().owner.at(layer-1).at(id);
    if (a.device != d || b.device != d || c.device != d ||
        !a.data || !b.data || !c.data)
        throw std::runtime_error("invalid compact expert view");
    return {reinterpret_cast<const uint8_t*>(a.data),
            reinterpret_cast<const uint8_t*>(b.data),
            reinterpret_cast<const uint8_t*>(c.data)};
}

namespace {
// Remote A0: [x | gains | jobs]. Local B25: [CPU result | gains | jobs];
// the two packets use disjoint pinned ranges until their streams retire.
constexpr size_t packet_bytes = (n+nr)*sizeof(float)+nr*sizeof(Job);
struct Device {
    int id;
    bool mixed_grid = false;
    Buffer<ExpertView> table;
    Buffer<QuantExpertView> qtable;
    // The final word is private to the VII gap marker, never part of a
    // routed packet, an activation or an expert result.
    Buffer<std::byte> packet{packet_bytes+sizeof(uint32_t)};
    Floats mid{n*routes}, part{n*routes}, out{n};
    hipEvent_t begin{}, end{};
    explicit Device(int d) : id(d), table(layers*experts), qtable(layers*experts) {
        HY4_HIP(hipEventCreate(&begin));
        HY4_HIP(hipEventCreate(&end));
    }
    ~Device() {
        (void)hipSetDevice(id);
        (void)hipEventDestroy(end);
        (void)hipEventDestroy(begin);
    }

    void launch(const Run& r, int layer, const Plan& plan, float* staging,
                const float* local_x, float* merged, Stream s, bool residual = false,
                const float* mapped_input = nullptr,
                const uint8_t* qt = nullptr, const uint16_t* ready = nullptr) {
        int inputs = local_x && !residual ? 0 : r.k*dim;
        int floats = inputs+r.k*routes;
        size_t job_bytes = plan.jobs.size()*sizeof(Job);
        if (floats*sizeof(float)+job_bytes > packet_bytes) throw std::logic_error("oversized route packet");
        std::memcpy(staging+floats,plan.jobs.data(),job_bytes);
        size_t bytes = floats*sizeof(float)+job_bytes;
        if (mapped_input) {
            // Stage the pinned packet once on the consumer's compute stream.
            // Only VII without a peer latent needs x in addition to metadata.
            pull_packet(packet.p,mapped_input,bytes,s);
            if (r.stats) {
                r.stats->bytes += bytes;
                if (inputs) ++r.stats->data_legs;
            }
        } else r.copy(packet.p,staging,bytes,hipMemcpyHostToDevice,s,inputs != 0);
        auto base = reinterpret_cast<const float*>(packet.p);
        auto jobs = reinterpret_cast<const Job*>(base+floats);
        if (r.profile) HY4_HIP(hipEventRecord(begin,s));
        MoE m{nullptr,jobs,local_x ? local_x : base,base+inputs,mid.p,part.p,merged,
              nullptr,qt ? nullptr : table.p+layer*experts};
        if (qt) {
            m.xh = ready;
            m.qviews = qtable.p+layer*experts;
            m.qtype[0] = qt[0]; m.qtype[1] = qt[1]; m.qtype[2] = qt[2];
            gpu_quant_moe(plan,m,s,mixed_grid);
        } else gpu_moe(plan,m,s);
        if (r.profile) HY4_HIP(hipEventRecord(end,s));
    }

    void record(Profile& profile) {
        float ms;
        HY4_HIP(hipEventElapsedTime(&ms,begin,end));
        profile.gpu_us[id] += 1000.*ms;
    }
};

float route_fraction(const char* key, float fallback, bool allow_auto = false) {
    const char* text = std::getenv(key);
    if (!text) return fallback;
    if (allow_auto && !std::strcmp(text,"auto")) return -1.f;
    char* end;
    float fraction = std::strtof(text,&end);
    if (end == text || *end || !(fraction >= 0.f && fraction <= 1.f))
        throw std::invalid_argument(string(key)+": expected a fraction in [0,1]"+(allow_auto ? " or auto" : ""));
    return fraction;
}

struct Layer {
    float bias[experts];
    int slot[3][experts];

    // A second cap on the remaining mass also reduces VII and local work.
    // Never discard an individually protected route, even on an all-hot row.
    static void trim(float* gains, float cap, float keep_gain) {
        int order[routes];
        std::iota(order,order+routes,0);
        std::sort(order,order+routes,[&](int a,int b) {
            return gains[a] == gains[b] ? a < b : gains[a] < gains[b];
        });
        float total = std::accumulate(gains,gains+routes,0.f), drop = 0;
        if (!(total > 0)) return;
        for (auto j : order) {
            if (drop+gains[j] > cap*total || gains[j] >= keep_gain*total) break;
            drop += gains[j];
            gains[j] = 0;
        }
        for (int j = 0; j < routes; ++j) gains[j] *= total/(total-drop);
    }

    // choose() emits expert-ID order, not descending gain. Credit both GPUs
    // first, then keep the strongest CPU routes until both limits hold.
    void prune(const int* ids, float* gains, float budget, float keep_gain) const {
        int cold[routes], count = 0;
        float total = 0, kept = 0;
        for (int j = 0; j < routes; ++j) {
            total += gains[j];
            if (slot[cpu][ids[j]] < 0) kept += gains[j];
            else cold[count++] = j;
        }
        std::sort(cold,cold+count,[&](int a, int b) {
            return gains[a] == gains[b] ? a < b : gains[a] > gains[b];
        });
        const float floor = total*(1.f-budget);
        const float protect = total*keep_gain;
        int i = 0;
        while (i < count && (kept == 0.f || kept < floor || gains[cold[i]] >= protect))
            kept += gains[cold[i++]];
        if (i == count) return;
        while (i < count) gains[cold[i++]] = 0.f;
        const float scale = total/kept;
        for (int j = 0; j < routes; ++j) gains[j] *= scale;
    }
};

} // namespace

// Sixteen disjoint stripes give a cheap lower bound on the 16th
// score. Keep ties, and use a second bound for resident-only backfill.
// Both partial sorts therefore see every possible winner.
static int candidates(const float* prob, const float* bias, const int* cold,
                      float* score, int* order) {
    static_assert(routes == 16 && experts % routes == 0);
    const auto missing = _mm256_set1_ps(-INFINITY);
    __m256 any[2]{missing,missing}, hot[2]{missing,missing};
    auto invalid = _mm256_setzero_ps();
    for (int i = 0; i < experts; i += 16) {
        for (int j = 0; j < 2; ++j) {
            int e = i+8*j;
            auto s = _mm256_add_ps(_mm256_loadu_ps(prob+e),_mm256_loadu_ps(bias+e));
            auto mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cold+e)));
            any[j] = _mm256_max_ps(any[j],s);
            hot[j] = _mm256_max_ps(hot[j],_mm256_blendv_ps(missing,s,mask));
            auto abs = _mm256_andnot_ps(_mm256_set1_ps(-0.f),s);
            invalid = _mm256_or_ps(invalid,_mm256_cmp_ps(abs,_mm256_set1_ps(INFINITY),_CMP_NLT_UQ));
            _mm256_storeu_ps(score+e,s);
        }
    }
    if (_mm256_movemask_ps(invalid)) throw std::runtime_error("nonfinite router score");
    auto floor = [](__m256 a, __m256 b) {
        float lane[8];
        _mm256_storeu_ps(lane,_mm256_min_ps(a,b));
        return _mm256_set1_ps(*std::min_element(lane,lane+8));
    };
    auto high = floor(any[0],any[1]), low = floor(hot[0],hot[1]);
    int count = 0;
    for (int e = 0; e < experts; e += 8) {
        auto mask = _mm256_castsi256_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(cold+e)));
        auto cut = _mm256_blendv_ps(high,low,mask);
        unsigned bits = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(score+e),cut,_CMP_GE_OQ));
        for (; bits; bits &= bits-1) order[count++] = e+__builtin_ctz(bits);
    }
    return count;
}

static void select_routes(const float* logits, const float* bias, int* ids, float* gains,
                          const int* cold, bool probabilities = false, int keep = 12) {
    float prob[experts], score[experts];
    int order[experts];
    int count = experts;
    if (cold && probabilities) {
        count = candidates(logits,bias,cold,score,order);
    } else {
        std::iota(order,order+experts,0);
        for (int i = 0; i < experts; ++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite router logit");
            prob[i] = probabilities ? logits[i] : 1.f/(1.f+std::exp(-logits[i]));
            score[i] = prob[i]+bias[i];
            if (!std::isfinite(score[i])) throw std::runtime_error("nonfinite router score");
        }
    }
    const float* p = probabilities ? logits : prob;
    auto better = [&](int a,int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    };
    if (cold) {
        // Keep the strongest routes regardless of location. Fill the rest
        // from resident panels before charging the missing-mass budgets.
        std::partial_sort(order,order+keep,order+count,better);
        std::partial_sort(order+keep,order+routes,order+count,[&](int a,int b) {
            if ((cold[a] < 0) != (cold[b] < 0)) return cold[a] < 0;
            return better(a,b);
        });
    } else std::partial_sort(order,order+routes,order+experts,better);
    std::sort(order,order+routes);
    float total = 0;
    for (int j = 0; j < routes; ++j) total += p[order[j]];
    for (int j = 0; j < routes; ++j) {
        ids[j] = order[j];
        gains[j] = (p[ids[j]]/(total+1.e-20f))*3.998f;
    }
}

void choose(const float* logits, const float* bias, int* ids, float* gains) {
    select_routes(logits,bias,ids,gains,nullptr);
}

struct Routing::Impl {
    Weights weights;
    Topology topology;
    RouteFn observe;
    // E.g. .25/.05 drops at most 25% in total and no single route worth >=5%.
    const bool explicit_bias = std::getenv("HY4_HOT_MARGIN");
    const bool explicit_rank = std::getenv("HY4_COLD_RANK") || std::getenv("HY4_SKETCH");
    const bool explicit_prune = std::getenv("HY4_COLD_PRUNE");
    const float budget = route_fraction("HY4_COLD_PRUNE",0.f,true);
    const float keep_gain = route_fraction("HY4_COLD_KEEP_GAIN",1.f);
    Layer map[layers];
    ColdDispatch cold[layers];
    vector<ExpertView> table;
    vector<QuantExpertView> qtable;
    bool compact = false;
    std::array<std::array<uint8_t,3>,layers> qtypes{};
    vector<float> mid, part;
    float out[n];
    Pinned bounce{sizeof(float)*(max_batch*experts+n)+2*packet_bytes};
    float* mapped[2]{}, *mapped_router = nullptr;
    Device first{0};
    Queue copy{0}, hot{0};
    Fence latent, plans, hot_done, return_done;
    Queue remote{1};
    Fence peer_done, tail_latent, tail_plans;
    Device second{1};
    bool paced = false;
    bool peer_write = false;
    float* peer_x = nullptr;

    Impl(Weights w, PlacementFn place, RouteFn trace)
        : weights(w), topology(w.m.placement().topology), observe(std::move(trace)),
          table(layers*experts), qtable(layers*experts),
          compact(w.m.placement().cold_format == ColdFormat::gguf_q),
          mid(n*routes), part(n*routes) {
        if (place && w.m.placement().cold_format == ColdFormat::mixedbit)
            throw std::invalid_argument("mixedbit requires frozen model placement");
        if (compact) {
            if (place) throw std::invalid_argument("compact experts require frozen model placement");
            const char* grid = std::getenv("HY4_GGUF_GRID");
            if (!grid) grid = "both";
            if (std::strcmp(grid,"split") && std::strcmp(grid,"vii") && std::strcmp(grid,"both"))
                throw std::invalid_argument("HY4_GGUF_GRID: split | vii | both");
            first.mixed_grid = !std::strcmp(grid,"both");
            second.mixed_grid = first.mixed_grid || !std::strcmp(grid,"vii");
            for (int l = 1; l < layers; ++l) qtypes[l] = w.c.expert_qtype(l);
        }
        HY4_HIP(hipSetDevice(0));
        for (int l = 1; l < layers; ++l) {
            auto name = "model.layers."+to_string(l)+".mlp.gate.e_score_correction_bias";
            int d = layer_device(topology,l);
            HY4_HIP(hipSetDevice(d));
            Weights local{w.c,w.m,d};
            download(map[l].bias,local.fp(name,experts),sizeof(map[l].bias));
        }
        bind(place);
        if (topology == Topology::A0) {
            peer_write = enable_peer_access(1,0);
            if (peer_write && enable_peer_access(0,1)) peer_x = second.out.p;
            if (std::getenv("HY4_SERVER_STATS"))
                std::fprintf(stderr,"P2P: return=%d latent=%d\n",peer_write,peer_x != nullptr);
            for (int d : {1,0}) {
                HY4_HIP(hipSetDevice(d));
                void* alias;
                HY4_HIP(hipHostGetDevicePointer(&alias,bounce.data(),0));
                if (!d) mapped_router = static_cast<float*>(alias);
                mapped[d] = static_cast<float*>(alias)+max_batch*experts+2*packet_bytes/sizeof(float);
            }
        }
    }

    ~Impl() {
        // DecodeScope has joined its worker. Retire any final async marker
        // before second.packet is released (it precedes stream destruction).
        if (paced) {
            (void)hipSetDevice(1);
            (void)hipStreamSynchronize(remote.s);
        }
    }

    void note_peer(DecodeScope& scope) {
        if (!scope.peer_gap) {
            auto stream = remote.s;
            auto word = second.packet.p+packet_bytes;
            scope.peer_gap = std::make_unique<PeerGap>([] {
                affinity::bind(affinity::twelve & ~affinity::bit(0));
                HY4_HIP(hipSetDevice(1));
            }, [stream,word] {
                // Do not build a queue of markers behind real work.
                auto state = hipStreamQuery(stream);
                if (state == hipErrorNotReady) return false;
                HY4_HIP(state);
                HY4_HIP(hipMemsetAsync(word,0,sizeof(uint32_t),stream));
                return true;
            });
            paced = true;
        }
        scope.peer_gap->submitted();
    }

    void bind(const PlacementFn& place) {
        const auto& placement = weights.m.placement();
        const bool profiled = !placement.expert_profile.empty();
        std::array<size_t,2> resident{};
        if (compact) {
            qtable.assign(layers*experts,{});
            for (int l = 1; l < layers; ++l) {
                int d = layer_device(topology,l);
                cold[l].bind(weights.m,l);
                for (int id = 0; id < experts; ++id) {
                    int owner = placement.owner[l-1][id];
                    auto q = from_model_quant(weights.m,l,id);
                    qtable[l*experts+id] = q;
                    if (owner != host) {
                        if (owner != d && topology == Topology::B25)
                            throw std::invalid_argument("nonlocal compact expert");
                        ++resident[owner];
                    }
                    int o = owner == host ? cpu : owner;
                    for (int t = 0; t < 3; ++t) map[l].slot[t][id] = o == t ? id : -1;
                }
            }
            if (profiled && resident != placement.gpu_slots)
                throw std::runtime_error("profile owner count mismatch");
            for (auto* device : {&second,&first}) {
                HY4_HIP(hipSetDevice(device->id));
                vector<QuantExpertView> local(qtable.size());
                for (int l = 1; l < layers; ++l)
                    for (int id = 0; id < experts; ++id)
                        if (map[l].slot[device->id][id] >= 0)
                            local[l*experts+id] = qtable[l*experts+id];
                upload(device->qtable.p,local.data(),local.size()*sizeof(QuantExpertView));
            }
            return;
        }
        for (int l = 1; l < layers; ++l) {
            int d = layer_device(topology,l);
            cold[l].bind(weights.m,l);
            for (int id = 0; id < experts; ++id) {
                auto a = cold[l].owns(id) ? Resident{host,{}} :
                         place ? place(l,id) : from_model(weights.m,l,id);
                int owner = a.device == host ? cpu : a.device;
                if (a.device < host || a.device > 1 || (!cold[l].owns(id) &&
                    (!a.view.gu || !a.view.down || !a.view.gu_scale || !a.view.down_scale)))
                    throw std::invalid_argument("invalid expert placement");
                if (topology == Topology::B25 && owner != cpu && owner != d)
                    throw std::invalid_argument("nonlocal B25 placement hook");
                if (owner != cpu) ++resident[owner];
                table[l*experts+id] = a.view;
                for (int d = 0; d < 3; ++d) map[l].slot[d][id] = owner == d ? id : -1;
            }
        }
        if (profiled && resident != placement.gpu_slots)
            throw std::runtime_error("profile owner count mismatch");
        for (auto* device : {&second,&first}) {
            HY4_HIP(hipSetDevice(device->id));
            vector<ExpertView> local(table.size());
            for (int l = 1; l < layers; ++l)
                for (int id = 0; id < experts; ++id)
                    if (map[l].slot[device->id][id] >= 0)
                        local[l*experts+id] = table[l*experts+id];
            upload(device->table.p,local.data(),local.size()*sizeof(ExpertView));
            if (profiled) verify_views(device->table.p,local);
        }
    }

    // No host routing, readback, peer or CPU fallback. The device table
    // contains nulls for every nonlocal expert, including host-resident IDs.
    void screen(const Run& r, int layer, const float* packet, float* merged) {
        if (compact) throw std::invalid_argument("compact expert VRAM screening is unsupported");
        int d = tail_device(topology);
        auto& local = d ? second : first;
        Weights w{weights.c,weights.m,d};
        auto bias = w.fp("model.layers."+to_string(layer)+".mlp.gate.e_score_correction_bias",experts);
        auto gains = reinterpret_cast<float*>(local.packet.p);
        auto jobs = reinterpret_cast<Job*>(gains+nr);
        gpu_hot(packet,bias,jobs,gains,
                {nullptr,nullptr,packet+r.k*experts,nullptr,local.mid.p,local.part.p,
                 merged,nullptr,local.table.p+layer*experts},r.k,r.s);
    }

    void apply(const Run& r, int layer, const float* packet, float* merged,
               const std::function<void()>& shared) {
        int ids[nr];
        auto router = reinterpret_cast<float*>(bounce.data());
        auto x = router+r.k*experts, gains = x+r.k*dim;
        auto local = router+max_batch*experts+packet_bytes/sizeof(float);
        auto peer = local+packet_bytes/sizeof(float);
        size_t bytes = r.k*dim*sizeof(float);
        int owner = layer_device(topology,layer);
        auto scope = DecodeScope::current;
        const bool fast = scope && scope->policy.fast && !r.profile && !r.trace &&
                          topology == Topology::A0 && !observe;
        double prior = r.stats ? r.stats->wait_us : 0;
        Stream dma = r.overlap ? (owner ? remote.s : copy.s) : r.s;
        auto& published = owner ? tail_latent : latent;
        auto& routed = owner ? tail_plans : plans;
        if (r.overlap) {
            // r.s joined the preceding layer's copies before this point.
            published.record(r.s);
            published.join(dma);
        }
        // Both cards consume the same rounded verifier input. Publish it
        // once beside the full FP32 host packet. Keep the VII receive slot
        // separate from first.out, which holds the return from that device.
        const bool packed = r.agent_verify && compact && fast && peer_x && !r.overlap;
        auto xh = packed ? reinterpret_cast<uint16_t*>(first.mid.p)+r.k*routes*dim : nullptr;
        auto x7 = packed ? reinterpret_cast<uint16_t*>(peer_x) : nullptr;
        if (fast) {
            if (packed) publish_half(packet,mapped_router,xh,x7,r.k,dma);
            else publish_router(packet,mapped_router,peer_x,r.k,dma);
            if (r.stats) {
                r.stats->bytes += r.k*(experts+dim)*sizeof(float);
                ++r.stats->data_legs;
            }
        } else r.copy(router,packet,r.k*(experts+dim)*sizeof(float),hipMemcpyDeviceToHost,dma,true);
        if (r.overlap) {
            routed.record(dma);
            shared(); // reads FFN input, never the packet or routed scratch
            r.wait(routed);
        } else if (fast) {
            // Publish just the packet. Shared work can run during host routing.
            routed.record(r.s);
            shared();
            r.wait(routed);
        } else r.wait(r.s);

        if (scope && r.stats) scope->router_us += r.stats->wait_us-prior;
        const Layer& m = map[layer];
        auto start = Clock::now();
        float prune = budget;
        if (prune < 0.f) prune = scope ? scope->policy.auto_prune : 0.f;
        const float tail = fast && !explicit_prune ? scope->policy.tail : 0.f;
        if (fast && !explicit_prune) prune = scope->policy.cold;
        // Loader overrides already modified the device logits / downloaded bias.
        // Otherwise use the current profile without freezing Model::morph.
        float adjusted[experts];
        auto bias = m.bias;
        if (fast && !explicit_bias) {
            for (int i = 0; i < experts; ++i)
                adjusted[i] = m.bias[i] + (m.slot[0][i] >= 0 ? scope->policy.local :
                                           m.slot[1][i] >= 0 ? scope->policy.peer : 0.f);
            bias = adjusted;
        }
        const float reuse = fast && !explicit_bias && !explicit_rank ? scope->policy.reuse : 0.f;
        bool seen[experts]{};
        for (int b = 0; b < r.k; ++b) {
            select_routes(router+b*experts,bias,ids+b*routes,gains+b*routes,
                          fast && !explicit_rank ? m.slot[cpu] : nullptr,fast,
                          fast ? scope->policy.unrestricted : routes);
            if (prune) m.prune(ids+b*routes,gains+b*routes,prune,keep_gain);
            if (tail) m.trim(gains+b*routes,tail,keep_gain);
            if (reuse && b+1 < r.k) {
                // No lookahead across the verifier: only earlier, surviving
                // routes can have already paid for a panel in this tile.
                for (int j = b*routes; j < (b+1)*routes; ++j) {
                    int e = ids[j];
                    if (!seen[e] && gains[j] > 0) {
                        adjusted[e] += reuse;
                        seen[e] = true;
                    }
                }
            }
        }
        auto mask = tail ? gains : nullptr;
        Plan a(r.k,ids,m.slot[0],mask), b(r.k,ids,m.slot[1],mask);
        Plan c(r.k,ids,m.slot[cpu],prune || tail ? gains : nullptr);
        if (r.profile) {
            r.profile->us[Profile::dispatch] += elapsed(start);
            r.profile->jobs[0] += a.jobs.size();
            r.profile->jobs[1] += b.jobs.size();
            r.profile->jobs[cpu] += c.jobs.size();
            for (const auto& j : c.jobs) ++r.profile->cold_m[j.count-1];
        }
        if (observe) observe(layer,r.pos,r.k,ids,gains);
        if (r.trace && layer <= 2) {
            auto p = "L"+to_string(layer)+".";
            r.trace(p+"route_ids",ids,r.k*routes*sizeof(int));
            r.trace(p+"route_weights",gains,r.k*routes*sizeof(float));
        }

        if (r.stats) {
            r.stats->cold_jobs += c.jobs.size();
            if (compact) {
                for (auto type : qtypes[layer])
                    r.stats->cold_bytes += c.jobs.size()*gq_tensor_bytes(GQuant(type));
            } else {
                const bool mixed = weights.m.placement().cold_format == ColdFormat::mixedbit;
                r.stats->cold_bytes += c.jobs.size()*(mixed ? cold::example_bytes : sizeof(Expert));
            }
            for (int j = 0; j < r.k*routes; ++j) {
                int d = m.slot[0][ids[j]] >= 0 ? 0 : m.slot[1][ids[j]] >= 0 ? 1 : cpu;
                ++r.stats->selected[d];
                r.stats->active[d] += gains[j] != 0;
            }
        }
        ExpertTelemetry::instance().record(layer, ids, gains, r.k*routes);
        const bool split = topology == Topology::B25;
        auto& device = owner ? second : first;
        const auto& plan = owner ? b : a;
        bool home = !plan.jobs.empty(), away = !split && !b.jobs.empty();
        // VII's combine writes GPU0 scratch directly or falls back to the
        // portable host slot. The CPU partial stays in the metadata tail.
        if (fast && away) {
            HY4_HIP(hipSetDevice(1));
            // mapped[1] always aliases pinned peer, even on direct return.
            // With remote x already published, VII pulls only gains and jobs.
            auto staging = peer_x ? gains : x;
            auto input = mapped[1]-(peer-staging);
            second.launch(r,layer,b,staging,peer_x,peer_write ? first.out.p : mapped[1],
                          remote.s,false,input,
                          compact ? qtypes[layer].data() : nullptr,x7);
            peer_done.record(remote.s);
            HY4_HIP(hipSetDevice(0));
            if (compact && scope->policy.pace_vii && (r.stats || r.agent_verify)) note_peer(*scope);
        }
        if (!split && home) {
            std::copy_n(gains,r.k*routes,local);
            auto input = fast ? mapped[0]-(peer-local) : nullptr;
            first.launch(r,layer,a,local,packet+r.k*experts,merged,r.overlap ? hot.s : r.s,
                         false,input,
                         compact ? qtypes[layer].data() : nullptr,xh);
            if (r.overlap) hot_done.record(hot.s);
        }
        if (!fast && !r.overlap && !r.profile) shared();
        if (!fast && away) {
            HY4_HIP(hipSetDevice(1));
            second.launch(r,layer,b,x,nullptr,second.out.p,remote.s,false,nullptr,
                          compact ? qtypes[layer].data() : nullptr);
            r.copy(peer,second.out.p,bytes,hipMemcpyDeviceToHost,remote.s,true);
            if (r.overlap) peer_done.record(remote.s);
        }
        bool has_cpu = !c.jobs.empty();
        if (!fast || has_cpu) {
            auto before = Clock::now();
            MoE cm{nullptr,c.jobs.data(),x,gains,mid.data(),part.data(),
                   fast ? peer-n : out,nullptr,compact ? nullptr : table.data()+layer*experts};
            if (compact) {
                cm.qviews = qtable.data()+layer*experts;
                cm.qtype[0] = qtypes[layer][0];
                cm.qtype[1] = qtypes[layer][1];
                cm.qtype[2] = qtypes[layer][2];
            }
            cold[layer].run(c,cm);
            double us = elapsed(before);
            if (r.stats) r.stats->cpu_us += us;
            if (r.profile) {
                r.profile->cpu_us += us;
                r.profile->us[Profile::parallel_moe] += us;
            }
        }
        if (fast) {
            // Next layer's router readback (or head at the last layer) is
            // ordered after this join. No host reuse before it acquires r.s.
            if (away) peer_done.join(r.s);
            if (r.overlap && home) hot_done.join(r.s);
            if (away || has_cpu || !home)
                merge_shards(merged,away ? (peer_write ? first.out.p : mapped[0]) : nullptr,
                             has_cpu ? mapped[0]-n : nullptr,home,r.k,r.s);
            return;
        }
        if (split) {
            // Pay one H2D including *all* dispatch metadata. CPU no longer
            // needs x, so its result goes immediately before the gains.
            std::copy_n(out,r.k*dim,x);
            if (!home) {
                r.copy(merged,x,bytes,hipMemcpyHostToDevice,r.s,true);
                return;
            }
            device.launch(r,layer,plan,x,packet+r.k*experts,merged,r.s,true,nullptr,
                          compact ? qtypes[layer].data() : nullptr);
            if (r.profile) { r.wait(r.s); device.record(*r.profile); }
            r.timed(Profile::dispatch,[&] {
                add_shard(reinterpret_cast<const float*>(device.packet.p),merged,r.k,r.s);
            });
            return;
        }
        if (away) {
            prior = r.stats ? r.stats->wait_us : 0;
            if (r.overlap) r.wait(peer_done);
            else r.wait(remote.s);
            if (scope && r.stats) scope->peer_us += r.stats->wait_us-prior;
            if (r.profile) second.record(*r.profile);
            HY4_HIP(hipSetDevice(0));
        }
        if (home && r.profile) {
            r.wait(r.s);
            first.record(*r.profile);
        }
        r.timed(Profile::dispatch,[&] {
            if (away) {
                for (int i = 0; i < r.k*dim; ++i) peer[i] += out[i];
            } else std::copy_n(out,r.k*dim,peer);
        },false);
        // The peer+CPU partial and local expert write disjoint device
        // buffers. Always join both before the original ordered add/norm.
        r.copy(home ? first.out.p : merged,peer,bytes,hipMemcpyHostToDevice,dma,true);
        if (r.overlap) {
            return_done.record(dma);
            return_done.join(r.s);
            if (home) hot_done.join(r.s);
        }
        if (home) r.timed(Profile::dispatch,[&] { add_shard(first.out.p,merged,r.k,r.s); });
    }
};

Routing::Routing(Weights w, PlacementFn p, RouteFn f)
    : impl_(std::make_unique<Impl>(w,std::move(p),std::move(f))) {}
Routing::~Routing() = default;
void Routing::rebind() { impl_->bind({}); }
void Routing::screen(const Run& r, int layer, const float* packet, float* merged) {
    impl_->screen(r,layer,packet,merged);
}
void Routing::drain(Stream compute, Stream tail) noexcept {
    if (auto scope = DecodeScope::current) scope->peer_gap.reset();
    (void)hipSetDevice(1);
    (void)hipStreamSynchronize(impl_->remote.s);
    if (tail) (void)hipStreamSynchronize(tail);
    (void)hipSetDevice(0);
    (void)hipStreamSynchronize(impl_->hot.s);
    (void)hipStreamSynchronize(impl_->copy.s);
    (void)hipStreamSynchronize(compute);
}
void Routing::apply(const Run& r, int layer, const float* packet, float* merged,
                    const std::function<void()>& shared) {
    impl_->apply(r,layer,packet,merged,shared);
}
} // namespace hy4::target
