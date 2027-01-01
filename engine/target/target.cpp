#include "../prefill/engine.hpp"
#include "../prefill/turbo.hpp"
#include "readback.hpp"
#include "decode.hpp"
#include "lora.hpp"
#include "../core/expert_morph.hpp"
#include "../kernels/cold_mixedbit.hpp"
#include <cmath>
#include <cstdio>

namespace hy4::target {
void head_norm(const float*, float*, BF, int, Stream);
namespace {
constexpr int batch = max_batch, wide = 64*256, dense_width = 13824;

string prefix(int i) { return "model.layers."+to_string(i)+"."; }
string tag(int i) { return "L"+to_string(i)+"."; }

// Only replay work with stage-owned addresses. Full SWA reads its position
// on device. Sparse indexing and host dispatch stay outside the graph.
struct Segment {
    int eager_runs = 0;
    int device = 0;
    hipGraphExec_t exec{};
    HC hc{};
    ~Segment() {
        if (exec) { (void)hipSetDevice(device); (void)hipGraphExecDestroy(exec); }
    }
    template<class F> HC run(const Run& r, F work) {
        if (!exec) {
            // Prose is mostly K=1/2. Charging a whole graph build on the
            // second wider proposal can cost more than all its replays.
            auto scope = DecodeScope::current;
            bool rare = scope && scope->policy.all_widths && !scope->policy.agent &&
                        r.k >= 3 && r.k < batch;
            if (eager_runs++ < (rare ? scope->policy.wide_warmup : 1)) return work();
            auto start = Clock::now();
            HY4_HIP(hipGetDevice(&device));
            hipGraph_t graph{};
            HY4_HIP(hipStreamBeginCapture(r.s,hipStreamCaptureModeThreadLocal));
            try {
                hc = work();
                HY4_HIP(hipGetLastError());
            } catch (...) {
                (void)hipStreamEndCapture(r.s,&graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            HY4_HIP(hipStreamEndCapture(r.s,&graph));
            if (!graph) throw std::runtime_error("invalid decode graph");
            hipGraphExec_t built{};
            auto status = hipGraphInstantiate(&built,graph,nullptr,nullptr,0);
            (void)hipGraphDestroy(graph);
            HY4_HIP(status);
            exec = built;
            if (r.stats) r.stats->graph_build_us += elapsed(start);
        }
        HY4_HIP(hipGraphLaunch(exec,r.s));
        if (r.stats) ++r.stats->graph_launches;
        return hc;
    }
};

struct Workspace {
    Buffer<int> position{1};
    Buffer<unsigned> rejected{1};
    Buffer<uint16_t> rows{batch*width};
    Floats kv_row{batch*576}, keys{(batch+3)*128};
    Floats streams{batch*4*width}, mix{batch*width}, branch{batch*width};
    Floats post{batch*4}, partial{batch*9*32};
    Floats qa{batch*1024}, q{batch*wide}, gate{batch*wide}, attention{batch*wide};
    // Either FP32 split accumulators or half K + transposed V for a full DSA tile.
    Floats absorbed{batch*64*576}, splits{batch*2048*(576+512)/2}, context{batch*64*512};
    Floats index_q{batch*2048}, factors{batch*16};
    Floats g{batch*dense_width}, up{batch*dense_width}, shared{batch*width};
    Floats packet{batch*(experts+dim)}, merged{batch*dim}, logits{batch*vocab};
};

void linear_impl(const Weights& w, const Run& r, const string& path, const float* x, float* y,
                 int rows, int cols, bool bias, float* scratch) {
    auto name = path+".weight";
    const auto& t = w.c.at(name);
    if (t.shape.size() != 2 || t.shape[0] != size_t(rows) || t.shape[1] != size_t(cols))
        throw std::runtime_error("projection shape: "+path);
    if (t.encoding == Encoding::fp8_block128 && !bias) {
        if (auto a = w.m.fp6(name,w.device); a.data) {
            fp6_linear(a,x,y,w.packed_scratch,r.k,r.s);
        } else {
            Linear l{w.get<uint8_t>(name,DType::F8_E4M3,rows*cols),
                     w.bf(t.scale,(rows/128)*(cols/128)),rows,cols};
            if (scratch) verify_fp8(l,x,y,scratch,r.k,r.s);
            else fp8_linear(l,x,y,r.k,r.s);
        }
    } else {
        bool packed = false;
        auto weight = w.bf(name,rows*cols,&packed);
        bf_linear(weight,x,y,rows,cols,r.k,r.s,bias ? w.bf(path+".bias",rows) : nullptr,
                  packed,r.agent_bulk || r.agent_verify);
    }
    LoraBank::instance(w.device).apply(path,x,y,rows,cols,r.k,r.s);
}
} // namespace

void Weights::linear(const Run& r, const string& path, const float* x, float* y,
                     int rows, int cols, bool bias) const {
    linear_impl(*this,r,path,x,y,rows,cols,bias,nullptr);
}

namespace {
// A Stage owns exactly its layer interval. Only the tail owns the final
// capture and the five DFly taps. The two stages share one Engram prefetch.
struct Stage {
    Weights w;
    int first, end;
    Queue queue;
    Context cache;
    Buffer<int> ids;
    int* selection(int i, int b) const { return ids.p+((i-first)*batch+b)*2048; }
    Workspace a;
    Memory memory;
    Routing& routing;
    bool graphs = false;
    struct Tile { Segment input, output; };
    struct Full : Tile { Segment shared, finish, swa_round; };
    Tile swa[layers][batch];
    Full full[layers][batch];
    // RouterTap can update its frame and owner map between launches.
    const bool static_router = !std::getenv("HY4_PROMOTE_VII") &&
                               !std::getenv("HY4_COLD_RANK") && !std::getenv("HY4_SKETCH");
    bool matrix = false;
    const int matrix_min;

    // This choice is fixed for all captures of a given stage. The raw
    // path remains available for adapters, router taps and other formats.
    bool paired = false, fused_verify = false, bridge_hc = false;

    bool plain_matrix(const string& name, int rows, int cols) const {
        const auto& t = w.c.at(name);
        return t.dtype == DType::BF16 && t.encoding == Encoding::plain &&
               t.shape.size() == 2 && t.shape[0] == size_t(rows) && t.shape[1] == size_t(cols);
    }

    bool try_pair(const Run& r, const string& p, const string& q,
                  float* y0, float* y1, int n, int m, bool activate = false) const {
        if (!paired || r.profile || r.trace || !matrix_decode()) return false;
        auto left = p+".weight", right = q+".weight";
        if (!plain_matrix(left,n,width) || !plain_matrix(right,m,width)) return false;
        auto a0 = w.bf(left,n*width), a1 = w.bf(right,m*width);
        if (activate) {
            if (n != dim || m != dim) throw std::logic_error("shared projection dimensions");
            bf_shared(a0,a1,a.mix.p,y0,r.k,r.s);
        } else bf_pair(a0,a1,a.mix.p,y0,y1,n,m,r.k,r.s);
        return true;
    }

    Stage(Weights weights, int n, Config cfg, int lo, int hi, Routing& routes,
          const std::shared_ptr<runtime::Engram>& io)
        : w(weights), first(lo), end(hi), queue(w.device),
          cache(w.c,n,cfg.chunk,cfg.format,lo,hi,cfg.prefix),
          ids(n > 2048 ? (hi-lo)*batch*2048 : 1),
          memory(w,batch,lo,hi,io), routing(routes), matrix_min(cfg.agent_fast ? 2 : 5) {
        hipDeviceProp_t prop{};
        HY4_HIP(hipGetDeviceProperties(&prop,w.device));
        w.packed_scratch = a.splits.p;
        matrix = !w.device && end == layers && !std::strncmp(prop.gcnArchName,"gfx1201",7);
        // LoRA adapters only touch o_proj, shared_experts.down_proj and
        // routed_expert_up_proj, which still run through linear_impl() below
        // and receive their delta there.  Paired projections, fused verify and
        // the HC bridge never skip those adapters, so keep them enabled.
        paired = cfg.agent_fast && matrix && static_router && !w.m.placement().z0_savings;
        fused_verify = paired && cfg.agent_verify;
        bridge_hc = fused_verify && cfg.agent_hc;
    }

    // Only cross a boundary when the next ordinary layer will consume
    // the same four streams. A real Engram injection changes that input.
    bool bridged_input(const Run& r, int i) const {
        return r.agent_verify && bridge_hc && i > first+1 && i < end && !w.c.tables().count(i);
    }

    HC hyper(const Run& r, const string& base, bool final = false, BF gamma = nullptr,
             bool ready = false) {
        int rows = final ? 4 : 8;
        HC hc{w.fp(base+"fn",rows*4*width),w.fp(base+"base",rows),w.fp(base+"scale",rows/4),
              a.streams.p,a.partial.p,final ? nullptr : a.post.p,a.mix.p};
        if (ready) hc_finish_norm(hc,gamma,r.k,r.s);
        else if (gamma && r.agent_verify) hc_pre_norm(hc,gamma,r.k,r.s);
        else {
            hc_pre(hc,r.k,r.s);
            if (gamma) rms(a.mix.p,gamma,width,width,r.k,r.s);
        }
        return hc;
    }

    // Newly complete groups include a possibly partial group from a previous
    // append. On rewind, any group straddling the boundary is rebuilt on reuse.
    void index(const Run& r, int i, const string& p) {
        int end = r.pos+r.k;
        auto& state = *cache.layer[i];
        if (r.agent_verify && r.pos >= 2048 && state.recent >= max_batch+3 &&
            plain_matrix(p+"query_projection.weight",2048,1024) &&
            plain_matrix(p+"token_key_projection.weight",128,width) &&
            plain_matrix(p+"head_weight_projection.weight",16,width)) {
            IndexPacket task{w.bf(p+"query_projection.weight",2048*1024),
                             w.bf(p+"token_key_projection.weight",128*width),
                             w.bf(p+"head_weight_projection.weight",16*width),
                             w.bf(p+"token_key_norm.weight",128),a.qa.p,a.mix.p,
                             cache.dsa_angles(r.pos),a.index_q.p,a.keys.p,a.factors.p,
                             state.tokens.p,r.pos,state.recent};
            project_index(task,r.k,r.s);
            state.pool(r,w,p,cache.group.p,a.keys.p,prefill::Groups(r.pos,r.k));
            return;
        }
        auto next = state.index(r,w,p,a.mix.p,cache.group.p,a.keys.p);
        if (r.trace && i < 3) {
            int first = r.pos/4, complete = end/4-first;
            if (complete) r.dump(tag(i)+"index_k",state.pooled.p+first*128,128,complete);
            r.dump(tag(i)+"index_token",next,128);
        }
        // Until the first eviction every prior key is selected. Do not score
        // unused queries, but keep advancing the compressed-key cache.
        if (end <= 2048 && !r.trace) return;
        w.linear(r,p+"query_projection",a.qa.p,a.index_q.p,2048,1024);
        rotate(a.index_q.p,128,16,cache.dsa_angles(r.pos),r.k,r.s);
        w.linear(r,p+"head_weight_projection",a.mix.p,a.factors.p,16,width);
        if (r.trace && i < 3) r.dump(tag(i)+"index_q",a.index_q.p,2048);
    }

    bool matrix_decode() const {
        auto scope = DecodeScope::current;
        return matrix && !cache.image.height && scope && scope->policy.fast;
    }

    bool use_matrix(const Run& r) const {
        // This must be constant across all replays of the same width graph.
        return r.k >= matrix_min && !r.profile && !r.trace && matrix_decode();
    }

    void wide_linear(const Run& r, const string& path, const float* x, float* y, int rows, int cols) {
        // Split MLA storage is idle on either side of attend(). At most
        // 128 packed groups plus 16 partial output tiles, all stage-local.
        static_assert(128*520+16*batch*wide <= batch*64*32*514);
        linear_impl(w,r,path,x,y,rows,cols,false,use_matrix(r) ? a.splits.p : nullptr);
    }

    bool project_joint(const Run& r, const string& p, LayerState& state, bool dynamic, int size) {
        if (!r.agent_verify || !dynamic || !use_matrix(r) ||
            (!state.dsa && state.format != KVFormat::bf16)) return false;
        const auto gate = w.m.fp6(p+"linear_gate.weight",w.device);
        auto name = p+"q_b_proj.weight";
        const auto& t = w.c.at(name);
        if (!gate.data || gate.cols != width || gate.rows != size ||
            t.encoding != Encoding::fp8_block128 || t.shape.size() != 2 ||
            t.shape[0] != size_t(size) || t.shape[1] != 1024 || w.m.fp6(name,w.device).data)
            return false;
        Linear query{w.get<uint8_t>(name,DType::F8_E4M3,size*1024),
                     w.bf(t.scale,(size/128)*8),size,1024};
        // The pre-MLA input, scales and three gate stripes fit together.
        static_assert(32*520+3*max_batch*wide <= batch*64*32*514);
        VerifyPair job{query,gate,a.qa.p,a.kv_row.p,w.bf(p+"q_a_layernorm.weight",1024),
                       w.bf(p+"kv_a_layernorm.weight",512),a.mix.p,a.q.p,a.gate.p,a.splits.p};
        if (!state.dsa) {
            job.ring = reinterpret_cast<uint16_t*>(state.data.p);
            job.rows = state.rows;
            job.angles = cache.swa.p;
            job.position = a.position.p;
        }
        verify_pair(job,r.k,r.s);
        return true;
    }

    void project(const Run& r, int i, bool dynamic) {
        auto& state = *cache.layer[i];
        bool sparse = state.dsa;
        int h = sparse ? 32 : 64, size = h*256;
        auto p = prefix(i)+"self_attn.";
        auto rot = sparse ? cache.dsa_angles(r.pos) : cache.swa.p+r.pos*64;
        auto kv = dynamic ? a.kv_row.p : state.project(r,a.kv_row.p);
        auto proj = sparse ? Profile::dsa_proj : Profile::swa_proj;
        r.timed(proj,[&] {
            const bool both = i && try_pair(r,p+"q_a_proj",p+"kv_a_proj_with_mqa",
                                            a.qa.p,kv,1024,576);
            if (both && project_joint(r,p,state,dynamic,size)) return;
            if (!both) w.linear(r,p+"q_a_proj",a.mix.p,a.qa.p,1024,width);
            rms(a.qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
            wide_linear(r,p+"q_b_proj",a.qa.p,a.q.p,size,1024);
            if (!dynamic) rotate(a.q.p,256,h,rot,r.k,r.s);
            if (!both) w.linear(r,p+"kv_a_proj_with_mqa",a.mix.p,kv,576,width);
            rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
            if (dynamic && !sparse) swa_rope(a.q.p,kv,state.data.p,state.format,state.rows,
                                  cache.swa.p,a.position.p,r.k,r.s);
            else if (!dynamic) {
                rotate(kv,576,1,rot,r.k,r.s);
                state.publish(r,kv);
            }
            wide_linear(r,p+"linear_gate",a.mix.p,a.gate.p,size,width);
        });
        if (r.trace && i < 3) {
            r.dump(tag(i)+"q",a.q.p,size);
            r.dump(tag(i)+"kv_cache",kv,576);
        }
    }

    void attend(const Run& r, int i, bool rolling = false) {
        auto& state = *cache.layer[i];
        bool sparse = state.dsa;
        int h = sparse ? 32 : 64, size = h*256;
        auto p = prefix(i)+"self_attn.";
        if (sparse) r.timed(Profile::dsa_index,[&] { index(r,i,p+"compressed_indexer."); });
        const auto scope = DecodeScope::current;
        const bool tiled = matrix && scope && scope->policy.agent && r.pos >= 2048 &&
                           !r.profile && !r.trace && !cache.image.height;
        bool packed = false, tiled_weights = false;
        auto kv_b = w.kv_b(p+"kv_b_proj.weight",448*h*512,packed,tiled_weights);
        auto sink = w.fp(p+"learnable_sink_param",h);
        // Only split a verifier at the dense/sparse boundary. Each selected
        // row retains its own causal 2048 IDs, including rows later rewound.
        for (int b = 0; b < r.k;) {
            bool prune = sparse && r.pos+b >= 2048;
            int group = sparse && !prune ? std::min(r.k-b,2048-r.pos-b) : r.k-b;
            int length = r.pos+b+group;
            if (prune) r.timed(Profile::dsa_index,[&] {
                // Scores are dead before the first MLA partial is written.
                static_assert((max_context+3)/4 <= 64*32*514);
                auto select = r.agent_verify ? prefill::verify_index : select_tile;
                select(a.index_q.p+b*2048,a.factors.p+b*16,state.pooled.p,
                       r.pos+b+1,group,a.splits.p,selection(i,b),r.s);
            });
            r.timed(sparse ? Profile::dsa_mla : Profile::swa_mla,[&] {
                MLA job{kv_b,state.view(),a.q.p+b*size,a.gate.p+b*size,sink,
                        prune ? selection(i,b) : nullptr,h,length,
                        a.absorbed.p,a.splits.p,a.context.p,a.attention.p+b*size,
                        sparse ? 2048 : 512};
                job.packed = packed;
                job.tiled = tiled_weights;
                if (tiled) {
                    // Matrix attention takes the FIRST length, not the last.
                    // The head's scratch is idle and fits all probability rows.
                    static_assert(vocab >= 32*2048 && vocab >= 64*576);
                    job.length = rolling ? 512 : r.pos+b+1;
                    if (rolling) job.position = a.position.p;
                    job.context = a.logits.p;
                    prefill::matrix_attention(job,group,r.s,r.agent_verify);
                } else mla(job,r.s,group);
            });
            b += group;
        }
    }

    HC post_attention(const Run& r, int i, HC hc) {
        bool sparse = cache.layer[i]->dsa;
        int size = (sparse ? 32 : 64)*256;
        auto p = prefix(i)+"self_attn.";
        r.timed(sparse ? Profile::dsa_proj : Profile::swa_proj,[&] {
            wide_linear(r,p+"o_proj",a.attention.p,a.branch.p,width,size);
            if (!r.agent_verify) rms(a.branch.p,w.bf(p+"post_proj_norm.weight",width),width,width,r.k,r.s);
        });
        if (r.trace && i < 3) r.dump(tag(i)+"attn_out",a.branch.p,width);
        r.timed(Profile::ihc,[&] {
            auto next = prefix(i)+"hc_mlp_layer.hc_pre.hc_";
            bool ready = r.agent_verify && bridge_hc;
            if (ready)
                hc_bridge(hc,a.branch.p,nullptr,w.bf(p+"post_proj_norm.weight",width),
                          a.streams.p,w.fp(next+"fn",8*4*width),r.k,r.s);
            else if (r.agent_verify)
                hc_post_norm(hc,a.branch.p,nullptr,w.bf(p+"post_proj_norm.weight",width),a.streams.p,r.k,r.s);
            else hc_post(hc,a.branch.p,a.streams.p,r.k,r.s);
            hc = hyper(r,next,false,w.bf(prefix(i)+"post_attention_layernorm.weight",width),ready);
        });
        return hc;
    }

    HC pre_attention(const Run& r, int i, bool dynamic) {
        HC hc{};
        r.timed(Profile::ihc,[&] {
            auto p = prefix(i);
            hc = hyper(r,p+"hc_attn_layer.hc_pre.hc_",false,
                       w.bf(p+"input_layernorm.weight",width),bridged_input(r,i));
        });
        project(r,i,dynamic);
        return hc;
    }

    HC attention(const Run& r, int i, bool dynamic, Tile* tile) {
        auto input = [&] { return pre_attention(r,i,dynamic); };
        auto attn = tile ? tile->input.run(r,input) : input();
        auto& state = *cache.layer[i];
        if (dynamic && state.dsa) {
            auto rot = cache.dsa_angles(r.pos);
            if (r.agent_verify && state.format == KVFormat::q8_0_v1 && r.pos+r.k <= state.rows) {
                auto dest = reinterpret_cast<Q8Row*>(state.data.p)+r.pos;
                dsa_store(a.q.p,a.kv_row.p,dest,rot,r.k,r.s);
            } else {
                rotate(a.q.p,256,32,rot,r.k,r.s);
                rotate(a.kv_row.p,576,1,rot,r.k,r.s);
                state.publish(r,a.kv_row.p);
            }
        }
        attend(r,i);
        return attn;
    }

    void ffn(const Run& r, int i, bool screening, HC hc, Full* tile) {
        auto p = prefix(i)+"mlp.";
        auto projections = [&] {
            int size = i ? dim : dense_width;
            auto base = i ? p+"shared_experts." : p;
            bool activated = i && r.agent_verify;
            if (!i || !try_pair(r,base+"gate_proj",base+"up_proj",a.g.p,a.up.p,size,size,activated)) {
                activated = false;
                w.linear(r,base+"gate_proj",a.mix.p,a.g.p,size,width);
                w.linear(r,base+"up_proj",a.mix.p,a.up.p,size,width);
            }
            if (!activated) swiglu(a.g.p,a.up.p,r.k*size,r.s);
            w.linear(r,base+"down_proj",a.g.p,i ? a.shared.p : a.branch.p,width,size);
            if (!i) rms(a.branch.p,w.bf(p+"post_fc2_norm.weight",width),width,width,r.k,r.s);
        };
        auto shared = [&] {
            if (tile) tile->shared.run(r,[&] { projections(); return HC{}; });
            else projections();
        };
        // On the fast path hide shared-expert projection behind the CPU shard.
        if (!i || r.profile) r.timed(Profile::dense_shared,shared);
        if (!i) {
            r.timed(Profile::ihc,[&] { hc_post(hc,a.branch.p,a.streams.p,r.k,r.s); });
            return;
        }
        if (screening) {
            shared();
            routing.screen(r,i,a.packet.p,a.merged.p);
        } else routing.apply(r,i,a.packet.p,a.merged.p,shared);
        if (r.trace && i < 3) {
            r.dump(tag(i)+"merged",a.merged.p,dim);
            r.dump(tag(i)+"shared",a.shared.p,width);
        }
        auto finish = [&] {
            r.timed(Profile::router_latent,[&] {
                w.linear(r,p+"routed_expert_up_proj",a.merged.p,a.branch.p,width,dim);
                auto norm = w.bf(p+"combine_output_norm.weight",width);
                if (bridged_input(r,i+1))
                    hc_bridge(hc,a.branch.p,a.shared.p,norm,a.streams.p,
                              w.fp(prefix(i+1)+"hc_attn_layer.hc_pre.hc_fn",8*4*width),r.k,r.s);
                else if (r.agent_verify) hc_post_norm(hc,a.branch.p,a.shared.p,norm,a.streams.p,r.k,r.s);
                else rms(a.branch.p,norm,width,width,r.k,r.s,1.e-5f,a.shared.p);
            });
            if (!r.agent_verify)
                r.timed(Profile::ihc,[&] { hc_post(hc,a.branch.p,a.streams.p,r.k,r.s); });
            return HC{};
        };
        if (tile && static_router) tile->finish.run(r,finish);
        else finish();
    }

    void layer(const Run& r, int i, const vector<int>* history) {
        if (history) memory.add(r,i,*history,a.streams.p);
        bool decode = history && !r.profile && !r.trace;
        // Keep the FP32 and matrix captures disjoint across profile changes.
        bool accelerated = matrix_decode();
        bool repeated = DecodeScope::current && DecodeScope::current->policy.all_widths;
        auto fused = decode && graphs && accelerated && (r.k == batch || repeated)
                   ? &full[i][r.k-1] : nullptr;
        bool dynamic = decode && (fused || !cache.layer[i]->dsa);
        Tile* tile = fused;
        if (dynamic && graphs && !accelerated)
            tile = &swa[i][r.k-1];
        // Never mix the rolling graph with short, sparse or non-Agent captures.
        const bool rolling = fused && static_router && r.agent_verify &&
                             DecodeScope::current->policy.agent && r.pos >= 2048 &&
                             !cache.layer[i]->dsa && cache.layer[i]->format == KVFormat::bf16;
        auto route = [&] {
            if (i) r.timed(Profile::router_latent,[&] {
                auto p = prefix(i);
                auto x = a.packet.p+r.k*experts;
                if (!try_pair(r,p+"mlp.gate",p+"mlp.routed_expert_down_proj",a.packet.p,x,experts,dim)) {
                    w.linear(r,p+"mlp.gate",a.mix.p,a.packet.p,experts,width);
                    w.linear(r,p+"mlp.routed_expert_down_proj",a.mix.p,x,dim,width);
                }
            });
        };
        HC hc{};
        if (rolling) {
            hc = fused->swa_round.run(r,[&] {
                auto before = pre_attention(r,i,true);
                attend(r,i,true);
                auto post = post_attention(r,i,before);
                route();
                return post;
            });
        } else {
            auto attn = attention(r,i,dynamic,tile);
            auto output = [&] {
                auto post = post_attention(r,i,attn);
                if (fused && static_router) route();
                return post;
            };
            hc = tile ? tile->output.run(r,output) : output();
        }
        if (!fused || !static_router) route();
        ffn(r,i,!history,hc,fused);
        if (r.trace && i < 3) r.dump(tag(i)+"streams",a.streams.p,width*4);
    }

    void head(const Run& r) {
        r.timed(Profile::ihc,[&] {
            hyper(r,"model.hc_head.hc_head_",true);
            // Retain the pre-norm draft tap without a separate D2D copy.
            head_norm(a.mix.p,a.branch.p,w.bf("model.norm.weight",width),r.k,r.s);
        });
        r.dump("streams",a.streams.p,4*width);
        r.dump("collapsed",a.mix.p,width);
        r.dump("hidden",a.branch.p,width);
        r.timed(Profile::head,[&] { w.linear(r,"lm_head",a.branch.p,a.logits.p,vocab,width); });
    }
};

// Synchronize each producer before switching devices. A consumer is ordered
// on its own stream; its D2H at the next hop fences reuse of the same bounce.
void bridge(Run& r, Pinned& stage, const void* src, Stage& dst, void* out, size_t bytes) {
    if (bytes > stage.size()) throw std::logic_error("B25 staging");
    r.copy(stage.data(),src,bytes,hipMemcpyDeviceToHost,r.s,true);
    r.wait(r.s);
    HY4_HIP(hipSetDevice(dst.w.device));
    r.s = dst.queue.s;
    r.copy(out,stage.data(),bytes,hipMemcpyHostToDevice,r.s,true);
}

Tokens checked(const int* ids, int n) {
    Tokens t{};
    if (!ids || n < 1 || n > batch) throw std::invalid_argument("target tile");
    for (int i = 0; i < n; ++i) {
        int id = ids[i];
        if (id < 0 || id >= vocab || id == 120002 || id == 120120 || id == 120124)
            throw std::invalid_argument("expected unpadded text IDs");
        t.id[i] = id;
    }
    return t;
}
} // namespace

struct Target::Impl {
    Routing routing;
    std::shared_ptr<runtime::Engram> io;
    Stage front;
    std::unique_ptr<Stage> back;
    std::unique_ptr<Pinned> bounce;
    vector<int>& history;
    prefill::Stats counters;
    std::unique_ptr<prefill::Engine> bulk;
    std::shared_ptr<uint64_t> epoch = std::make_shared<uint64_t>(1);
    std::unique_ptr<HeadReadback> readback;
    Pinned scores{batch*sizeof(PhraseScore)};
    bool overlap, agent_session;
    int last = 0, chunk;
    Stage& tail() { return back ? *back : front; }

    Impl(Weights w, int n, PlacementFn place, RouteFn trace, Config cfg)
        : routing(w,std::move(place),std::move(trace)), io(std::make_shared<runtime::Engram>(w.c)),
          front(w,n,cfg,0,tail_device(w.m.placement().topology) ? split_layer : layers,routing,io),
          history(front.cache.history), overlap(cfg.overlap), agent_session(cfg.agent_session), chunk(cfg.chunk) {
        if (front.end == split_layer) {
            back = std::make_unique<Stage>(Weights{w.c,w.m,1},n,cfg,split_layer,layers,routing,io);
            bounce = std::make_unique<Pinned>(batch*4*width*sizeof(float));
        } else if (chunk) bulk = std::make_unique<prefill::Engine>(
            w,front.cache,chunk,0,layers,cfg.policy,false,counters);
        HY4_HIP(hipSetDevice(tail().w.device));
        readback = std::make_unique<HeadReadback>(cfg.greedy);
    }

    void drain() noexcept {
        front.memory.drain();
        routing.drain(front.queue.s,back ? back->queue.s : nullptr);
    }

    vector<float> forward(Run r, Tokens ids, bool output, vector<int>* predictions = nullptr) {
        r.overlap = overlap && !r.profile;
        r.agent_verify = front.fused_verify && !r.profile && !r.trace && front.matrix_decode();
        front.cache.bind(r);
        auto& t = tail();
        auto& a = t.a;
        const size_t initial = r.stats ? r.stats->data_legs : 0;
        r.timed(Profile::engram_io,[&] { front.memory.prefetch(r,history,back ? &back->memory : nullptr); },false);
        auto table = t.w.bf("model.embed_tokens.weight",vocab*width);
        r.timed(Profile::embed,[&] {
            if (back) {
                lookup_rows(table,ids,a.rows.p,r.k,r.s,r.pos,a.position.p);
                bridge(r,*bounce,a.rows.p,front,front.a.rows.p,r.k*width*sizeof(uint16_t));
                table = front.a.rows.p;
            }
            front.cache.embed_rows(table,ids,front.a.streams.p,r.k,r.s,r.pos,
                                   front.a.branch.p,front.a.position.p,bool(back));
        });
        for (int i = 0; i < front.end; ++i) front.layer(r,i,&history);
        if (back) {
            bridge(r,*bounce,front.a.streams.p,t,a.streams.p,r.k*4*width*sizeof(float));
            for (int i = t.first; i < t.end; ++i) t.layer(r,i,&history);
            constexpr size_t legs = moe_layers*moe_legs(false)+2*bridge_legs;
            if (r.stats && r.stats->data_legs-initial != legs)
                throw std::logic_error("unexpected B25 payload DMA count");
        }
        if (!output) { r.wait(r.s); return {}; }
        t.head(r);
        auto scope = DecodeScope::current;
        if (predictions && scope && scope->sampling) {
            // Attention scratch is dead after the head, even on B25.
            static_assert(2048*(576+512)/2*sizeof(float) >= 2*vocab*sizeof(GreedyKey));
            readback->sample(r,a.logits.p,*scope->sampling,a.splits.p,*predictions);
            return {};
        }
        if (predictions && scope && scope->scoring && r.k > 1) {
            // Q is dead after the head. Enqueue the small score packet before
            // the existing greedy wait; never transfer a full vocabulary.
            auto scratch = reinterpret_cast<PhraseScore*>(a.q.p);
            size_t bytes = (r.k-1)*sizeof(PhraseScore);
            score_phrase(a.logits.p,ids,scratch,r.k,r.s);
            r.copy(scores.data(),scratch,bytes,hipMemcpyDeviceToHost,r.s);
            if (r.stats) r.stats->head_bytes += bytes;
            auto out = readback->read(r,a.logits.p,predictions);
            std::memcpy(scope->scoring,scores.data(),bytes);
            return out;
        }
        return readback->read(r,a.logits.p,predictions);
    }
};

Target::Target(const Catalog& c, const Model& m, int cap, PlacementFn p, RouteFn f, Config cfg) {
    if (cap < 1 || cap > max_context || cfg.chunk < 0 || cfg.chunk > 2*prefill::device_rows)
        throw std::invalid_argument("expected context 1.."+to_string(max_context)+", chunk 0..2048");
    if (cfg.chunk && (p || f)) throw std::invalid_argument("custom hooks require decode-only mode");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    custom_ = bool(p) || bool(f);
    if (m.profiled_) {
        if (m.bound_.test_and_set()) throw std::logic_error("profiled model already bound");
        bound_ = &m;
    }
    try {
        impl_ = std::make_unique<Impl>(Weights{c,m},cap,std::move(p),std::move(f),cfg);
    } catch (...) {
        if (bound_) bound_->bound_.clear();
        throw;
    }
}
Target::~Target() {
    impl_.reset();
    if (bound_) bound_->bound_.clear();
}

MorphResult Target::morph(Model& model, const string& name) {
    if (&model != bound_ || custom_ || length() || impl_->last)
        throw std::logic_error("profile change requires an idle, native profiled target");
    // Both stages share the front reader. Never cross epochs with an
    // unconfirmed collector or kernel AIO still in flight.
    impl_->front.memory.drain();
    try {
        if (impl_->io->poll_pending()) throw ProfileFatal();
    } catch (...) { throw ProfileFatal(); }
    return model.morph(name,[&] {
        impl_->routing.rebind();
        if (impl_->bulk) impl_->bulk->rebind(model);
    });
}
int Target::tail() const { return impl_->tail().w.device; }
void Target::enable_graphs(bool enabled) {
    impl_->front.graphs = impl_->tail().graphs = enabled;
}
int Target::length() const { return int(impl_->history.size()); }

int Target::chunk_size() const { return impl_->chunk; }
size_t Target::cold_panel_bytes() const {
    // Forecast only. Observed bytes are accumulated using each layer’s format.
    const auto& w = impl_->front.w;
    if (!w.c.compact_experts())
        return w.m.placement().cold_format == ColdFormat::mixedbit ? cold::example_bytes : sizeof(Expert);
    size_t bytes = 0;
    for (int l = 1; l <= moe_layers; ++l)
        for (auto t : w.c.expert_qtype(l)) bytes += gq_tensor_bytes(GQuant(t));
    return bytes/moe_layers;
}
void Target::set_image(Image image) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    auto& cache = impl_->front.cache;
    cache.set_image(std::move(image));
    if (impl_->back) {
        HY4_HIP(hipSetDevice(tail()));
        impl_->back->cache.positions(cache.image);
    }
}

vector<float> Target::prefill(const vector<int>& ids, bool final) {
    auto& front = impl_->front;
    if (!impl_->chunk || ids.empty() || int(ids.size()) > impl_->chunk ||
        ids.size()+length() > size_t(front.cache.capacity))
        throw std::invalid_argument("chunked prefill range");
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        if (final && front.cache.prefix_cache()) {
            DeviceGuard guard;
            HY4_HIP(hipSetDevice(0));
            front.cache.window_copy(length(),true);
        }
        // Keep one stable early checkpoint for retries and edits after a long
        // tool result. The normal device snapshot follows the latest turn.
        auto save_anchor = [&] {
            if (!impl_->agent_session || !final || front.cache.anchor) return;
            const int cut = Layout::anchor_cut(length());
            if (cut && cut >= front.cache.oldest_window()) {
                DeviceGuard guard;
                HY4_HIP(hipSetDevice(0));
                front.cache.window_copy(cut,true,true);
            }
        };
        // A tiny Agent suffix cannot amortize full cold prefill. The decode
        // path already handles a causal K<=8 tail and its DFly handoff.
        auto scope = DecodeScope::current;
        const bool tip_decode = impl_->agent_session && final && length() >= 2048 &&
                                ids.size() <= 128 && scope && scope->policy.agent;
        if (impl_->bulk && !tip_decode) {
            prefill::LastRow row{front.a.mix.p,front.a.branch.p,{}};
            if (front.cache.capacity > 2048)
                for (int i = 0; i < layers; ++i)
                    if (runtime::dsa(i)) row.selected[i] = front.selection(i,0);
            auto logits = impl_->bulk->append(ids,nullptr,nullptr,final ? 1 : 0,false,
                                              final ? &row : nullptr);
            if (final) {
                if (logits.size() != vocab) throw std::logic_error("missing prefill tip");
                best(logits.data());
                impl_->last = 1;
            }
            save_anchor();
            return logits;
        }
        // Each layer runs on its owner. Only the terminal tile runs
        // the head; its last physical row supplies the capture on the tail.
        front.cache.validate(ids);
        DeviceGuard guard;
        HY4_HIP(hipSetDevice(tail()));
        vector<float> logits;
        for (int i = 0; i < int(ids.size()); i += batch) {
            int k = std::min(batch,int(ids.size())-i);
            Run r{length(),k,impl_->tail().queue.s,nullptr,{}};
            Tokens tile{};
            std::copy_n(ids.data()+i,k,tile.id);
            impl_->history.insert(impl_->history.end(),ids.begin()+i,ids.begin()+i+k);
            bool tip = final && i+k == int(ids.size());
            auto out = impl_->forward(r,tile,tip);
            if (tip) {
                logits.assign(out.end()-vocab,out.end());
                impl_->last = k;
            }
        }
        front.cache.high_water = std::max(front.cache.high_water,length());
        save_anchor();
        return logits;
    } catch (...) {
        impl_->drain();
        rewind(0);
        throw;
    }
}

// Only nonfinal prefill boundaries: no logits, speculative tail or output
// lease crosses processes. The next real prompt row rebuilds the capture.
void Target::prefix_file(const char* path, const vector<int>& prompt, bool save) {
    auto& c = impl_->front.cache;
    if (!impl_->bulk || c.format != KVFormat::q8_0_v1 || c.capacity <= 4096 ||
        c.image.height || impl_->last || (save ? c.history != prompt : length() != 0))
        throw std::invalid_argument("prefix requires fresh A0 Q8 long text prefill");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    std::unique_ptr<FILE,decltype(&std::fclose)> file(std::fopen(path,save ? "wbx" : "rb"),std::fclose);
    if (!file) throw std::runtime_error("cannot open prefix file");
    auto io = [&](void* p, size_t bytes) {
        if ((save ? std::fwrite(p,1,bytes,file.get()) : std::fread(p,1,bytes,file.get())) != bytes)
            throw std::runtime_error("short prefix transfer");
    };
    int n = length();
    io(&n,sizeof(n));
    if (n <= 0 || n > c.capacity || n%impl_->chunk || (!save && size_t(n) >= prompt.size()))
        throw std::invalid_argument("expected a strict prompt prefix");
    vector<int> ids(save ? 0 : n);
    io(save ? c.history.data() : ids.data(),size_t(n)*sizeof(int));
    if (!save && !std::equal(ids.begin(),ids.end(),prompt.begin()))
        throw std::invalid_argument("prefix token mismatch");
    vector<std::byte> buf(4*MiB);
    auto transfer = [&](void* p, size_t bytes) {
        for (size_t off = 0; off < bytes; off += buf.size()) {
            size_t count = std::min(buf.size(),bytes-off);
            auto dst = static_cast<std::byte*>(p)+off;
            if (save) download(buf.data(),dst,count);
            io(buf.data(),count);
            if (!save) upload(dst,buf.data(),count);
        }
    };
    for (auto& l : c.layer) {
        transfer(l->data.p,std::min(n,l->rows)*kv_stride(l->format));
        if (!l->dsa) continue;
        transfer(l->pooled.p,(n/4)*128*sizeof(float));
        transfer(l->tokens.p,std::min(n,l->recent)*128*sizeof(float));
    }
    if (std::fclose(file.release())) throw std::runtime_error("prefix close failed");
    if (!save) {
        c.history = std::move(ids);
        c.high_water = n;
        ++*impl_->epoch;
    }
}

bool Target::reusable(int n) const {
    auto& cache = impl_->front.cache;
    if (!n || cache.capacity <= 4096 || n >= cache.high_water-max_batch) return true;
    // Only a group-aligned cut can discard the 12-row IndexPool carry.
    return cache.prefix_cache() && n%4 == 0 &&
           (n >= cache.oldest_window() || n == cache.saved || n == cache.anchor);
}

int Target::matched_prefix(const vector<int>& prompt) const {
    const auto& cache = impl_->front.cache;
    int keep = 0, limit = std::min(length(),int(prompt.size())-1);
    while (keep < limit && cache.history[keep] == prompt[keep]) ++keep;
    if (cache.prefix_cache()) {
        // Canonical replay uses whole bulk tiles. Agent continuation keeps
        // only the common, verified prefix, cut on a sealed IndexPool group.
        // Beyond the rolling ring, use the newest valid checkpoint.
        keep -= keep%(impl_->agent_session ? 4 : impl_->chunk);
        if (!reusable(keep)) return Layout::fallback(keep,cache.saved,cache.anchor);
    }
    return reusable(keep) ? keep : 0;
}

void Target::rewind(int n) {
    if (n < 0 || n > length() || !reusable(n)) throw std::out_of_range("rewind");
    auto& cache = impl_->front.cache;
    if (cache.prefix_cache()) {
        if (!n) cache.ring_floor = 0;
        else if (n < cache.oldest_window()) {
            DeviceGuard guard;
            HY4_HIP(hipSetDevice(0));
            cache.window_copy(n,false,n == cache.anchor && n != cache.saved);
        } else if (n < cache.high_water-max_batch) {
            cache.ring_floor = cache.oldest_window();
            cache.high_water = n+max_batch;
        }
        if (n < cache.saved) cache.saved = 0;
        if (n < cache.anchor) cache.anchor = 0;
    }
    ++*impl_->epoch;
    impl_->last = std::max(0,impl_->last-(length()-n));
    impl_->history.resize(n);
    if (!n) {
        impl_->front.cache.high_water = 0;
        if (impl_->front.cache.image.height) set_image({});
    }
}

vector<float> Target::append(const vector<int>& ids, Profile* prof, Trace trace, StepStats* stats) {
    return append_impl(ids,prof,std::move(trace),stats,nullptr);
}

vector<int> Target::greedy(const vector<int>& ids, StepStats* stats) {
    vector<int> result;
    result.reserve(max_batch);
    append_impl(ids,nullptr,{},stats,&result);
    return result;
}

vector<float> Target::append_impl(const vector<int>& ids, Profile* prof, Trace trace,
                                  StepStats* stats, vector<int>* predictions) {
    auto& cache = impl_->front.cache;
    if (ids.empty() || ids.size() > max_batch || ids.size()+length() > size_t(cache.capacity))
        throw std::out_of_range("target batch or capacity");
    cache.validate(ids);
    Tokens batch_ids{};
    std::copy(ids.begin(),ids.end(),batch_ids.id);
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(tail()));
    Run r{length(),int(ids.size()),impl_->tail().queue.s,prof,std::move(trace),stats};
    impl_->history.insert(impl_->history.end(),ids.begin(),ids.end());
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        auto result = impl_->forward(r,batch_ids,true,predictions);
        cache.high_water = std::max(cache.high_water,length());
        impl_->last = r.k;
        return result;
    } catch (...) {
        // Retire all consumers of pinned data before reusing a failed append.
        impl_->drain();
        // A failed stream may have dirtied ring slots. Do not reuse this prefix.
        rewind(0);
        throw;
    }
}

int Target::screen(const int* ids, int rows) {
    auto& t = impl_->tail();
    if (!impl_->last || rows < 2 || rows > batch || length()+rows > t.cache.capacity)
        throw std::invalid_argument("screen geometry");
    auto tokens = checked(ids,rows);
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(tail()));
    // No P2P: crossing the B25 cut would require DDR. The proxy starts at
    // E on the tail, skips Engram and uses only this card's local layers.
    // The last draft needs no KV row: row i scores proposal i+1.
    StepStats stats;
    Run r{length(),rows-1,t.queue.s,nullptr,{},&stats};
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        auto& a = t.a;
        embed(t.w.bf("model.embed_tokens.weight",vocab*width),tokens,a.streams.p,r.k,r.s);
        for (int i = t.first; i < t.end; ++i) t.layer(r,i,nullptr);
        t.head(r);
        screen_mask(a.logits.p,tokens,a.rejected.p,r.k,r.s);
        unsigned mask;
        r.copy(&mask,a.rejected.p,sizeof(mask),hipMemcpyDeviceToHost,r.s);
        r.wait(r.s);
        if (stats.cold_jobs || stats.copies != 1 || stats.bytes != sizeof(mask))
            throw std::logic_error("unexpected host traffic during VRAM screen");
        // Logical rollback: only guard rows and unsealed/new groups were
        // touched. Exact append rewrites them before they become visible.
        auto& high = impl_->front.cache.high_water;
        high = std::max(high,r.pos+r.k);
        return screen_width(mask,rows);
    } catch (...) {
        rewind(0);
        throw;
    }
}

Capture Target::capture() const {
    if (!impl_->last) throw std::logic_error("no live target output");
    auto& t = impl_->tail();
    Capture result{t.a.mix.p,t.a.branch.p,{},length(),impl_->last};
    result.device = tail();
    result.lease = {impl_->epoch,*impl_->epoch};
    result.rope_delta = impl_->front.cache.image.delta();
    for (int i = 0; i < layers; ++i) {
        auto& stage = i < impl_->front.end ? impl_->front : t;
        result.kv[i] = stage.cache.layer[i]->view();
        if (length() > 2048 && stage.cache.layer[i]->dsa)
            result.selected[i] = stage.selection(i,result.k-1);
    }
    return result;
}
} // namespace hy4::target
