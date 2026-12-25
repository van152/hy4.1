#include "../prefill/engine.hpp"
#include <cmath>

namespace hy4::target {
namespace {
constexpr int batch = max_batch, wide = 64*256, dense_width = 13824;

string prefix(int i) { return "model.layers."+to_string(i)+"."; }
string tag(int i) { return "L"+to_string(i)+"."; }

// Bounded to one executable per SWA layer. The first invocation for each
// split count warms the exact kernel path; the next captures and launches.
// A new append has already retired all previous launches on this stream.
struct Segment {
    int tiles = 0;
    hipGraphExec_t exec{};
    HC hc{};
    ~Segment() {
        if (exec) { (void)hipSetDevice(0); (void)hipGraphExecDestroy(exec); }
    }
    template<class F> HC run(const Run& r, F work) {
        int splits = std::min(r.pos/64+1,8);
        if (splits != tiles) {
            if (exec) HY4_HIP(hipGraphExecDestroy(exec));
            exec = nullptr;
            tiles = splits;
            return work();
        }
        if (!exec) {
            auto start = Clock::now();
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
            if (!graph) throw std::runtime_error("invalid SWA graph");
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
    Floats kv_row{batch*576}, keys{(batch+3)*128};
    Floats streams{batch*4*width}, mix{batch*width}, branch{batch*width};
    Floats post{batch*4}, partial{batch*9*32};
    Floats qa{batch*1024}, q{batch*wide}, gate{batch*wide}, attention{batch*wide};
    Floats absorbed{batch*64*576}, splits{batch*64*32*514}, context{batch*64*512};
    Floats index_q{batch*2048}, factors{batch*16};
    Floats g{batch*dense_width}, up{batch*dense_width}, shared{batch*width};
    Floats packet{batch*(experts+dim)}, merged{batch*dim}, logits{batch*vocab};
};
} // namespace

void Weights::linear(const Run& r, const string& path, const float* x, float* y,
                     int rows, int cols, bool bias) const {
    auto name = path+".weight";
    const auto& t = c.at(name);
    if (t.shape.size() != 2 || t.shape[0] != size_t(rows) || t.shape[1] != size_t(cols))
        throw std::runtime_error("projection shape: "+path);
    if (t.encoding == Encoding::fp8_block128 && !bias) {
        Linear l{get<uint8_t>(name,DType::F8_E4M3,rows*cols),bf(t.scale,(rows/128)*(cols/128)),rows,cols};
        fp8_linear(l,x,y,r.k,r.s);
    } else {
        bf_linear(bf(name,rows*cols),x,y,rows,cols,r.k,r.s,bias ? bf(path+".bias",rows) : nullptr);
    }
}

struct Target::Impl {
    Weights w;
    Queue queue{0};
    Context cache;
    Floats scores;
    Buffer<int> ids;
    prefill::Stats counters;
    std::unique_ptr<prefill::Engine> bulk;
    int chunk;
    int* selection(int i, int b) const { return ids.p+(i*batch+b)*2048; }
    Workspace a;
    Memory memory;
    Routing routing;
    vector<int>& history;
    std::shared_ptr<uint64_t> epoch = std::make_shared<uint64_t>(1);
    int last = 0;
    bool graphs = false;
    Segment swa[layers];

    Impl(Weights weights, int n, PlacementFn place, RouteFn trace, Config cfg)
        : w(weights), cache(w.c,n,cfg.chunk,cfg.format), scores(cache.groups),
          ids(n > 2048 ? layers*batch*2048 : 1), chunk(cfg.chunk), memory(w),
          routing(w,std::move(place),std::move(trace)), history(cache.history) {
        if (chunk) bulk = std::make_unique<prefill::Engine>(
            w,cache,chunk,0,layers,cfg.policy,false,counters);
    }

    HC hyper(const Run& r, const string& base, bool final = false) {
        int rows = final ? 4 : 8;
        HC hc{w.fp(base+"fn",rows*4*width),w.fp(base+"base",rows),w.fp(base+"scale",rows/4),
              a.streams.p,a.partial.p,final ? nullptr : a.post.p,a.mix.p};
        hc_pre(hc,r.k,r.s);
        return hc;
    }

    // Newly complete groups include a possibly partial group from a previous
    // append. On rewind, any group straddling the boundary is rebuilt on reuse.
    void index(const Run& r, int i, const string& p) {
        int end = r.pos+r.k;
        auto& state = *cache.layer[i];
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
        rotate(a.index_q.p,128,16,cache.dsa.p+r.pos*64,r.k,r.s);
        w.linear(r,p+"head_weight_projection",a.mix.p,a.factors.p,16,width);
        if (r.trace && i < 3) r.dump(tag(i)+"index_q",a.index_q.p,2048);
    }

    void attention(const Run& r, int i, bool dynamic) {
        auto& state = *cache.layer[i];
        bool sparse = state.dsa;
        int h = sparse ? 32 : 64, size = h*256;
        auto p = prefix(i)+"self_attn.";
        auto rot = (sparse ? cache.dsa.p : cache.swa.p)+r.pos*64;
        auto kv = dynamic ? a.kv_row.p : state.project(r,a.kv_row.p);
        auto proj = sparse ? Profile::dsa_proj : Profile::swa_proj;
        r.timed(proj,[&] {
            w.linear(r,p+"q_a_proj",a.mix.p,a.qa.p,1024,width);
            rms(a.qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
            w.linear(r,p+"q_b_proj",a.qa.p,a.q.p,size,1024);
            if (!dynamic) rotate(a.q.p,256,h,rot,r.k,r.s);
            w.linear(r,p+"kv_a_proj_with_mqa",a.mix.p,kv,576,width);
            rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
            if (dynamic) swa_rope(a.q.p,kv,reinterpret_cast<float*>(state.data.p),cache.swa.p,a.position.p,r.s);
            else {
                rotate(kv,576,1,rot,r.k,r.s);
                state.publish(r,kv);
            }
            w.linear(r,p+"linear_gate",a.mix.p,a.gate.p,size,width);
        });
        if (r.trace && i < 3) {
            r.dump(tag(i)+"q",a.q.p,size);
            r.dump(tag(i)+"kv_cache",kv,576);
        }
        if (sparse) r.timed(Profile::dsa_index,[&] { index(r,i,p+"compressed_indexer."); });
        auto kv_b = w.bf(p+"kv_b_proj.weight",448*h*512);
        auto sink = w.fp(p+"learnable_sink_param",h);
        // One pair of K/V projection reads per block. At an eviction
        // boundary each DSA row still gets its own selected history.
        int group = sparse && r.pos+r.k > 2048 ? 1 : r.k;
        for (int b = 0; b < r.k; b += group) {
            int length = r.pos+b+group;
            bool prune = sparse && length > 2048;
            if (prune) r.timed(Profile::dsa_index,[&] {
                select_keys(a.index_q.p+b*2048,a.factors.p+b*16,
                            state.pooled.p,length,
                            scores.p,selection(i,b),r.s);
            });
            r.timed(sparse ? Profile::dsa_mla : Profile::swa_mla,[&] {
                MLA job{kv_b,state.view(),a.q.p+b*size,a.gate.p+b*size,sink,
                        prune ? selection(i,b) : nullptr,h,length,
                        a.absorbed.p,a.splits.p,a.context.p,a.attention.p+b*size,
                        sparse ? 2048 : 512};
                if (dynamic) job.position = a.position.p;
                mla(job,r.s,group);
            });
        }
        r.timed(proj,[&] {
            w.linear(r,p+"o_proj",a.attention.p,a.branch.p,width,size);
            rms(a.branch.p,w.bf(p+"post_proj_norm.weight",width),width,width,r.k,r.s);
        });
        if (r.trace && i < 3) r.dump(tag(i)+"attn_out",a.branch.p,width);
    }

    void ffn(const Run& r, int i) {
        auto p = prefix(i)+"mlp.";
        auto shared = [&] {
            int size = i ? dim : dense_width;
            auto base = i ? p+"shared_experts." : p;
            w.linear(r,base+"gate_proj",a.mix.p,a.g.p,size,width);
            w.linear(r,base+"up_proj",a.mix.p,a.up.p,size,width);
            swiglu(a.g.p,a.up.p,r.k*size,r.s);
            w.linear(r,base+"down_proj",a.g.p,i ? a.shared.p : a.branch.p,width,size);
            if (!i) rms(a.branch.p,w.bf(p+"post_fc2_norm.weight",width),width,width,r.k,r.s);
        };
        // On the fast path hide shared-expert projection behind the CPU shard.
        if (!i || r.profile) r.timed(Profile::dense_shared,shared);
        if (!i) return;
        routing.apply(r,i,a.packet.p,a.merged.p,shared);
        if (r.trace && i < 3) {
            r.dump(tag(i)+"merged",a.merged.p,dim);
            r.dump(tag(i)+"shared",a.shared.p,width);
        }
        r.timed(Profile::router_latent,[&] {
            w.linear(r,p+"routed_expert_up_proj",a.merged.p,a.branch.p,width,dim);
            rms(a.branch.p,w.bf(p+"combine_output_norm.weight",width),width,width,r.k,r.s,
                1.e-5f,a.shared.p);
        });
    }

    HC pre_route(const Run& r, int i, bool dynamic) {
        auto p = prefix(i);
        HC hc{};
        r.timed(Profile::ihc,[&] {
            hc = hyper(r,p+"hc_attn_layer.hc_pre.hc_");
            rms(a.mix.p,w.bf(p+"input_layernorm.weight",width),width,width,r.k,r.s);
        });
        attention(r,i,dynamic);
        r.timed(Profile::ihc,[&] {
            hc_post(hc,a.branch.p,a.streams.p,r.k,r.s);
            hc = hyper(r,p+"hc_mlp_layer.hc_pre.hc_");
            rms(a.mix.p,w.bf(p+"post_attention_layernorm.weight",width),width,width,r.k,r.s);
        });
        if (i) r.timed(Profile::router_latent,[&] {
            w.linear(r,p+"mlp.gate",a.mix.p,a.packet.p,experts,width);
            w.linear(r,p+"mlp.routed_expert_down_proj",a.mix.p,a.packet.p+r.k*experts,dim,width);
        });
        return hc;
    }

    void layer(const Run& r, int i) {
        memory.add(r,i,history,a.streams.p);
        bool capture = graphs && r.k == 1 && !r.profile && !r.trace && !cache.layer[i]->dsa && cache.format == KVFormat::fp32 && cache.capacity <= 4096;
        auto hc = capture ? swa[i].run(r,[&] { return pre_route(r,i,true); })
                          : pre_route(r,i,false);
        ffn(r,i);
        r.timed(Profile::ihc,[&] { hc_post(hc,a.branch.p,a.streams.p,r.k,r.s); });
        if (r.trace && i < 3) r.dump(tag(i)+"streams",a.streams.p,width*4);
    }

    vector<float> forward(const Run& r, Tokens ids) {
        r.timed(Profile::engram_io,[&] { memory.prefetch(r,history); },false);
        r.timed(Profile::embed,[&] {
            cache.embed_rows(w.bf("model.embed_tokens.weight",vocab*width),ids,
                             a.streams.p,r.k,r.s,r.pos,a.branch.p,a.position.p);
        });
        for (int i = 0; i < layers; ++i) layer(r,i);
        r.timed(Profile::ihc,[&] {
            hyper(r,"model.hc_head.hc_head_",true);
            HY4_HIP(hipMemcpyAsync(a.branch.p,a.mix.p,r.k*width*sizeof(float),
                                    hipMemcpyDeviceToDevice,r.s));
            rms(a.branch.p,w.bf("model.norm.weight",width),width,width,r.k,r.s);
        });
        r.dump("streams",a.streams.p,4*width);
        r.dump("collapsed",a.mix.p,width);
        r.dump("hidden",a.branch.p,width);
        r.timed(Profile::head,[&] { w.linear(r,"lm_head",a.branch.p,a.logits.p,vocab,width); });
        vector<float> logits(r.k*vocab);
        r.copy(logits.data(),a.logits.p,logits.size()*sizeof(float),hipMemcpyDeviceToHost,r.s);
        r.wait(r.s);
        if (r.trace) r.trace("logits",logits.data(),logits.size()*sizeof(float));
        return logits;
    }
};

Target::Target(const Catalog& c, const Model& m, int cap, PlacementFn p, RouteFn f, Config cfg) {
    if (cap < 1 || cap > 131072 || cfg.chunk < 0 || cfg.chunk > 1024)
        throw std::invalid_argument("expected context 1..131072, chunk 0..1024");
    if (cfg.chunk && (p || f)) throw std::invalid_argument("custom hooks require decode-only mode");
    DeviceGuard guard;
    impl_ = std::make_unique<Impl>(Weights{c,m},cap,std::move(p),std::move(f),cfg);
}
Target::~Target() = default;
void Target::enable_graphs(bool enabled) { impl_->graphs = enabled; }
int Target::length() const { return int(impl_->history.size()); }

int Target::chunk_size() const { return impl_->chunk; }
void Target::set_image(Image image) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    impl_->cache.set_image(std::move(image));
}

vector<float> Target::prefill(const vector<int>& ids, bool final) {
    if (!impl_->bulk) throw std::logic_error("chunked prefill disabled");
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        prefill::LastRow row{impl_->a.mix.p,impl_->a.branch.p,{}};
        if (impl_->cache.capacity > 2048)
            for (int i = 0; i < layers; ++i)
                if (runtime::dsa(i)) row.selected[i] = impl_->selection(i,0);
        auto logits = impl_->bulk->append(ids,nullptr,nullptr,final ? 1 : 0,false,
                                         final ? &row : nullptr);
        // The engine fence covers all hidden, recall and cache writes. Do
        // not expose a capture until every DSA layer has reached this tip.
        if (final) impl_->last = 1;
        return logits;
    } catch (...) {
        rewind(0);
        throw;
    }
}

bool Target::reusable(int n) const {
    return !n || impl_->cache.capacity <= 4096 || n >= impl_->cache.high_water-max_batch;
}

void Target::rewind(int n) {
    if (n < 0 || n > length() || !reusable(n)) throw std::out_of_range("rewind");
    ++*impl_->epoch;
    impl_->last = std::max(0,impl_->last-(length()-n));
    impl_->history.resize(n);
    if (!n) {
        impl_->cache.high_water = 0;
        if (impl_->cache.image.height) set_image({});
    }
}

vector<float> Target::append(const vector<int>& ids, Profile* prof, Trace trace, StepStats* stats) {
    if (ids.empty() || ids.size() > max_batch || ids.size()+length() > size_t(impl_->cache.capacity))
        throw std::out_of_range("target batch or capacity");
    impl_->cache.validate(ids);
    Tokens batch_ids{};
    std::copy(ids.begin(),ids.end(),batch_ids.id);
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    Run r{length(),int(ids.size()),impl_->queue.s,prof,std::move(trace),stats};
    impl_->cache.bind(r);
    impl_->history.insert(impl_->history.end(),ids.begin(),ids.end());
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        auto result = impl_->forward(r,batch_ids);
        impl_->cache.high_water = std::max(impl_->cache.high_water,length());
        impl_->last = r.k;
        return result;
    } catch (...) {
        // A failed stream may have dirtied ring slots. Do not reuse this prefix.
        rewind(0);
        throw;
    }
}

Capture Target::capture() const {
    if (!impl_->last) throw std::logic_error("no live target output");
    Capture result{impl_->a.mix.p,impl_->a.branch.p,{},length(),impl_->last};
    result.lease = {impl_->epoch,*impl_->epoch};
    result.rope_delta = impl_->cache.image.delta();
    for (int i = 0; i < layers; ++i) {
        result.kv[i] = impl_->cache.layer[i]->view();
        if (length() > 2048 && impl_->cache.layer[i]->dsa)
            result.selected[i] = impl_->selection(i,result.k-1);
    }
    return result;
}
} // namespace hy4::target
