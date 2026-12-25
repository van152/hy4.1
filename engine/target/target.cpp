#include "../prefill/engine.hpp"
#include <cmath>
#include "decode.hpp"

namespace hy4::target {
namespace {
constexpr int batch = max_batch, wide = 64*256, dense_width = 13824;

string prefix(int i) { return "model.layers."+to_string(i)+"."; }
string tag(int i) { return "L"+to_string(i)+"."; }

// Bounded to one executable per SWA layer. The first invocation for each
// split count warms the exact kernel path; the next captures and launches.
// A new append has already retired all previous launches on this stream.
struct Segment {
    int tiles = 0, device = 0;
    hipGraphExec_t exec{};
    HC hc{};
    ~Segment() {
        if (exec) { (void)hipSetDevice(device); (void)hipGraphExecDestroy(exec); }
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
    Buffer<unsigned> rejected{1};
    Buffer<uint16_t> rows{batch*width};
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

namespace {
// A Stage owns exactly its layer interval. Only the tail owns the final
// capture and the five DFly taps. The two stages share one Engram prefetch.
struct Stage {
    Weights w;
    int first, end;
    Queue queue;
    Context cache;
    Floats scores;
    Buffer<int> ids;
    int* selection(int i, int b) const { return ids.p+((i-first)*batch+b)*2048; }
    Workspace a;
    Memory memory;
    Routing& routing;
    bool graphs = false;
    Segment swa[layers];

    Stage(Weights weights, int n, Config cfg, int lo, int hi, Routing& routes,
          const std::shared_ptr<runtime::Engram>& io)
        : w(weights), first(lo), end(hi), queue(w.device),
          cache(w.c,n,cfg.chunk,cfg.format,lo,hi), scores(cache.groups),
          ids(n > 2048 ? (hi-lo)*batch*2048 : 1),
          memory(w,batch,lo,hi,io), routing(routes) {}

    HC hyper(const Run& r, const string& base, bool final = false) {
        int rows = final ? 4 : 8;
        HC hc{w.fp(base+"fn",rows*4*width),w.fp(base+"base",rows),w.fp(base+"scale",rows/4),
              a.streams.p,a.partial.p,final ? nullptr : a.post.p,a.mix.p};
        hc_pre(hc,r.k,r.s);
        return hc;
    }

    // Newly complete groups include a possibly partial group from a previous
    // append. On rewind, any group straddling the boundary is rebuilt on reuse.
    void index(const Run& r, int i, const string& p, Context& ctx, const float* mix) {
        int end = r.pos+r.k;
        auto& state = *ctx.layer[i];
        auto next = state.index(r,w,p,mix,ctx.group.p,a.keys.p);
        if (r.trace && i < 3) {
            int first = r.pos/4, complete = end/4-first;
            if (complete) r.dump(tag(i)+"index_k",state.pooled.p+first*128,128,complete);
            r.dump(tag(i)+"index_token",next,128);
        }
        // Until the first eviction every prior key is selected. Do not score
        // unused queries, but keep advancing the compressed-key cache.
        if (end <= 2048 && !r.trace) return;
        w.linear(r,p+"query_projection",a.qa.p,a.index_q.p,2048,1024);
        rotate(a.index_q.p,128,16,ctx.dsa.p+r.pos*64,r.k,r.s);
        w.linear(r,p+"head_weight_projection",mix,a.factors.p,16,width);
        if (r.trace && i < 3) r.dump(tag(i)+"index_q",a.index_q.p,2048);
    }

    void attention(const Run& r, int i, bool dynamic, Context& ctx, int row = 0) {
        auto mix = a.mix.p+row*width;
        auto branch = a.branch.p+row*width;
        auto& state = *ctx.layer[i];
        bool sparse = state.dsa;
        int h = sparse ? 32 : 64, size = h*256;
        auto p = prefix(i)+"self_attn.";
        auto rot = (sparse ? ctx.dsa.p : ctx.swa.p)+r.pos*64;
        auto kv = dynamic ? a.kv_row.p : state.project(r,a.kv_row.p);
        auto proj = sparse ? Profile::dsa_proj : Profile::swa_proj;
        r.timed(proj,[&] {
            w.linear(r,p+"q_a_proj",mix,a.qa.p,1024,width);
            rms(a.qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
            w.linear(r,p+"q_b_proj",a.qa.p,a.q.p,size,1024);
            if (!dynamic) rotate(a.q.p,256,h,rot,r.k,r.s);
            w.linear(r,p+"kv_a_proj_with_mqa",mix,kv,576,width);
            rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
            if (dynamic) swa_rope(a.q.p,kv,reinterpret_cast<float*>(state.data.p),ctx.swa.p,a.position.p,r.s);
            else {
                rotate(kv,576,1,rot,r.k,r.s);
                state.publish(r,kv);
            }
            w.linear(r,p+"linear_gate",mix,a.gate.p,size,width);
        });
        if (r.trace && i < 3) {
            r.dump(tag(i)+"q",a.q.p,size);
            r.dump(tag(i)+"kv_cache",kv,576);
        }
        if (sparse) r.timed(Profile::dsa_index,[&] { index(r,i,p+"compressed_indexer.",ctx,mix); });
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
            w.linear(r,p+"o_proj",a.attention.p,branch,width,size);
            rms(branch,w.bf(p+"post_proj_norm.weight",width),width,width,r.k,r.s);
        });
        if (r.trace && i < 3) r.dump(tag(i)+"attn_out",branch,width);
    }

    void ffn(const Run& r, int i, bool screening) {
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
        if (screening) {
            shared();
            routing.screen(r,i,a.packet.p,a.merged.p);
        } else routing.apply(r,i,a.packet.p,a.merged.p,shared);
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

    HC pre_route(const Run& r, int i, bool dynamic, Context* peer = nullptr) {
        auto p = prefix(i);
        HC hc{};
        r.timed(Profile::ihc,[&] {
            hc = hyper(r,p+"hc_attn_layer.hc_pre.hc_");
            rms(a.mix.p,w.bf(p+"input_layernorm.weight",width),width,width,r.k,r.s);
        });
        if (peer) {
            // Only the attention subroutine sees per-request RoPE, KV,
            // IndexPool and causal positions. Reuse scratch in stream order.
            Run one = r;
            one.k = 1;
            attention(one,i,false,cache);
            one.pos = int(peer->history.size())-1;
            attention(one,i,false,*peer,1);
        } else attention(r,i,dynamic,cache);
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

    void layer(const Run& r, int i, const vector<int>* history, Context* peer = nullptr) {
        if (history) memory.add(r,i,*history,a.streams.p);
        bool capture = history && graphs && r.k == 1 && !r.profile && !r.trace && !cache.layer[i]->dsa && cache.format == KVFormat::fp32 && cache.capacity <= 4096;
        auto hc = capture ? swa[i].run(r,[&] { return pre_route(r,i,true); })
                          : pre_route(r,i,false,peer);
        ffn(r,i,!history);
        r.timed(Profile::ihc,[&] { hc_post(hc,a.branch.p,a.streams.p,r.k,r.s); });
        if (r.trace && i < 3) r.dump(tag(i)+"streams",a.streams.p,width*4);
    }

    void head(const Run& r) {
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
    std::unique_ptr<Context> peer;
    int slot = 0, restored[2]{};
    std::unique_ptr<Pinned> bounce;
    vector<int>& history;
    prefill::Stats counters;
    std::unique_ptr<prefill::Engine> bulk;
    std::shared_ptr<uint64_t> epoch = std::make_shared<uint64_t>(1);
    int last = 0, chunk;
    Stage& tail() { return back ? *back : front; }

    Impl(Weights w, int n, PlacementFn place, RouteFn trace, Config cfg)
        : routing(w,std::move(place),std::move(trace)), io(std::make_shared<runtime::Engram>(w.c)),
          front(w,n,cfg,0,tail_device(w.m.placement().topology) ? split_layer : layers,routing,io),
          history(front.cache.history), chunk(cfg.chunk) {
        if (cfg.pair) peer = std::make_unique<Context>(w.c,n,0,cfg.format);
        if (front.end == split_layer) {
            back = std::make_unique<Stage>(Weights{w.c,w.m,1},n,cfg,split_layer,layers,routing,io);
            bounce = std::make_unique<Pinned>(batch*4*width*sizeof(float));
        } else if (chunk) bulk = std::make_unique<prefill::Engine>(
            w,front.cache,chunk,0,layers,cfg.policy,false,counters);
    }

    vector<float> forward(Run r, Tokens ids, bool output, Context* other = nullptr) {
        auto& t = tail();
        auto& a = t.a;
        const size_t initial = r.stats ? r.stats->data_legs : 0;
        r.timed(Profile::engram_io,[&] { front.memory.prefetch(r,history,other ? &other->history : nullptr); },false);
        auto table = t.w.bf("model.embed_tokens.weight",vocab*width);
        r.timed(Profile::embed,[&] {
            if (back) {
                lookup_rows(table,ids,a.rows.p,r.k,r.s,r.pos,a.position.p);
                bridge(r,*bounce,a.rows.p,front,front.a.rows.p,r.k*width*sizeof(uint16_t));
                expand_rows(front.a.rows.p,front.a.streams.p,r.k,r.s,r.pos,front.a.position.p);
            } else embed(table,ids,a.streams.p,r.k,r.s,r.pos,a.position.p);
        });
        for (int i = 0; i < front.end; ++i) front.layer(r,i,&history,other);
        if (back) {
            bridge(r,*bounce,front.a.streams.p,t,a.streams.p,r.k*4*width*sizeof(float));
            for (int i = t.first; i < t.end; ++i) t.layer(r,i,&history);
            constexpr size_t legs = moe_layers*moe_legs(false)+2*bridge_legs;
            if (r.stats && r.stats->data_legs-initial != legs)
                throw std::logic_error("unexpected B25 payload DMA count");
        }
        if (!output) { r.wait(r.s); return {}; }
        t.head(r);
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
    if (cfg.pair && (cap > 4096 || cfg.chunk || p || f ||
                     m.placement().topology != Topology::A0))
        throw std::invalid_argument("paired decode requires short A0 with no hooks or bulk workspace");
    if (cfg.chunk && (p || f)) throw std::invalid_argument("custom hooks require decode-only mode");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    impl_ = std::make_unique<Impl>(Weights{c,m},cap,std::move(p),std::move(f),cfg);
}
Target::~Target() = default;
int Target::tail() const { return impl_->tail().w.device; }
void Target::enable_graphs(bool enabled) {
    impl_->front.graphs = impl_->tail().graphs = enabled && !impl_->peer;
}
int Target::length() const { return int(impl_->history.size()); }

int Target::chunk_size() const { return impl_->chunk; }

void Target::select(int slot) {
    auto& t = *impl_;
    if (slot == t.slot) return;
    if (!t.peer || (slot != 0 && slot != 1)) throw std::out_of_range("target slot");
    ++*t.epoch;
    t.last = 0;
    auto& c = t.front.cache;
    // The stage and history reference stay fixed. Angles are identical;
    // swap only the independently writable parts, after stream retirement.
    std::swap(c.layer,t.peer->layer);
    c.history.swap(t.peer->history);
    std::swap(c.high_water,t.peer->high_water);
    t.slot = slot;
}

std::array<int,2> Target::append_pair(std::array<int,2> anchors, StepStats* stats) {
    auto& t = *impl_;
    if (!t.peer) throw std::logic_error("paired decode disabled");
    select(0);
    auto ids = checked(anchors.data(),2);
    auto& a = t.front.cache;
    auto& b = *t.peer;
    if (length() >= a.capacity || int(b.history.size()) >= b.capacity)
        throw std::out_of_range("paired context exhausted");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    Run r{length(),2,t.front.queue.s,nullptr,{},stats};
    ++*t.epoch;
    t.last = 0;
    a.history.push_back(anchors[0]);
    b.history.push_back(anchors[1]);
    try {
        auto logits = t.forward(r,ids,true,&b);
        a.high_water = std::max(a.high_water,length());
        b.high_water = std::max(b.high_water,int(b.history.size()));
        return {best(logits.data()),best(logits.data()+vocab)};
    } catch (...) {
        // A device failure is fatal to the owner; neither partial write
        // can be passed off as a committed prefix.
        rewind(0);
        b.history.clear();
        b.high_water = 0;
        throw;
    }
}

const vector<int>& Target::tokens() const { return impl_->history; }

runtime::PrefixTree::View Target::prefix_view() const {
    runtime::PrefixTree::View view;
    view.high_water = impl_->front.cache.high_water;
    for (int i = 0; i < layers; ++i) {
        auto& stage = i < impl_->front.end ? impl_->front : impl_->tail();
        auto& l = *stage.cache.layer[i];
        view.state[i] = {l.data.p,reinterpret_cast<std::byte*>(l.pooled.p),
                         reinterpret_cast<std::byte*>(l.tokens.p),l.rows,l.recent};
    }
    return view;
}

std::unique_ptr<runtime::PrefixTree> Target::prefix_tree(size_t pages) {
    using Tree = runtime::PrefixTree;
    DeviceGuard guard;
    Tree::Layout layout{impl_->front.cache.format,impl_->front.w.m.placement().topology};
    auto bytes = layout.page_bytes();
    std::array<std::shared_ptr<Buffer<std::byte>>,2> pool;
    std::array<std::byte*,2> arena{};
    for (int d : {0,1}) {
        if (!bytes[d] || !pages) continue;
        if (pages > SIZE_MAX/bytes[d]) throw std::overflow_error("prefix capacity");
        HY4_HIP(hipSetDevice(d));
        pool[d] = std::make_shared<Buffer<std::byte>>(pages*bytes[d]);
        arena[d] = pool[d]->p;
    }
    return std::make_unique<Tree>(layout,pages,arena,[this,pool](const vector<Tree::Copy>& ops) {
        DeviceGuard guard;
        for (int d : {0,1}) {
            if (!pool[d]) continue;
            HY4_HIP(hipSetDevice(d));
            auto stream = (d ? impl_->tail() : impl_->front).queue.s;
            try {
                for (auto& op : ops) if (op.device == d)
                    HY4_HIP(hipMemcpyAsync(op.dst,op.src,op.bytes,hipMemcpyDeviceToDevice,stream));
                sync(stream);
            } catch (...) {
                // A failed enqueue may follow successful copies to this page.
                (void)hipStreamSynchronize(stream);
                throw;
            }
        }
    });
}

runtime::PrefixTree::Turn Target::restore(runtime::PrefixTree& tree, const string& domain,
                                          const vector<int>& prompt) {
    if (prompt.size() > size_t(impl_->front.cache.capacity))
        throw std::out_of_range("prefix context");
    rewind(0);
    auto turn = tree.restore(domain,prompt,prefix_view(),impl_->history);
    impl_->front.cache.high_water = length();
    impl_->restored[impl_->slot] = length();
    return turn;
}

void Target::prefill(const vector<int>& ids) {
    if (!impl_->chunk || ids.empty() || int(ids.size()) > impl_->chunk ||
        ids.size()+length() > size_t(impl_->front.cache.capacity))
        throw std::invalid_argument("chunked prefill range");
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        if (impl_->bulk) {
            impl_->bulk->append(ids,nullptr,nullptr,0);
            return;
        }
        // B25 uses the owner-local decode path for each prompt tile, not
        // L9's GPU0-only bulk dispatcher. Chunk controls ACK granularity.
        DeviceGuard guard;
        HY4_HIP(hipSetDevice(tail()));
        for (int i = 0; i < int(ids.size()); i += batch) {
            int k = std::min(batch,int(ids.size())-i);
            Run r{length(),k,impl_->tail().queue.s,nullptr,{}};
            impl_->history.insert(impl_->history.end(),ids.begin()+i,ids.begin()+i+k);
            impl_->forward(r,checked(ids.data()+i,k),false);
        }
        impl_->front.cache.high_water = std::max(impl_->front.cache.high_water,length());
    } catch (...) {
        rewind(0);
        throw;
    }
}

bool Target::reusable(int n) const {
    auto& cache = impl_->front.cache;
    // Restore materializes the visible SWA window and current carry only.
    return !n || (n >= impl_->restored[impl_->slot] &&
                  (cache.capacity <= 4096 || n >= cache.high_water-max_batch));
}

void Target::rewind(int n) {
    if (n < 0 || n > length() || !reusable(n)) throw std::out_of_range("rewind");
    ++*impl_->epoch;
    impl_->last = std::max(0,impl_->last-(length()-n));
    impl_->history.resize(n);
    if (!n) {
        impl_->front.cache.high_water = 0;
        impl_->restored[impl_->slot] = 0;
    }
}

vector<float> Target::append(const vector<int>& ids, Profile* prof, Trace trace, StepStats* stats) {
    auto& cache = impl_->front.cache;
    if (ids.empty() || ids.size() > max_batch || ids.size()+length() > size_t(cache.capacity))
        throw std::out_of_range("target batch or capacity");
    Tokens batch_ids = checked(ids.data(),int(ids.size()));
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(tail()));
    Run r{length(),int(ids.size()),impl_->tail().queue.s,prof,std::move(trace),stats};
    impl_->history.insert(impl_->history.end(),ids.begin(),ids.end());
    ++*impl_->epoch;
    impl_->last = 0;
    try {
        auto result = impl_->forward(r,batch_ids,true);
        cache.high_water = std::max(cache.high_water,length());
        impl_->last = r.k;
        return result;
    } catch (...) {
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
    for (int i = 0; i < layers; ++i) {
        auto& stage = i < impl_->front.end ? impl_->front : t;
        result.kv[i] = stage.cache.layer[i]->view();
        if (length() > 2048 && stage.cache.layer[i]->dsa)
            result.selected[i] = stage.selection(i,result.k-1);
    }
    return result;
}
} // namespace hy4::target
