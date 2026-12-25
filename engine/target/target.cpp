#include "runtime.hpp"
#include <cmath>

namespace hy4::target {
namespace {
constexpr int batch = max_batch, wide = 64*256, dense_width = 13824;
constexpr int dsa_count = 12;

string prefix(int i) { return "model.layers."+to_string(i)+"."; }
string tag(int i) { return "L"+to_string(i)+"."; }

void angles(float* dst, int count, int stride, float theta, vision::Span image) {
    vector<float> table(count*64);
    for (int j = 0; j < 32; ++j) {
        float inv = 1.f/std::pow(theta,j/32.f);
        for (int i = 0; i < count; ++i) {
            float angle = image.position(i*stride,j)*inv;
            table[i*64+j] = std::cos(angle);
            table[i*64+32+j] = std::sin(angle);
        }
    }
    upload(dst,table.data(),table.size()*sizeof(float));
}

struct Cache {
    int capacity, groups;
    int slot[layers];
    Floats kv, tokens, pooled, swa, dsa, group, scores;
    Buffer<int> ids;
    explicit Cache(const Catalog& c, int n)
        : capacity(n), groups((n+3)/4), kv(layers*n*576), tokens(dsa_count*n*128),
          pooled(dsa_count*groups*128), swa(n*64), dsa(n*64), group(groups*64), scores(groups),
          ids(n > 2048 ? dsa_count*batch*2048 : 1) {
        int sparse = 0;
        for (int i = 0; i < layers; ++i) {
            auto shape = c.at(prefix(i)+"self_attn.learnable_sink_param").shape;
            if (shape.size()!=1 || (shape[0]!=32 && shape[0]!=64))
                throw std::runtime_error("wrong number of heads");
            slot[i] = shape[0] == 32 ? sparse++ : -1;
        }
        if (sparse != dsa_count) throw std::runtime_error("wrong DSA configuration");
        positions({});
    }
    void positions(vision::Span image) {
        angles(swa.p,capacity,1,1.e4f,image);
        angles(dsa.p,capacity,1,1.e7f,image);
        angles(group.p,groups,4,1.e7f,image);
    }
    int* selection(int i, int b) const { return ids.p+(slot[i]*batch+b)*2048; }
    float* latent(int i) const { return kv.p+i*capacity*576; }
};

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
    Floats kv_row{576};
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
    Cache cache;
    Workspace a;
    Memory memory;
    Routing routing;
    vector<int> history;
    vision::Span image{};
    vector<float> features;
    int last = 0;
    bool graphs = false;
    Segment swa[layers];

    Impl(Weights weights, int n, PlacementFn place, RouteFn trace)
        : w(weights), cache(w.c,n), memory(w), routing(w,std::move(place),std::move(trace)) {
        history.reserve(n);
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
        int slot = cache.slot[i], end = r.pos+r.k;
        auto keys = cache.tokens.p+slot*cache.capacity*128;
        auto pooled = cache.pooled.p+slot*cache.groups*128;
        auto next = keys+r.pos*128;
        w.linear(r,p+"token_key_projection",a.mix.p,next,128,width);
        rms(next,w.bf(p+"token_key_norm.weight",128),128,128,r.k,r.s);
        int first = r.pos/4, complete = end/4-first;
        if (complete) {
            Pool pool{w.fp(p+"key_value_projection.weight",128*128),
                      w.fp(p+"key_gate_projection.weight",128*128),
                      w.fp(p+"intra_group_ape",4*128),w.fp(p+"key_norm.weight",128),
                      keys+first*4*128,cache.group.p+first*64,pooled+first*128,true};
            pool_keys(pool,complete,r.s);
            if (r.trace && i < 3) r.dump(tag(i)+"index_k",pool.pooled,128,complete);
        }
        if (r.trace && i < 3) r.dump(tag(i)+"index_token",next,128);
        // Until the first eviction every prior key is selected. Do not score
        // unused queries, but keep advancing the compressed-key cache.
        if (end <= 2048 && !r.trace) return;
        w.linear(r,p+"query_projection",a.qa.p,a.index_q.p,2048,1024);
        rotate(a.index_q.p,128,16,cache.dsa.p+r.pos*64,r.k,r.s);
        w.linear(r,p+"head_weight_projection",a.mix.p,a.factors.p,16,width);
        if (r.trace && i < 3) r.dump(tag(i)+"index_q",a.index_q.p,2048);
    }

    void attention(const Run& r, int i, bool dynamic) {
        bool sparse = cache.slot[i] >= 0;
        int h = sparse ? 32 : 64, size = h*256;
        auto p = prefix(i)+"self_attn.";
        auto rot = (sparse ? cache.dsa.p : cache.swa.p)+r.pos*64;
        auto kv = dynamic ? a.kv_row.p : cache.latent(i)+r.pos*576;
        auto proj = sparse ? Profile::dsa_proj : Profile::swa_proj;
        r.timed(proj,[&] {
            w.linear(r,p+"q_a_proj",a.mix.p,a.qa.p,1024,width);
            rms(a.qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
            w.linear(r,p+"q_b_proj",a.qa.p,a.q.p,size,1024);
            if (!dynamic) rotate(a.q.p,256,h,rot,r.k,r.s);
            w.linear(r,p+"kv_a_proj_with_mqa",a.mix.p,kv,576,width);
            rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
            if (dynamic) swa_rope(a.q.p,kv,cache.latent(i),cache.swa.p,a.position.p,r.s);
            else rotate(kv,576,1,rot,r.k,r.s);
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
                            cache.pooled.p+cache.slot[i]*cache.groups*128,length,
                            cache.scores.p,cache.selection(i,b),r.s);
            });
            r.timed(sparse ? Profile::dsa_mla : Profile::swa_mla,[&] {
                MLA job{kv_b,nullptr,a.q.p+b*size,a.gate.p+b*size,sink,
                        prune ? cache.selection(i,b) : nullptr,h,cache.capacity,length,
                        a.absorbed.p,a.splits.p,a.context.p,a.attention.p+b*size,
                        cache.latent(i),sparse ? 2048 : 512};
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
        bool capture = graphs && r.k == 1 && !r.profile && !r.trace && cache.slot[i] < 0;
        auto hc = capture ? swa[i].run(r,[&] { return pre_route(r,i,true); })
                          : pre_route(r,i,false);
        ffn(r,i);
        r.timed(Profile::ihc,[&] { hc_post(hc,a.branch.p,a.streams.p,r.k,r.s); });
        if (r.trace && i < 3) r.dump(tag(i)+"streams",a.streams.p,width*4);
    }

    vector<float> forward(const Run& r, Tokens ids) {
        r.timed(Profile::engram_io,[&] { memory.prefetch(r,history); },false);
        r.timed(Profile::embed,[&] {
            // mix is otherwise dead until the first HC collapse. Stage only
            // this append's overlapping feature rows, once for all four streams.
            int first = std::max(r.pos,image.begin);
            int end = std::min(r.pos+r.k,image.begin+image.grid.rows());
            if (first < end)
                r.copy(a.mix.p+(first-r.pos)*width,features.data()+(first-image.begin)*width,
                       (end-first)*width*sizeof(float),hipMemcpyHostToDevice,r.s);
            embed(w.bf("model.embed_tokens.weight",vocab*width),ids,a.streams.p,r.k,r.s,
                  r.pos,a.position.p,a.mix.p);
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

Target::Target(const Catalog& c, const Model& m, int cap, PlacementFn p, RouteFn f) {
    if (cap < 1 || cap > 4608) throw std::invalid_argument("capacity must be 1..4608");
    DeviceGuard guard;
    impl_ = std::make_unique<Impl>(Weights{c,m},cap,std::move(p),std::move(f));
}
Target::~Target() = default;
void Target::enable_graphs(bool enabled) { impl_->graphs = enabled; }
int Target::length() const { return int(impl_->history.size()); }

bool Target::has_image() const { return !impl_->features.empty(); }

void Target::set_image(vision::Span image, vector<float> features) {
    if (length() || has_image() || !image.grid.valid() || image.begin < 1 ||
        image.begin >= impl_->cache.capacity-image.grid.rows() ||
        features.size() != size_t(image.grid.rows())*width)
        throw std::invalid_argument("invalid image attachment");
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    impl_->cache.positions(image);
    impl_->image = image;
    impl_->features = std::move(features);
}

void Target::rewind(int n) {
    if (n < 0 || n > length()) throw std::out_of_range("rewind");
    impl_->last = std::max(0,impl_->last-(length()-n));
    impl_->history.resize(n);
    if (!n && has_image()) {
        DeviceGuard guard;
        HY4_HIP(hipSetDevice(0));
        impl_->cache.positions({});
        impl_->image = {};
        vector<float>().swap(impl_->features);
    }
}

vector<float> Target::append(const vector<int>& ids, Profile* prof, Trace trace, StepStats* stats) {
    if (ids.empty() || ids.size() > max_batch || ids.size()+length() > size_t(impl_->cache.capacity))
        throw std::out_of_range("target batch or capacity");
    Tokens batch_ids{};
    for (size_t i = 0; i < ids.size(); ++i) {
        int id = ids[i];
        if (id < 0 || id >= vocab || id == 120002 || id == 120124 ||
            (id == vision::pad_id) != impl_->image.contains(length()+int(i)))
            throw std::invalid_argument("invalid token or image span");
        batch_ids.id[i] = id;
    }
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    Run r{length(),int(ids.size()),impl_->queue.s,prof,std::move(trace),stats};
    impl_->history.insert(impl_->history.end(),ids.begin(),ids.end());
    impl_->last = 0;
    try {
        auto result = impl_->forward(r,batch_ids);
        impl_->last = r.k;
        return result;
    } catch (...) {
        rewind(r.pos);
        throw;
    }
}

Capture Target::capture() const {
    if (!impl_->last) throw std::logic_error("no live target output");
    Capture result{impl_->a.mix.p,impl_->a.branch.p,{},length(),impl_->last};
    for (int i = 0; i < layers; ++i) {
        result.kv[i] = impl_->cache.latent(i);
        if (length() > 2048 && impl_->cache.slot[i] >= 0)
            result.selected[i] = impl_->cache.selection(i,result.k-1);
    }
    return result;
}
} // namespace hy4::target
