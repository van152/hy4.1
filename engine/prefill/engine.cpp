#include "engine.hpp"
#include "history.hpp"
#include <future>
#include <numeric>

namespace hy4::prefill {
namespace {
constexpr int Q = 32, wide = 64*256, dense = 13824;
string prefix(int i) { return "model.layers."+to_string(i)+"."; }

void angles(float* dst, int count, int stride, float theta) {
    vector<float> table(count*64);
    for (int j = 0; j < 32; ++j) {
        float inv = 1.f/std::pow(theta,j/32.f);
        for (int i = 0; i < count; ++i) {
            table[i*64+j] = std::cos((i*stride)*inv);
            table[i*64+32+j] = std::sin((i*stride)*inv);
        }
    }
    upload(dst,table.data(),table.size()*sizeof(float));
}

void copy(float* dst, const float* src, size_t n, Stream s) {
    if (n) HY4_HIP(hipMemcpyAsync(dst,src,n*sizeof(float),hipMemcpyDeviceToDevice,s));
}

struct State {
    bool dsa;
    Floats kv, pooled, tail;
    vector<float> shadow;
    State(bool sparse, int n, bool audit) : dsa(sparse), kv((sparse?n:window)*576),
        pooled(sparse?(n+3)/4*128:1), tail(sparse?3*128:1),
        shadow(audit && !sparse ? window*576 : 0) {}
    // Before projecting the new keys, linearize the still-live old window.
    // The ring is untouched until every query in this chunk has consumed it.
    int gather(const Run& r, float* tmp) {
        Suffix history(r.pos,r.pos);
        int old = history.rows;
        history.spans([&](int row,int slot,int count) {
            copy(tmp+row*576,kv.p+slot*576,count*576,r.s);
        });
        if (!shadow.empty() && old) {
            sync(r.s);
            vector<float> got(old*576);
            download(got.data(),tmp,got.size()*sizeof(float));
            if (!std::equal(got.begin(),got.end(),shadow.begin()))
                throw std::runtime_error("SWA ring does not contain chronological suffix");
        }
        return old;
    }
    void commit(const Run& r, const float* tmp, int old) {
        Suffix incoming(r.pos+r.k,r.k);
        auto src = tmp+(old+r.k-incoming.rows)*576;
        incoming.spans([&](int row,int slot,int count) {
            copy(kv.p+slot*576,src+row*576,count*576,r.s);
        });
        if (!shadow.empty()) {
            sync(r.s);
            int count = std::min(window,old+r.k);
            download(shadow.data(),tmp+(old+r.k-count)*576,count*576*sizeof(float));
        }
    }
};

// Check the actual live score rows, not a synthetic distribution. CPU partial
// sort is independent of the device radix selection. Include pads and own tail.
void check_ids(int pos, const float* scores, const int* ids, const float* replay) {
    int n = pos/4;
    vector<float> s(n), ref(n);
    vector<int> order(n), got(2048), expected(2048,-1);
    download(s.data(),scores,n*sizeof(float));
    download(got.data(),ids,2048*sizeof(int));
    download(ref.data(),replay,n*sizeof(float));
    if (s != ref) throw std::runtime_error("IndexPool score replay mismatch at "+to_string(pos));
    for (float v : s) if (!std::isfinite(v)) throw std::runtime_error("nonfinite DSA score");
    std::iota(order.begin(),order.end(),0);
    std::partial_sort(order.begin(),order.begin()+511,order.end(),[&](int a,int b) {
        return s[a] == s[b] ? a < b : s[a] > s[b];
    });
    std::sort(order.begin(),order.begin()+511);
    for (int i = 0; i < 2044; ++i) expected[i] = 4*order[i/4]+i%4;
    for (int j = 0; j <= pos%4; ++j) expected[2044+j] = 4*n+j;
    if (got != expected) throw std::runtime_error("wrong IndexPool IDs at "+to_string(pos));
}
} // namespace

struct Engine::Impl {
    Weights w;
    int capacity, batch, first, end;
    bool audit;
    Stats& stats;
    Queue owner{0};
    std::unique_ptr<State> cache[layers];
    Floats swa, dsa, group, staged, keys, scores;
    Buffer<int> selected{Q*2048}, replay_ids{2048};
    Floats streams, mix, branch, post, partial, qa, q, gate, attention, index_q, factors;
    Floats absorbed{Q*64*576}, splits{Q*32*32*514}, context{Q*64*512}, single{wide};
    Floats g, up, shared, router, down, merged, logits{max_batch*vocab};
    Memory memory;
    Dispatch dispatch;
    vector<int> history;
    bool failed = false;

    Impl(Weights weights, int n, int k, int lo, int hi, Policy mode, bool check, Stats& counters)
        : w(weights), capacity(n), batch(k), first(lo), end(hi), audit(check), stats(counters),
          swa(n*64), dsa(n*64), group((n+3)/4*64), staged((window+k)*576), keys((k+3)*128),
          scores(Q*((n+3)/4)), streams(k*4*width), mix(k*width), branch(k*width), post(k*4),
          partial(k*9*32), qa(k*1024), q(k*wide), gate(k*wide), attention(k*wide),
          index_q(k*2048), factors(k*16), g(k*dense), up(k*dense), shared(k*width),
          router(k*experts), down(k*dim), merged(k*dim), memory(w,k,lo,hi),
          dispatch(w,k,lo,hi,mode,stats) {
        history.reserve(n);
        angles(swa.p,n,1,1.e4f);
        angles(dsa.p,n,1,1.e7f);
        angles(group.p,(n+3)/4,4,1.e7f);
        for (int i = lo; i < hi; ++i) {
            auto shape = w.c.at(prefix(i)+"self_attn.learnable_sink_param").shape;
            if (shape.size()!=1 || (shape[0]!=32 && shape[0]!=64))
                throw std::runtime_error("unknown attention configuration");
            cache[i] = std::make_unique<State>(shape[0]==32,n,audit);
        }
    }

    HC hyper(const Run& r, const string& base, bool final = false) {
        int rows = final ? 4 : 8;
        HC hc{w.fp(base+"fn",rows*4*width),w.fp(base+"base",rows),w.fp(base+"scale",rows/4),
              streams.p,partial.p,final ? nullptr : post.p,mix.p};
        hc_pre(hc,r.k,r.s);
        return hc;
    }

    void index(const Run& r, State& c, const string& p) {
        auto [first_group,tail,complete,remaining] = Groups(r.pos,r.k);
        copy(keys.p,c.tail.p,tail*128,r.s);
        auto next = keys.p+tail*128;
        w.linear(r,p+"token_key_projection",mix.p,next,128,width);
        rms(next,w.bf(p+"token_key_norm.weight",128),128,128,r.k,r.s);
        if (complete) {
            Pool pool{w.fp(p+"key_value_projection.weight",128*128),
                      w.fp(p+"key_gate_projection.weight",128*128),
                      w.fp(p+"intra_group_ape",4*128),w.fp(p+"key_norm.weight",128),
                      keys.p,group.p+first_group*64,c.pooled.p+first_group*128,true};
            pool_keys(pool,complete,r.s);
        }
        copy(c.tail.p,keys.p+complete*4*128,remaining*128,r.s);
        if (r.pos+r.k <= 2048) return;
        w.linear(r,p+"query_projection",qa.p,index_q.p,2048,1024);
        rotate(index_q.p,128,16,dsa.p+r.pos*64,r.k,r.s);
        w.linear(r,p+"head_weight_projection",mix.p,factors.p,16,width);
    }

    void verify(const Run& r, MLA job, int base, int count, const State& c) {
        int size = job.heads*256, stride = (job.length+count-2)/4;
        for (int t = 0; t < count; ++t) {
            int b = base+t, pos = r.pos+b;
            if (b && b+1 != r.k && !(pos>=510 && pos<=513) && !(pos>=2047 && pos<=2051))
                continue;
            sync(r.s);
            auto one = job;
            one.length += t;
            one.query += t*size;
            one.gate += t*size;
            if (job.ids) {
                // Single-row L2 replay uses the absolute query offset. Check
                // scores separately from the CPU tie-aware ranking and feed
                // its independent IDs to the reference attention pass.
                select_keys(index_q.p+b*2048,factors.p+b*16,c.pooled.p,pos+1,
                            single.p,replay_ids.p,r.s);
                sync(r.s);
                check_ids(pos,scores.p+t*stride,job.ids+t*2048,single.p);
                one.ids = replay_ids.p;
                ++stats.checked_dsa;
            } else if (!c.dsa && pos>=window) ++stats.checked_swa;
            one.output = single.p;
            mla(one,r.s);
            sync(r.s);
            vector<float> a(size), ref(size);
            download(a.data(),job.output+t*size,size*sizeof(float));
            download(ref.data(),single.p,size*sizeof(float));
            for (int j = 0; j < size; ++j) {
                double diff = std::abs(double(a[j])-ref[j]);
                if (!(diff <= 1.e-5)) throw std::runtime_error("MLA replay at "+to_string(pos));
                stats.max_mla_error = std::max(stats.max_mla_error,diff);
            }
        }
    }

    void attend(const Run& r, int i) {
        auto& c = *cache[i];
        int h = c.dsa ? 32 : 64, size = h*256;
        int old = c.dsa ? r.pos : c.gather(r,staged.p);
        auto data = c.dsa ? c.kv.p : staged.p;
        auto p = prefix(i)+"self_attn.";
        auto rot = (c.dsa ? dsa.p : swa.p)+r.pos*64;
        auto kv = data+old*576;
        w.linear(r,p+"q_a_proj",mix.p,qa.p,1024,width);
        rms(qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
        w.linear(r,p+"q_b_proj",qa.p,q.p,size,1024);
        rotate(q.p,256,h,rot,r.k,r.s);
        w.linear(r,p+"kv_a_proj_with_mqa",mix.p,kv,576,width);
        rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
        rotate(kv,576,1,rot,r.k,r.s);
        w.linear(r,p+"linear_gate",mix.p,gate.p,size,width);
        if (c.dsa) index(r,c,p+"compressed_indexer.");
        auto kv_b = w.bf(p+"kv_b_proj.weight",448*h*512);
        auto sink = w.fp(p+"learnable_sink_param",h);
        for (int b = 0; b < r.k;) {
            int pos = r.pos+b, count = query_tile(pos,r.k-b,c.dsa);
            bool prune = c.dsa && pos >= 2048;
            if (prune) {
                select_tile(index_q.p+b*2048,factors.p+b*16,c.pooled.p,pos+1,count,
                            scores.p,selected.p,r.s);
                stats.sparse += count;
            }
            MLA job{kv_b,nullptr,q.p+b*size,gate.p+b*size,sink,prune ? selected.p : nullptr,
                    h,c.dsa ? capacity : window+batch,old+b+1,
                    absorbed.p,splits.p,context.p,attention.p+b*size,data,c.dsa ? 2048 : window};
            mla_tile(job,count,r.s);
            if (audit) verify(r,job,b,count,c);
            b += count;
        }
        if (!c.dsa) {
            c.commit(r,staged.p,old);
            stats.evicted += std::max(0,old+r.k-window);
        }
        w.linear(r,p+"o_proj",attention.p,branch.p,width,size);
        rms(branch.p,w.bf(p+"post_proj_norm.weight",width),width,width,r.k,r.s);
    }

    void layer(const Run& r, int i, bool sweep) {
        auto p = prefix(i);
        auto hc = hyper(r,p+"hc_attn_layer.hc_pre.hc_");
        rms(mix.p,w.bf(p+"input_layernorm.weight",width),width,width,r.k,r.s);
        if (audit) sync(r.s);
        auto start = Clock::now();
        attend(r,i);
        if (audit) {
            sync(r.s);
            stats.attention_us += elapsed(start);
        }
        hc_post(hc,branch.p,streams.p,r.k,r.s);
        hc = hyper(r,p+"hc_mlp_layer.hc_pre.hc_");
        rms(mix.p,w.bf(p+"post_attention_layernorm.weight",width),width,width,r.k,r.s);
        p += "mlp.";
        int size = i ? dim : dense;
        auto base = i ? p+"shared_experts." : p;
        w.linear(r,base+"gate_proj",mix.p,g.p,size,width);
        w.linear(r,base+"up_proj",mix.p,up.p,size,width);
        swiglu(g.p,up.p,r.k*size,r.s);
        w.linear(r,base+"down_proj",g.p,i ? shared.p : branch.p,width,size);
        if (!i) rms(branch.p,w.bf(p+"post_fc2_norm.weight",width),width,width,r.k,r.s);
        else {
            w.linear(r,p+"gate",mix.p,router.p,experts,width);
            w.linear(r,p+"routed_expert_down_proj",mix.p,down.p,dim,width);
            dispatch.run(r,i,router.p,down.p,merged.p,sweep && i==1);
            w.linear(r,p+"routed_expert_up_proj",merged.p,branch.p,width,dim);
            rms(branch.p,w.bf(p+"combine_output_norm.weight",width),width,width,r.k,r.s,
                1.e-5f,shared.p);
        }
        hc_post(hc,branch.p,streams.p,r.k,r.s);
    }

    vector<float> append(const vector<int>& ids, const float* input, float* output,
                         int rows, bool sweep) {
        int k = int(ids.size());
        if (failed || k < 1 || k > batch || history.size()+k > size_t(capacity) ||
            (first>0) != bool(input) || (end<layers && !output && !sweep) ||
            rows<0 || rows>std::min(k,max_batch) || (rows && end!=layers))
            throw std::invalid_argument("append shape or invalid session");
        for (int id : ids)
            if (id<0 || id>=vocab || id==120002 || id==120120 || id==120124)
                throw std::invalid_argument("unpadded text only");
        failed = true; // partial writes after an exception must never be reused
        HY4_HIP(hipSetDevice(0));
        Run r{int(history.size()),k,owner.s,nullptr,{}};
        history.insert(history.end(),ids.begin(),ids.end());
        auto site = w.c.tables().lower_bound(first);
        std::future<size_t> pending;
        auto ahead = [&] {
            if (site != w.c.tables().end() && site->first < end)
                pending = std::async(std::launch::async,[&,i=site->first] {
                    return memory.prepare(r,i,history);
                });
        };
        ahead();
        size_t bytes = k*4*width*sizeof(float);
        if (input) r.transfer(streams.p,input,bytes,hipMemcpyHostToDevice,r.s);
        else {
            auto table = w.bf("model.embed_tokens.weight",vocab*width);
            for (int b = 0; b < k; b += max_batch) {
                Tokens t{};
                int n = std::min(max_batch,k-b);
                std::copy_n(ids.data()+b,n,t.id);
                embed(table,t,streams.p+b*4*width,n,r.s);
            }
        }
        for (int i = first; i < end; ++i) {
            if (site != w.c.tables().end() && i == site->first) {
                auto start = Clock::now();
                stats.unique_rows += pending.get();
                stats.wait_io_us += elapsed(start);
                memory.apply(r,i,streams.p);
                ++site;
                ahead();
            }
            layer(r,i,sweep);
        }
        if (output) r.transfer(output,streams.p,bytes,hipMemcpyDeviceToHost,r.s);
        vector<float> result(rows*vocab);
        if (rows) {
            hyper(r,"model.hc_head.hc_head_",true);
            auto x = mix.p+(k-rows)*width;
            rms(x,w.bf("model.norm.weight",width),width,width,rows,r.s);
            Run last{r.pos+k-rows,rows,r.s,nullptr,{}};
            w.linear(last,"lm_head",x,logits.p,vocab,width);
            r.transfer(result.data(),logits.p,result.size()*sizeof(float),hipMemcpyDeviceToHost,r.s);
        }
        sync(r.s);
        failed = false;
        return result;
    }
};

Engine::Engine(Weights w, int n, int b, int first, int end, Policy mode, bool audit, Stats& stats) {
    if (n<1 || n>32768 || b<1 || b>1024 || first<0 || end>layers || first>=end)
        throw std::invalid_argument("engine dimensions");
    DeviceGuard guard;
    p = std::make_unique<Impl>(w,n,b,first,end,mode,audit,stats);
}
Engine::~Engine() = default;
vector<float> Engine::append(const vector<int>& ids, const float* in, float* out, int n, bool sweep) {
    DeviceGuard guard;
    return p->append(ids,in,out,n,sweep);
}
} // namespace hy4::prefill
