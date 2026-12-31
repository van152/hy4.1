#include "engine.hpp"
#ifdef HY4_TURBO_HIP
#include "turbo.hpp"
#endif
#include "../target/context.hpp"
#include "../target/decode.hpp"
#include "../target/lora.hpp"
#include <future>
#include <iostream>
#include <numeric>

namespace hy4::prefill {
namespace {
constexpr int Q = 32, wide = 64*256, dense = 13824;

// Full Q8 sessions can share the matrix backbone and resident tile pipeline.
bool use_turbo(Weights w, const Context& c, int first, int end, bool audit) {
    if (audit || first || end != layers || c.format != KVFormat::q8_0_v1 ||
        w.m.placement().cold_format == ColdFormat::mixedbit) return false;
    auto flag = std::getenv("HY4_PP_TURBO");
#ifdef HY4_TURBO_HIP
    if (flag && std::strcmp(flag,"1")) return false;
    // The opposite-architecture device images contain stubs, not fallbacks.
    hipDeviceProp_t local{}, peer{};
    HY4_HIP(hipGetDeviceProperties(&local,0));
    HY4_HIP(hipGetDeviceProperties(&peer,1));
    return !std::strncmp(local.gcnArchName,"gfx1201",7) &&
           !std::strncmp(peer.gcnArchName,"gfx906",6);
#else
    return w.m.placement().cold_format == ColdFormat::w4 && flag && !std::strcmp(flag,"1"); // grouped CPU only
#endif
}
int sparse_keys() {
    const char* arg = std::getenv("HY4_PP_DSA");
    if (!arg) return 0; // choose by batch size
    if (!std::strcmp(arg,"2048")) return 2048;
    if (!std::strcmp(arg,"1024")) return 1024;
    if (!std::strcmp(arg,"512")) return 512;
    throw std::invalid_argument("HY4_PP_DSA: 512 | 1024 | 2048");
}
string prefix(int i) { return "model.layers."+to_string(i)+"."; }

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
    bool audit, turbo;
    int sparse = sparse_keys();
    bool profile = std::getenv("HY4_PP_PROFILE");
    double projections = 0, swa = 0, dsa = 0, indexer = 0, ffn = 0;

    void split(const Run& r, Clock::time_point& start, double& bucket) {
        if (!profile) return;
        sync(r.s);
        bucket += elapsed(start);
        start = Clock::now();
    }
    Stats& stats;
    Queue owner{0};
    Context& cache;
    Dispatch dispatch;
    int tile_rows_max;
    Floats staged, keys, scores;
    Buffer<std::byte> window_stage;
    Buffer<int> selected{Q*2048}, replay_ids{2048};
    Floats streams, mix, branch, post, partial, qa, index_q, factors;
    // Engram owns the whole arena before attention. In attention the tile
    // precedes the split-K buffers. During FFN those become MoE mid/part,
    // FP8 activation packing and the shared/routed projections respectively.
    Floats absorbed{Q*64*576}, splits, context{Q*64*576}, single{size_t(std::max(wide,(capacity+3)/4))};
    Floats logits{max_batch*vocab};
    vector<float> shadow[layers];
    // Only bulk WMMA and the non-decode MLA strip need a temporary
    // row-major view. One buffer is reused on the ordered compute stream.
    std::unique_ptr<Buffer<uint16_t>> expanded;
    BF projection(const string& name, int count, Stream s, bool* tiled = nullptr) {
        bool packed = false;
        auto src = tiled ? w.kv_b(name,count,packed,*tiled) : w.bf(name,count,&packed);
        if (!packed) return src;
        if (!expanded) expanded = std::make_unique<Buffer<uint16_t>>(64*448*512);
        restore_bf(src,expanded->p,count,tiled != nullptr,s);
        return expanded->p;
    }
    Memory memory;
    vector<int>& history;
    bool failed = false;

    Impl(Weights weights, Context& session, int k, int lo, int hi, Policy mode, bool check, Stats& counters)
        : w(weights), capacity(session.capacity), batch(k), first(lo), end(hi), audit(check),
          turbo(use_turbo(weights,session,lo,hi,check)), stats(counters),
          cache(session), dispatch(w,k,lo,hi,mode,stats,turbo),
          tile_rows_max(std::min(k,dispatch.tile_size())),
          staged(tile_rows_max*576), keys((tile_rows_max+3)*128),
          scores(Q*session.groups),
          window_stage(k > max_batch ? (window+k)*kv_stride(layer_format(session.format,false)) : 1),
          streams(k*4*width), mix(k*width), branch(k*width), post(k*4),
          partial(k*9*32), qa(tile_rows_max*1024), index_q(tile_rows_max*2048), factors(tile_rows_max*16),
          splits(0,dispatch.scratch()+tile_rows_max*2*routes*dim),
          memory(w,k,lo,hi,{},dispatch.scratch()), history(session.history) {
        w.packed_scratch = splits.p;
        // Standalone FFN uses packed FP8 inputs; lookahead instead needs
        // a 16-query, 512-key K/V tile alongside half as many FFN rows.
        constexpr int ffn_half = device_rows*(width+experts+2*dim);
        static_assert(8*MiB+2*ffn_half*sizeof(float) <= phase_floats*sizeof(float));
        static_assert(16*512*(576+512)/2+ffn_half <= phase_floats);
        if (k > device_rows && (!turbo || mode == Policy::stream))
            throw std::invalid_argument("large chunks require turbo Q8 with CPU cold");
    }

    HC hyper(const Run& r, const string& base, bool final = false, int row = 0) {
        int rows = final ? 4 : 8;
        HC hc{w.fp(base+"fn",rows*4*width),w.fp(base+"base",rows),w.fp(base+"scale",rows/4),
              streams.p+row*4*width,partial.p,final ? nullptr : post.p+row*4,mix.p+row*width};
        hc_pre(hc,r.k,r.s);
        return hc;
    }

    void linear(const Run& r, const string& path, const float* x, float* y, int rows, int cols) {
#ifdef HY4_TURBO_HIP
        if (turbo && (r.k >= 128 || (r.pos >= device_rows && r.k >= 32)) && !(r.k%32) &&
            rows >= 1024 && !(rows%128) && !(cols%128) && cols <= wide) {
            auto name = path+".weight";
            const auto& t = w.c.at(name);
            if (t.shape.size() != 2 || t.shape[0] != size_t(rows) || t.shape[1] != size_t(cols))
                throw std::runtime_error("projection shape: "+path);
            auto packed = t.encoding == Encoding::fp8_block128 ? w.m.fp6(name,w.device) : FP6Linear{};
            if (packed.data) {
                matrix_linear(packed,x,y,r.k,splits.p,r.s,r.agent_bulk);
            } else {
                Linear matrix{nullptr,nullptr,rows,cols};
                if (t.encoding == Encoding::fp8_block128) {
                    matrix.weight = w.get<uint8_t>(name,DType::F8_E4M3,rows*cols);
                    matrix.scale = w.bf(t.scale,(rows/128)*(cols/128));
                } else matrix.weight = reinterpret_cast<const uint8_t*>(projection(name,rows*cols,r.s));
                matrix_linear(matrix,x,y,r.k,splits.p,r.s,r.agent_bulk);
            }
            target::LoraBank::instance(w.device).apply(path,x,y,rows,cols,r.k,r.s);
            return;
        }
#endif
        w.linear(r,path,x,y,rows,cols);
    }

    void index(const Run& r, LayerState& c, const string& p, const float* input) {
        c.index(r,w,p,input,cache.group.p,keys.p);
        if (r.pos+r.k <= 2048) return;
        linear(r,p+"query_projection",qa.p,index_q.p,2048,1024);
        rotate(index_q.p,128,16,cache.dsa_angles(r.pos),r.k,r.s);
        linear(r,p+"head_weight_projection",input,factors.p,16,width);
    }

    void verify(const Run& r, MLA job, int base, int count, const LayerState& c) {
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

    void attend(const Run& r, int i, LastRow* last, int off, int budget) {
        auto input = mix.p+off*width;
        auto output = branch.p+off*width;
        if (profile) sync(r.s);
        auto tick = Clock::now();
        static_assert(3*wide <= 2*routes*dim && dense <= wide);
        float* q = dispatch.scratch();
        float* gate = q+r.k*wide;
        float* attention = gate+r.k*wide;
        auto& c = *cache.layer[i];
        int h = c.dsa ? 32 : 64, size = h*256;
        auto kv = c.project(r,staged.p);
        auto p = prefix(i)+"self_attn.";
        auto rot = c.dsa ? cache.dsa_angles(r.pos) : cache.swa.p+r.pos*64;
        linear(r,p+"q_a_proj",input,qa.p,1024,width);
        rms(qa.p,w.bf(p+"q_a_layernorm.weight",1024),1024,1024,r.k,r.s);
        linear(r,p+"q_b_proj",qa.p,q,size,1024);
        rotate(q,256,h,rot,r.k,r.s);
        linear(r,p+"kv_a_proj_with_mqa",input,kv,576,width);
        rms(kv,w.bf(p+"kv_a_layernorm.weight",512),512,576,r.k,r.s);
        rotate(kv,576,1,rot,r.k,r.s);
        auto view = c.view();
        bool stage = !c.dsa && r.k > max_batch && r.pos+r.k > c.rows;
        auto move = [&](const std::byte* src, int from, std::byte* dst, int to, int start, int n) {
            const auto stride = kv_stride(c.format);
            copy_ring(start,n,from,to,[&](int a,int b,int count) {
                r.copy(dst+b*stride,src+a*stride,count*stride,hipMemcpyDeviceToDevice,r.s);
            });
        };
        if (stage) {
            // Project the entire tile before attention without overwriting the
            // first query's live history. Keep modulo addressing in MLA.
            int old = std::min(window,r.pos);
            view = {window_stage.p,c.format,window+batch};
            move(c.data.p,c.rows,window_stage.p,view.capacity,r.pos-old,old);
            store_kv(window_stage.p,c.format,view.capacity,r.pos,kv,r.k,r.s);
        } else c.publish(r,kv);
        linear(r,p+"linear_gate",input,gate,size,width);
        if (c.dsa) index(r,c,p+"compressed_indexer.",input);
        bool tiled_weights = false;
        auto kv_b = projection(p+"kv_b_proj.weight",448*h*512,r.s,&tiled_weights);
        auto sink = w.fp(p+"learnable_sink_param",h);
        split(r,tick,projections);
        for (int b = 0; b < r.k;) {
            int pos = r.pos+b, count = query_tile(pos,r.k-b,c.dsa);
            bool prune = c.dsa && pos >= 2048;
            int keep = c.dsa ? 2048 : window;
            if (prune) {
#ifdef HY4_TURBO_HIP
                if (turbo && r.k >= 128) {
                    // Preserve the full 2048-ID handoff for speculative decode.
                    if (!last || b+count != r.k) keep = budget;
                    matrix_index(index_q.p+b*2048,factors.p+b*16,c.pooled.p,pos+1,count,
                                 scores.p,selected.p,keep,r.s);
                } else
#endif
                    select_tile(index_q.p+b*2048,factors.p+b*16,c.pooled.p,pos+1,count,
                                scores.p,selected.p,r.s);
                if (last && b+count == r.k)
                    r.copy(last->selected[i],selected.p+(count-1)*2048,2048*sizeof(int),
                           hipMemcpyDeviceToDevice,r.s);
                stats.sparse += count;
                split(r,tick,indexer);
            }
            MLA job{kv_b,view,q+b*size,gate+b*size,sink,prune ? selected.p : nullptr,
                    h,pos+1,
                    absorbed.p,splits.p,context.p,attention+b*size,keep};
            job.tiled = tiled_weights;
#ifdef HY4_TURBO_HIP
            if (turbo && (r.k >= 128 || (r.pos >= device_rows && r.k >= 32)))
                matrix_attention(job,count,r.s,r.agent_pair);
            else
#endif
                mla_tile(job,count,r.s);
            if (prune) split(r,tick,dsa);
            if (audit) verify(r,job,b,count,c);
            b += count;
        }
        split(r,tick,c.dsa ? dsa : swa);
        if (stage) {
            int keep = std::min(c.rows,r.k);
            move(window_stage.p,view.capacity,c.data.p,c.rows,r.pos+r.k-keep,keep);
        }
        if (!c.dsa) {
            stats.evicted += std::max(0,std::min(window,r.pos)+r.k-window);
            if (audit) {
                sync(r.s);
                vector<float> incoming(r.k*576);
                download(incoming.data(),kv,incoming.size()*sizeof(float));
                auto& ref = shadow[i];
                ref.insert(ref.end(),incoming.begin(),incoming.end());
                if (ref.size() > window*576) ref.erase(ref.begin(),ref.end()-window*576);
                int live = int(ref.size()/576), start = r.pos+r.k-live;
                size_t bytes = kv_stride(c.format);
                vector<uint32_t> raw(live*bytes/4);
                int offset = start%c.rows, first = std::min(live,c.rows-offset);
                download(raw.data(),c.data.p+offset*bytes,first*bytes);
                if (first < live) download(raw.data()+first*bytes/4,c.data.p,(live-first)*bytes);
                KVView view{raw.data(),c.format,live};
                for (int j = 0; j < live*576; ++j) {
                    float v = c.format == KVFormat::fp32 ? ref[j] : kv_float(kv_bf(ref[j]));
                    if (view.load(j/576,j%576) != v) throw std::runtime_error("SWA ring mismatch");
                }
            }
        }
        linear(r,p+"o_proj",attention,output,width,size);
        rms(output,w.bf(p+"post_proj_norm.weight",width),width,width,r.k,r.s);
        split(r,tick,projections);
    }

    void attention(const Run& r, int i, int row, bool wide_batch, LastRow* last) {
        auto p = prefix(i);
        auto hc = hyper(r,p+"hc_attn_layer.hc_pre.hc_",false,row);
        rms(hc.mixed,w.bf(p+"input_layernorm.weight",width),width,width,r.k,r.s);
        if (audit) sync(r.s);
        auto start = Clock::now();
        for (int off = 0; off < r.k; off += tile_rows_max) {
            Run tile = r;
            tile.k = std::min(tile_rows_max,r.k-off);
            tile.pos += off;
            int budget = sparse ? sparse : (wide_batch ? 512 : 2048);
            attend(tile,i,off+tile.k == r.k ? last : nullptr,row+off,budget);
        }
        if (audit) {
            sync(r.s);
            stats.attention_us += elapsed(start);
        }
        hc_post(hc,branch.p+row*width,streams.p+row*4*width,r.k,r.s);
    }

    HC prepare_mlp(const Run& r, int i, int row, float* router, float* down) {
        auto p = prefix(i);
        auto hc = hyper(r,p+"hc_mlp_layer.hc_pre.hc_",false,row);
        rms(hc.mixed,w.bf(p+"post_attention_layernorm.weight",width),width,width,r.k,r.s);
        if (i) {
            linear(r,p+"mlp.gate",hc.mixed,router,experts,width);
            linear(r,p+"mlp.routed_expert_down_proj",hc.mixed,down,dim,width);
        }
        return hc;
    }

    float* shared_base(int k) const {
        return splits.p+phase_floats-k*(width+experts+2*dim);
    }

    void mlp(const Run& r, int i, int row, bool wide_batch, bool sweep,
             const std::function<void()>& next = {}, bool final = false, HC ready = {}) {
        auto start = Clock::now();
        auto p = prefix(i);
        auto branch_out = branch.p+row*width;
        // Pack from the high end. A 1024-row half needs 26 MiB, leaving
        // 42 MiB for the next attention (17 MiB for 16 x 512 K/V pairs).
        auto shared = shared_base(r.k);
        auto router = shared+r.k*width;
        auto down = router+r.k*experts;
        auto merged = down+r.k*dim;
        auto hc = ready.mixed ? ready : prepare_mlp(r,i,row,router,down);
        p += "mlp.";
        int size = i ? dim : dense;
        auto base = i ? p+"shared_experts." : p;
        auto shared_mlp = [&] {
            // branch is dead until the routed up-projection. The dense first
            // layer has no dispatch and can borrow the larger attention space.
            static_assert(2*dim <= width);
            // For a full Agent half the two 1536-wide projections fit
            // exactly in this half of branch. Keep the dense first layer
            // and all other cases on the bounded attention scratch policy.
            const bool full = i && r.agent_bulk && r.agent_pair && r.k == device_rows &&
                              w.c.at(base+"gate_proj.weight").dtype == DType::BF16 &&
                              w.c.at(base+"up_proj.weight").dtype == DType::BF16 &&
                              w.c.at(base+"down_proj.weight").dtype == DType::BF16;
            const int step = full ? r.k : tile_rows_max;
            for (int off = 0; off < r.k; off += step) {
                Run tile = r;
                tile.k = std::min(step,r.k-off);
                tile.pos += off;
                float* g = i ? branch_out : dispatch.scratch();
                float* up = g+tile.k*size;
                auto input = hc.mixed+off*width;
                linear(tile,base+"gate_proj",input,g,size,width);
                linear(tile,base+"up_proj",input,up,size,width);
                swiglu(g,up,tile.k*size,r.s);
                linear(tile,base+"down_proj",g,(i ? shared : branch_out)+off*width,width,size);
            }
        };
        if (!i) {
            shared_mlp();
            rms(branch_out,w.bf(p+"post_fc2_norm.weight",width),width,width,r.k,r.s);
        } else {
            split(r,start,ffn);
            dispatch.run(r,i,router,down,merged,sweep && i==1,shared_mlp,wide_batch,next,
                         final,ready.mixed ? row : -1);
            start = Clock::now();
            linear(r,p+"routed_expert_up_proj",merged,branch_out,width,dim);
            rms(branch_out,w.bf(p+"combine_output_norm.weight",width),width,width,r.k,r.s,
                1.e-5f,shared);
        }
        hc_post(hc,branch_out,streams.p+row*4*width,r.k,r.s);
        split(r,start,ffn);
    }

    vector<float> append(const vector<int>& ids, const float* input, float* output,
                         int rows, bool sweep, LastRow* last) {
        int k = int(ids.size());
        if (failed || k < 1 || k > batch || history.size()+k > size_t(capacity) ||
            (first>0) != bool(input) || (end<layers && !output && !sweep) ||
            rows<0 || rows>std::min(k,max_batch) || (rows && end!=layers))
            throw std::invalid_argument("append shape or invalid session");
        if (sweep && batch > device_rows) throw std::invalid_argument("sweep needs one device tile");
        if (last && (first || rows != 1 || sweep || end != layers))
            throw std::invalid_argument("invalid handoff");
        // Keep the final instruction and speculative handoff off the sparse
        // bulk policy. Each row is still processed once, in causal order.
        if (turbo && last && !input && !output && k >= device_rows) {
            auto boundary = ids.begin()+(k/32-1)*32;
            append({ids.begin(),boundary},nullptr,nullptr,0,false,nullptr);
            return append({boundary,ids.end()},nullptr,nullptr,1,false,last);
        }
        auto before = stats;
        auto t0 = Clock::now();
        cache.validate(ids);
        failed = true; // partial writes after an exception must never be reused
        HY4_HIP(hipSetDevice(0));
        Run r{int(history.size()),k,owner.s,nullptr,{}};
        cache.bind(r);
        history.insert(history.end(),ids.begin(),ids.end());
        auto site = w.c.tables().lower_bound(first);
        auto scope = DecodeScope::current;
        auto ticket = scope ? &scope->tile : nullptr;
        const bool native = ticket && ticket->prompt && turbo && !profile && !audit && !sweep &&
                            !input && !output && !first && end == layers &&
                            w.c.compact_experts() && !cache.image.height;
        // Linear projections apply LoRA after both the turbo matrix path and
        // w.linear(), so bulk prefill, host-row reuse and batched Engram reads
        // are safe with adapters loaded.
        r.agent_bulk = native;
        r.agent_reuse = r.agent_bulk && scope->policy.agent_reuse;
        const bool full = native && !last && !rows && k == 2*device_rows &&
                          site != w.c.tables().end() && site->first == 1 &&
                          ticket->prompt->size() <= size_t(capacity) && ticket->matches(history,r.pos);
        bool prepared = ticket && ticket->take(this,r.pos) && full;
        // Only a known, non-final complete tile from this very prompt. A
        // terminal tile can be subdivided or handed to the verifier.
        const auto* prompt = full ? ticket->prompt : nullptr;
        const bool advance = prompt && history.size()+k < prompt->size() &&
            std::all_of(prompt->begin()+history.size(),prompt->begin()+history.size()+k,
                [](int id) { return id >= 0 && id < vocab && id != runtime::pad &&
                                    id != 120124 && id != Image::pad; });
        // Async producers have no DecodeScope. Pass only the team, not
        // a borrowed scope or a second copy of the prompt. All futures
        // below retire before leaving this append, even on cancellation.
        auto* team = r.agent_bulk ? scope->engram_batch() : nullptr;
        std::future<size_t> pending;
        auto ahead = [&] {
            if (site != w.c.tables().end() && site->first < end)
                pending = std::async(std::launch::async,[&,i=site->first,team] {
                    return memory.prepare(r,i,history,team);
                });
            else if (advance) {
                // The last real site has released its host staging. Launch
                // the next first-site read, but never publish any KV here.
                Run next = r;
                next.pos += k;
                pending = std::async(std::launch::async,[this,next,prompt,team] {
                    return memory.prepare(next,1,*prompt,team);
                });
            }
        };
        auto acquire = [&] {
            auto start = Clock::now();
            stats.unique_rows += prepared ? ticket->unique : pending.get();
            prepared = false;
            double waited = elapsed(start);
            stats.wait_io_us += waited;
            if (team) team->wait_us += waited;
        };
        if (prepared) ++stats.prepared_sites;
        else ahead();
        size_t bytes = k*4*width*sizeof(float);
        if (input) r.copy(streams.p,input,bytes,hipMemcpyHostToDevice,r.s);
        else {
            auto table = w.bf("model.embed_tokens.weight",vocab*width);
            for (int b = 0; b < k; b += max_batch) {
                Tokens t{};
                int n = std::min(max_batch,k-b);
                std::copy_n(ids.data()+b,n,t.id);
                cache.embed_rows(table,t,streams.p+b*4*width,n,r.s,r.pos+b,branch.p);
            }
        }
        const char* pipe = std::getenv("HY4_PP_PIPE");
        // Keep the reference MLA path (short tiles or large sparse budgets)
        // out of the overlapping arena. Profiling fences serialize the stages.
        const bool overlap = (!pipe || !std::strcmp(pipe,"1")) && turbo && !profile && !last &&
                             (!sparse || sparse == 512) && k >= 2*device_rows-tile_rows/2;
        Run a = r, b = r;
        a.k = std::min(k,device_rows);
        b.pos += a.k;
        b.k -= a.k;
        bool primed = false;
        // Only equal halves have identical high-end scratch offsets. At
        // the lookahead callback the current half's input and router are
        // dead on GPU0. Keep shared and merged intact until its FFN ends.
        // Host copies alternate between disjoint halves of the pinned arena.
        const bool gate_ahead = overlap && k == 2*device_rows && w.c.compact_experts();
        a.agent_pair = b.agent_pair = full && gate_ahead;
        const bool cross = a.agent_pair;
        HC staged_hc{};
        auto prepare_next = [&](const Run& tile, int i, int row) {
            // partials_ready orders this shared scratch after local MoE.
            // Only touch the half not used by the current FFN; the other
            // half has not finished its preceding layer yet.
            if (cross && site != w.c.tables().end() && i == site->first) {
                if (!row) acquire();
                memory.apply(tile,i,streams.p+row*4*width,false,row);
            }
            attention(tile,i,row,true,nullptr);
            if (gate_ahead) {
                float* router = shared_base(tile.k)+tile.k*width;
                staged_hc = prepare_mlp(tile,i,row,router,router+tile.k*experts);
                dispatch.stage(tile,router,router+tile.k*experts,row);
            }
        };
        for (int i = first; i < end; ++i) {
            const bool at_site = site != w.c.tables().end() && i == site->first;
            const bool split_site = at_site && cross && primed;
            if (at_site && !split_site) {
                acquire();
                memory.apply(r,i,streams.p);
                ++site;
                ahead();
            }
            if (!overlap || !i) {
                attention(r,i,0,k >= device_rows,last);
                mlp(r,i,0,k >= device_rows,sweep,{},last != nullptr);
                continue;
            }
            // A(i), B(i), A(i+1), ... in strictly causal order per layer.
            // Only the native equal-half path can issue Engram one half at a time.
            if (!primed) attention(a,i,0,true,nullptr);
            mlp(a,i,0,true,false,[&] { prepare_next(b,i,a.k); },false,primed ? staged_hc : HC{});
            // dispatch.run() fenced the second H2D on the owner stream. It is now
            // safe for the next host producer to reuse both halves.
            if (split_site) { ++site; ahead(); }
            primed = i+1 < end && (cross || site == w.c.tables().end() || site->first != i+1);
            if (primed) mlp(b,i,a.k,true,false,[&] { prepare_next(a,i+1,0); },false,staged_hc);
            else mlp(b,i,a.k,true,false,{},false,staged_hc);
        }
        if (output) r.copy(output,streams.p,bytes,hipMemcpyDeviceToHost,r.s);
        vector<float> result(rows*vocab);
        if (rows) {
            hyper(r,"model.hc_head.hc_head_",true);
            auto x = mix.p+(k-rows)*width;
            if (last) r.copy(last->collapsed,x,width*sizeof(float),hipMemcpyDeviceToDevice,r.s);
            rms(x,w.bf("model.norm.weight",width),width,width,rows,r.s);
            if (last) r.copy(last->hidden,x,width*sizeof(float),hipMemcpyDeviceToDevice,r.s);
            Run last{r.pos+k-rows,rows,r.s,nullptr,{}};
            w.linear(last,"lm_head",x,logits.p,vocab,width);
            r.copy(result.data(),logits.p,result.size()*sizeof(float),hipMemcpyDeviceToHost,r.s);
        }
        sync(r.s);
        if (advance) {
            // Always join before the caller can cancel or release prompt.
            auto start = Clock::now();
            ticket->unique = pending.get();
            if (team) team->wait_us += elapsed(start);
            ticket->owner = this;
            ticket->start = r.pos+k;
        }
        cache.high_water = std::max(cache.high_water,int(history.size()));
        failed = false;
        if (profile) {
            std::cerr << "proj=" << projections/k << " swa=" << swa/k << " dsa=" << dsa/k
                      << " index=" << indexer/k << " ffn=" << ffn/k
                      << " io=" << (stats.wait_io_us-before.wait_io_us)/k << " us/tok ";
            projections = swa = dsa = indexer = ffn = 0;
        }
        if (profile || std::getenv("HY4_PP_TRACE")) {
            std::cerr << "pp @" << r.pos << " k=" << k << " pipe=" << overlap
                      << " sched=" << (stats.schedule_us-before.schedule_us)/k
                      << " cpu=" << (stats.cpu_us-before.cpu_us)/k
                      << " wait7=" << (stats.peer_us-before.peer_us)/k
                      << " merge=" << (stats.merge_us-before.merge_us)/k
                      << " ready=" << (stats.ready_us-before.ready_us)/k
                      << " moe=" << (stats.moe_us-before.moe_us)/k
                      << " total=" << elapsed(t0)/k << "us; panels="
                      << stats.cold-before.cold << " streamed=" << stats.streamed-before.streamed
                      << " prepared=" << stats.prepared_sites-before.prepared_sites
                      << " gate_groups=" << stats.gate_groups-before.gate_groups
                      << " gate_hits=" << stats.gate_hits-before.gate_hits
                      << " gate_bytes=" << stats.gate_bytes-before.gate_bytes
                      << " live_tiles=" << stats.live_tiles-before.live_tiles
                      << " saved_jobs=" << stats.saved_jobs-before.saved_jobs
                      << " hits=" << stats.hits[0]-before.hits[0] << "," << stats.hits[1]-before.hits[1]
                      << "," << stats.hits[2]-before.hits[2] << "\n";
        }
        return result;
    }
};

Engine::Engine(Weights w, Context& session, int b, int first, int end, Policy mode, bool audit, Stats& stats) {
    if (b<1 || b>2*device_rows || first<0 || end>layers || first>=end)
        throw std::invalid_argument("engine dimensions");
#ifndef HY4_TURBO_HIP
    if (b > device_rows) throw std::invalid_argument("large chunks need make -C engine/prefill turbo");
#endif
    DeviceGuard guard;
    p = std::make_unique<Impl>(w,session,b,first,end,mode,audit,stats);
}
Engine::~Engine() = default;
void Engine::rebind(const Model& model) { p->dispatch.rebind(model); }
vector<float> Engine::append(const vector<int>& ids, const float* in, float* out, int n, bool sweep, LastRow* last) {
    DeviceGuard guard;
    return p->append(ids,in,out,n,sweep,last);
}
} // namespace hy4::prefill
