#include "dfly.hpp"
#include "draft_mla.hpp"
// The LC definitions live in a shared header. Give this TU's instantiations
// their actual launch limits: the default 1024-thread group forces gfx906
// to cap each lane at 64 VGPR even for the five-parent beam.
namespace hy4::runtime::ops {
using H8 = _Float16 __attribute__((ext_vector_type(8)));
template<int M>
__global__ __launch_bounds__(128) void lc_gate(Linear, Linear, const H8*, const float*, BF*);
template<int M>
__global__ __launch_bounds__(128) void lc_down(Linear, const H8*, const float*, BF*, const BF*, int);
template<int B> struct BeamScratch;
template<int B>
__global__ __launch_bounds__(1) void prune(BeamScratch<B>*, DraftResult*, int);
}
#include "draft_lc.hpp"
#include <chrono>

namespace hy4::runtime {
namespace {
using namespace ops;
constexpr int mask = 120009, ff = 9216, dim = queries*width, rank = 128;
const std::string prefix = "model.dfly_layers.";

using Output = DraftResult;
using Views = std::array<mla::History,shared_layers.size()>;

__global__ void cast_hidden(const float* x, BF* y) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    y[i] = bf(x[i]);
}

__global__ void normalize(const BF* x, const BF* gamma, BF* out, int n, int stride) {
    x += blockIdx.x*stride;
    out += blockIdx.x*stride;
    float inv = inv_rms(x,n,1.e-5f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = bf(fp(x[i])*inv*fp(gamma[i]));
}

// BF16 boundaries between the two norms and the residual are part of
// the model. Retain the 12 values owned by each lane across both reductions.
__global__ void post_norm(BF* h, BF* x, const BF* proj, const BF* post) {
    int i = blockIdx.x*width+threadIdx.x;
    float a[width/256], sum = 0;
    #pragma unroll
    for (int j = 0; j < width/256; ++j) {
        a[j] = fp(x[i+j*256]);
        sum += a[j]*a[j];
    }
    float inv = __fdiv_rn(1.f,__fsqrt_rn(reduce(sum)/width+1.e-5f));
    sum = 0;
    #pragma unroll
    for (int j = 0; j < width/256; ++j) {
        float v = round_bf(a[j]*inv*fp(proj[threadIdx.x+j*256]));
        BF s = bf(fp(h[i+j*256])+v);
        h[i+j*256] = s;
        a[j] = fp(s);
        sum += a[j]*a[j];
    }
    inv = __fdiv_rn(1.f,__fsqrt_rn(reduce(sum)/width+1.e-5f));
    #pragma unroll
    for (int j = 0; j < width/256; ++j)
        x[i+j*256] = bf(a[j]*inv*fp(post[threadIdx.x+j*256]));
}

__global__ void add(BF* x, const BF* y) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    x[i] = bf(fp(x[i])+fp(y[i]));
}

__global__ void fuse(int anchor, const BF* embedding, const BF* f, const BF* gate0,
                     const BF* gate1, const BF* gate2, BF* hidden) {
    int i = blockIdx.x*blockDim.x+threadIdx.x, m = i/width, d = i%width;
    BF x = embedding[(m ? mask : anchor)*width+d];
    if (m < 3) {
        const BF* gate = m == 0 ? gate0 : m == 1 ? gate1 : gate2;
        x = bf(fp(x)+round_bf(fp(gate[d])*fp(f[d])));
    }
    hidden[i] = x;
}

__global__ void swiglu(BF* gate, const BF* up) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    float g = fp(gate[i]);
    gate[i] = bf(g*sigmoid(g)*fp(up[i]));
}

__global__ void previous_embed(const BF* embedding, const BF* gamma, BF* out,
                               int anchor, const Output* result, int slot) {
    int id = slot ? result->proposals.ids[slot-1] : anchor;
    const auto x = embedding + id*width;
    float inv = inv_rms(x,width,1.e-5f);
    for (int d = threadIdx.x; d < width; d += blockDim.x) out[d] = bf(fp(x[d])*inv*fp(gamma[d]));
}

__global__ void scale_low(BF* low, const BF* scale, int slot) {
    int i = threadIdx.x;
    low[i] = bf(fp(low[i])*fp(scale[slot]));
}

__global__ void confidence(const BF* h, const BF* low, const BF* w, const BF* bias,
                           Output* result, int slot, lc::Children* children) {
    low += blockIdx.x*rank;
    float sum = 0;
    for (int i = threadIdx.x; i < width+rank; i += blockDim.x)
        sum += fp(w[i])*fp(i < width ? h[i] : low[i-width]);
    float s = reduce(sum);
    if (!threadIdx.x) {
        float score = round_bf(s+fp(*bias));
        float p = sigmoid(score);
        if (!isfinite(score) || !isfinite(p)) atomicExch(&result->invalid,1);
        if (blockIdx.x+1 == gridDim.x) result->proposals.confidence[slot] = p;
        if (children && (!slot || blockIdx.x+1 < gridDim.x))
            children[blockIdx.x].confidence = p;
    }
}

// Keep the dependency chain on-device. Deterministic lowest-id tie break.
constexpr int tiles = 256;
__global__ void correct(BF* logits, const BF* delta, Output* result, int* indices) {
    int best = 0;
    float peak = -INFINITY;
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < vocab; i += blockDim.x*tiles) {
        float v = round_bf(fp(logits[i])+fp(delta[i]));
        if (!isfinite(v)) atomicExch(&result->invalid,1);
        logits[i] = bf(v);
        if (v > peak) { best = i; peak = v; }
    }
    float maximum = reduce<true>(peak);
    // If a slot is invalid, still use an in-bounds ID until the error is returned.
    float neg = reduce<true>(peak == maximum ? -float(best) : -float(vocab));
    if (!threadIdx.x) indices[blockIdx.x] = int(-neg);
}

__global__ void select_id(const BF* logits, const int* indices, Output* result, int slot) {
    int id = indices[threadIdx.x];
    float x = fp(logits[id]), peak = reduce<true>(x);
    float neg = reduce<true>(x == peak ? -float(id) : -float(vocab));
    if (!threadIdx.x) result->proposals.ids[slot] = neg == -float(vocab) ? 0 : int(-neg);
}

struct Decoder {
    const BF *input, *post, *q_norm, *kv_norm, *sink, *attn_norm, *kv_b;
    Linear q_a, q_b, kv_a, gate, o, ff_gate, up, down;

    void bind(Weights& w, int i) {
        auto p = prefix+std::to_string(i)+".";
        auto a = p+"self_attn.";
        input = w.bf(p+"input_layernorm.weight",width);
        post = w.bf(p+"post_attention_layernorm.weight",width);
        q_norm = w.bf(a+"q_a_layernorm.weight",1024);
        kv_norm = w.bf(a+"kv_a_layernorm.weight",512);
        sink = w.bf(a+"learnable_sink_param",32);
        attn_norm = w.bf(a+"post_proj_norm.weight",width);
        q_a = dense(w,a+"q_a_proj",1024,width);
        kv_a = dense(w,a+"kv_a_proj_with_mqa",kv_dim,width);
        kv_b = static_cast<const BF*>(dense(w,a+"kv_b_proj",14336,512).weight);
        q_b = fp8(w,a+"q_b_proj",mla::proj,1024);
        gate = fp8(w,a+"linear_gate",mla::proj,width);
        o = fp8(w,a+"o_proj",width,mla::proj);
        ff_gate = fp8(w,p+"mlp.gate_proj",ff,width);
        up = fp8(w,p+"mlp.up_proj",ff,width);
        down = fp8(w,p+"mlp.down_proj",width,ff);
    }
};

struct Correction {
    const BF *hn, *en, *scales, *w_conf, *bias;
    Linear gate, up, down, out;

    explicit Correction(Weights& w) {
        auto p = prefix+"logit_correction.";
        hn = w.bf(p+"hidden_norm.weight",width);
        en = w.bf(p+"embed_norm.weight",width);
        scales = w.bf(p+"slot_scale",queries);
        gate = int4_group(w,p+"gate_proj",width,2*width);
        up = int4_group(w,p+"up_proj",width,2*width);
        down = int4_group(w,p+"down_proj",rank,width);
        out = int4_group(w,p+"out_proj",vocab,rank);
        auto conf = dense(w,prefix+"confidence_head.proj",1,width+rank,true);
        w_conf = static_cast<const BF*>(conf.weight);
        bias = conf.bias;
    }
};

}  // namespace

struct DFly::Impl {
    const BF *embed, *enorm, *hnorm, *gate[3], *final_norm;
    Linear eh, head;
    Decoder layers[5];
    Correction lc;
    Activations act;
    int device, beam;
    mla::Scratch scratch;
    DeviceBuffer<BF> hidden{dim}, x{dim}, a{queries*ff}, b{queries*ff}, kv{queries*kv_dim};
    DeviceBuffer<BF> logits{queries*vocab}, delta{vocab};
    DeviceBuffer<float> qdq_buf{queries*ff+64};
    DeviceBuffer<int> best{tiles};
    DeviceBuffer<unsigned> winners{vocab/32};
    DeviceBuffer<Output> output{1};

    std::unique_ptr<DeviceBuffer<BF>> candidates;
    std::unique_ptr<DeviceBuffer<BeamScratch<2>>> two;
    std::unique_ptr<DeviceBuffer<BeamScratch<4>>> four;

    Impl(Weights& w, Activations mode, int size)
        : lc(w), act(mode), device(w.device()), beam(size) {
        if (beam != 1) {
            if ((beam != 2 && beam != 4) || act != Activations::dynamic_fp8)
                throw std::invalid_argument("expected LC beam 1 or W4A8 beam 2/4");
            candidates = std::make_unique<DeviceBuffer<BF>>(beam*vocab);
            if (beam == 2) two = std::make_unique<DeviceBuffer<BeamScratch<2>>>(1);
            else four = std::make_unique<DeviceBuffer<BeamScratch<4>>>(1);
        }
        hipDeviceProp_t props{};
        HY4_HIP(hipGetDeviceProperties(&props,device));
        if (std::string(props.gcnArchName).find(device ? "gfx906" : "gfx1201") != 0)
            throw std::invalid_argument("unexpected DFly architecture");
        embed = static_cast<const BF*>(dense(w,"model.embed_tokens",vocab,width).weight);
        auto p = prefix+"mtp_fusion.";
        enorm = w.bf(p+"enorm.weight",width);
        hnorm = w.bf(p+"hnorm.weight",width);
        eh = dense(w,p+"eh_proj",width,2*width);
        gate[0] = w.bf(p+"gate",width);
        gate[1] = w.bf(p+"gate1",width);
        gate[2] = w.bf(p+"gate2",width);
        for (int i = 0; i < 5; ++i) layers[i].bind(w,i);
        final_norm = w.bf(prefix+"final_norm.weight",width);
        head = fp8(w,prefix+"lm_head",vocab,width);
    }

    void decode(Quant q, const Decoder& l, mla::History history, int pos, Marker mark) {
        auto s = q.stream;
        normalize<<<queries,256,0,s>>>(hidden.ptr,l.input,x.ptr,width,width);
        if (q.native && q.buf) {
            mm16<8><<<(l.q_a.n+l.kv_a.n)/16,256,0,s>>>(l.q_a,l.kv_a,x.ptr,a.ptr,kv.ptr);
        } else {
            tile_mm<1,true><<<l.q_a.n/4,128,0,s>>>(l.q_a,x.ptr,a.ptr,nullptr);
            tile_mm<1,true><<<l.kv_a.n/4,128,0,s>>>(l.kv_a,x.ptr,kv.ptr,nullptr);
        }
        normalize<<<queries,256,0,s>>>(a.ptr,l.q_norm,a.ptr,1024,1024);
        q.draft(l.q_b,a.ptr,b.ptr);
        normalize<<<queries,256,0,s>>>(kv.ptr,l.kv_norm,kv.ptr,512,kv_dim);
        q.draft(l.gate,x.ptr,a.ptr);
        if (mark) mark("QKV+gate",s);
        scratch.attend(s,history,pos,b.ptr,kv.ptr,l.kv_b,l.sink,a.ptr,&output.ptr->invalid,mark);
        if (mark) mark("values",s);
        q.draft(l.o,a.ptr,x.ptr);
        post_norm<<<queries,256,0,s>>>(hidden.ptr,x.ptr,l.attn_norm,l.post);
        if (mark) mark("O+norm",s);
        q.draft(l.ff_gate,x.ptr,a.ptr);
        q.draft(l.up,x.ptr,b.ptr,false,true);
        swiglu<<<queries*ff/256,256,0,s>>>(a.ptr,b.ptr);
        q.draft(l.down,a.ptr,x.ptr);
        add<<<dim/256,256,0,s>>>(hidden.ptr,x.ptr);
        if (mark) mark("FFN",s);
    }

    // One anchor at slot zero. Later slots preserve one unpruned greedy
    // control beside B search parents, all in the SAME weight pass.
    template<int B, int M>
    void correction(Quant q, int anchor, int i, BeamScratch<B>* work, Marker mark) {
        static_assert(M == 1 || M == B+1);
        static_assert(M*width+M <= queries*ff && M*rank <= dim);
        auto s = q.stream;
        auto vec = reinterpret_cast<H8*>(q.buf);
        auto packed = reinterpret_cast<_Float16*>(q.buf);
        auto scale = q.buf+M*width;
        auto invalid = &output.ptr->invalid;
        auto base = logits.ptr+i*vocab;
        auto branches = M == 1 ? nullptr : candidates->ptr;
        auto parents = M == 1 ? nullptr : work->paths[1-i%2];
        pack_lc<<<M,256,0,s>>>(b.ptr+i*width,embed,lc.en,anchor,output.ptr,i,packed,scale,parents);
        lc_gate<M><<<width/4,128,0,s>>>(lc.gate,lc.up,vec,scale,a.ptr);
        if (mark) mark("LC_gate",s);
        pack_mid<width,512><<<M,512,0,s>>>(a.ptr,packed,scale,invalid);
        lc_down<M><<<rank,128,0,s>>>(lc.down,vec,scale,x.ptr,lc.scales,i);
        if (mark) mark("LC_down",s);
        pack_mid<rank,128><<<M,128,0,s>>>(x.ptr,packed,scale,invalid);
        lc_out<M><<<vocab/32,128,0,s>>>(lc.out,vec,scale,base,winners.ptr,invalid,branches);
        confidence<<<M,256,0,s>>>(hidden.ptr+i*width,x.ptr,lc.w_conf,lc.bias,output.ptr,i,
                                  work ? work->row : nullptr);
        best_id<<<1,256,0,s>>>(winners.ptr,output.ptr,i);
        if constexpr (B > 1) {
            constexpr int n = M == 1 ? 1 : B;
            shortlist<B><<<dim3(lc_tiles,n),256,0,s>>>(branches ? branches : base,work);
            normalize_candidates<B><<<n,128,0,s>>>(work,invalid);
            prune<B><<<1,1,0,s>>>(work,output.ptr,i);
        }
    }

    void run(int anchor, const BF* target, const float* fp32, const Views& views,
             hipStream_t s, int pos, Marker mark) {
        int current;
        HY4_HIP(hipGetDevice(&current));
        if (anchor < 0 || anchor >= vocab || (!target && !fp32) || current != device ||
            pos < 0 || pos > 1048576-queries)
            throw std::invalid_argument("draft input");
        if (fp32) {
            // Reuse dead input space: fuse overwrites it only after hnorm.
            cast_hidden<<<width/256,256,0,s>>>(fp32,hidden.ptr);
            target = hidden.ptr;
        }
        Quant q{s,act == Activations::dynamic_fp8 ? qdq_buf.ptr : nullptr,device == 0,scratch.partial.ptr,&output.ptr->invalid};
        HY4_HIP(hipMemsetAsync(output.ptr,0,sizeof(Output),s));
        normalize<<<1,256,0,s>>>(embed+anchor*width,enorm,x.ptr,width,width);
        normalize<<<1,256,0,s>>>(target,hnorm,x.ptr+width,width,width);
        fusion_mm<<<width/4,128,0,s>>>(eh,x.ptr,a.ptr);
        fuse<<<dim/256,256,0,s>>>(anchor,embed,a.ptr,gate[0],gate[1],gate[2],hidden.ptr);
        if (mark) mark("fusion",s);
        for (int i = 0; i < 5; ++i)
            decode(q,layers[i],views[i],pos,mark);
        normalize<<<queries,256,0,s>>>(hidden.ptr,final_norm,hidden.ptr,width,width);
        q.draft(head,hidden.ptr,logits.ptr,true);
        if (mark) mark("head",s);
        if (q.buf) normalize<<<queries,256,0,s>>>(hidden.ptr,lc.hn,b.ptr,width,width);
        for (int i = 0; i < queries; ++i) {
            auto* h = hidden.ptr+i*width;
            if (q.buf) {
                if (beam == 1) correction<1,1>(q,anchor,i,nullptr,mark);
                else if (beam == 2) {
                    if (!i) correction<2,1>(q,anchor,i,two->ptr,mark);
                    else correction<2,3>(q,anchor,i,two->ptr,mark);
                } else {
                    if (!i) correction<4,1>(q,anchor,i,four->ptr,mark);
                    else correction<4,5>(q,anchor,i,four->ptr,mark);
                }
            } else {
                normalize<<<1,256,0,s>>>(h,lc.hn,x.ptr,width,width);
                previous_embed<<<1,256,0,s>>>(embed,lc.en,x.ptr+width,anchor,output.ptr,i);
                q.lc_bf16(lc.gate,x.ptr,a.ptr);
                q.lc_bf16(lc.up,x.ptr,b.ptr);
                swiglu<<<width/256,256,0,s>>>(a.ptr,b.ptr);
                q.lc_bf16(lc.down,a.ptr,x.ptr);
                scale_low<<<1,rank,0,s>>>(x.ptr,lc.scales,i);
                q.lc_bf16(lc.out,x.ptr,delta.ptr);
                confidence<<<1,256,0,s>>>(h,x.ptr,lc.w_conf,lc.bias,output.ptr,i,nullptr);
                correct<<<tiles,256,0,s>>>(logits.ptr+i*vocab,delta.ptr,output.ptr,best.ptr);
                select_id<<<1,tiles,0,s>>>(logits.ptr+i*vocab,best.ptr,output.ptr,i);
            }
            if (mark) mark("LC_out",s);
        }
        HY4_HIP(hipGetLastError());
    }

    Proposal collect(hipStream_t s) {
        Output result;
        HY4_HIP(hipMemcpyAsync(&result,output.ptr,sizeof result,hipMemcpyDeviceToHost,s));
        HY4_HIP(hipStreamSynchronize(s));
        if (result.invalid) throw std::runtime_error("invalid target index or nonfinite draft");
        return result.proposals;
    }
};

DFly::DFly(Weights& w, Activations act, int beam) : impl_(std::make_unique<Impl>(w,act,beam)) {}
DFly::~DFly() = default;
Proposal DFly::propose(int anchor, const BF* target, const Cache& cache, hipStream_t s, int pos, Marker mark) {
    enqueue(anchor,target,cache,s,pos,mark);
    return collect(s);
}
const DraftResult* DFly::enqueue(int anchor, const BF* target, const Cache& cache,
                                 hipStream_t s, int pos, Marker mark) {
    if (cache.device() != impl_->device || cache.active())
        throw std::invalid_argument("draft cache");
    Views views;
    for (size_t i = 0; i < views.size(); ++i) {
        auto v = cache.view(shared_layers[i]);
        views[i] = {{v.kv,KVFormat::bf16,v.capacity},v.selected,v.end};
    }
    impl_->run(anchor,target,nullptr,views,s,pos == -1 ? cache.size() : pos,mark);
    return impl_->output.ptr;
}
Proposal DFly::propose(int anchor, const TargetPrefix& p, hipStream_t s, double* readback_us) {
    if (impl_->device != p.device) throw std::invalid_argument("nonlocal target taps");
    p.validate();
    Views views;
    for (size_t i = 0; i < views.size(); ++i)
        views[i] = {p.kv[i],p.selected[i],p.length};
    impl_->run(anchor,nullptr,p.hidden,views,s,p.length+p.rope_delta,nullptr);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto result = collect(s);
    if (readback_us)
        *readback_us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    return result;
}
Proposal DFly::collect(hipStream_t s) {
    return impl_->collect(s);
}
const BF* DFly::normalized_hidden() const { return impl_->hidden.ptr; }
const BF* DFly::logits() const { return impl_->logits.ptr; }

}  // namespace hy4::runtime
