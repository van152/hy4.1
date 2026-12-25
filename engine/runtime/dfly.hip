#include "dfly.hpp"
#include "draft_mla.hpp"
#include <chrono>

namespace hy4::runtime {
namespace {
using namespace ops;
constexpr int mask = 120009, ff = 9216, dim = queries*width, rank = 128;
const std::string prefix = "model.dfly_layers.";

using Views = std::array<mla::History,shared_layers.size()>;

__global__ void cast_hidden(const float* x, BF* y) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    y[i] = bf(x[i]);
}

struct Output {
    Proposal proposals;
    int invalid;
};

__global__ void normalize(const BF* x, const BF* gamma, BF* out, int n, int stride) {
    x += blockIdx.x*stride;
    out += blockIdx.x*stride;
    float inv = inv_rms(x,n,1.e-5f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = bf(fp(x[i])*inv*fp(gamma[i]));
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
                           Output* result, int slot) {
    float sum = 0;
    for (int i = threadIdx.x; i < width+rank; i += blockDim.x)
        sum += fp(w[i])*fp(i < width ? h[i] : low[i-width]);
    float s = reduce(sum);
    if (!threadIdx.x) result->proposals.confidence[slot] = sigmoid(round_bf(s+fp(*bias)));
}

// Keep the dependency chain on-device. Deterministic lowest-id tie break.
__global__ void correct(BF* logits, const BF* delta, Output* result, int slot) {
    int best = 0;
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = round_bf(fp(logits[i])+fp(delta[i]));
        if (!isfinite(v)) atomicExch(&result->invalid,1);
        logits[i] = bf(v);
        if (v > peak) { best = i; peak = v; }
    }
    float maximum = reduce<true>(peak);
    // If a slot is invalid, still use an in-bounds ID until the error is returned.
    float neg = reduce<true>(peak == maximum ? -float(best) : -float(vocab));
    if (!threadIdx.x) result->proposals.ids[slot] = int(-neg);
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
    mla::Scratch scratch;
    DeviceBuffer<BF> hidden{dim}, x{dim}, a{queries*ff}, b{queries*ff}, kv{queries*kv_dim};
    DeviceBuffer<BF> logits{queries*vocab}, delta{vocab};
    DeviceBuffer<float> qdq_buf{queries*ff};
    DeviceBuffer<Output> output{1};
    DeviceBuffer<BF> collapsed{width};

    Impl(Weights& w, Activations mode) : lc(w), act(mode) {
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

    void decode(Quant q, const Decoder& l, mla::History history, int pos) {
        auto s = q.stream;
        normalize<<<queries,256,0,s>>>(hidden.ptr,l.input,x.ptr,width,width);
        project(s,l.q_a,x.ptr,a.ptr,queries);
        normalize<<<queries,256,0,s>>>(a.ptr,l.q_norm,a.ptr,1024,1024);
        q.draft(l.q_b,a.ptr,b.ptr);
        project(s,l.kv_a,x.ptr,kv.ptr,queries);
        normalize<<<queries,256,0,s>>>(kv.ptr,l.kv_norm,kv.ptr,512,kv_dim);
        q.draft(l.gate,x.ptr,a.ptr);
        scratch.attend(s,history,pos,b.ptr,kv.ptr,l.kv_b,l.sink,a.ptr,&output.ptr->invalid);
        q.draft(l.o,a.ptr,x.ptr);
        normalize<<<queries,256,0,s>>>(x.ptr,l.attn_norm,x.ptr,width,width);
        add<<<dim/256,256,0,s>>>(hidden.ptr,x.ptr);
        normalize<<<queries,256,0,s>>>(hidden.ptr,l.post,x.ptr,width,width);
        q.draft(l.ff_gate,x.ptr,a.ptr);
        q.draft(l.up,x.ptr,b.ptr);
        swiglu<<<queries*ff/256,256,0,s>>>(a.ptr,b.ptr);
        q.draft(l.down,a.ptr,x.ptr);
        add<<<dim/256,256,0,s>>>(hidden.ptr,x.ptr);
    }

    Proposal run(int anchor, const BF* target, const Views& views, hipStream_t s, int pos,
                 double* readback_us = nullptr) {
        if (anchor < 0 || anchor >= vocab || !target || pos < 0 || pos > 1048576-queries)
            throw std::invalid_argument("draft input");
        Quant q{s,act == Activations::dynamic_fp8 ? qdq_buf.ptr : nullptr};
        HY4_HIP(hipMemsetAsync(output.ptr,0,sizeof(Output),s));
        normalize<<<1,256,0,s>>>(embed+anchor*width,enorm,x.ptr,width,width);
        normalize<<<1,256,0,s>>>(target,hnorm,x.ptr+width,width,width);
        project(s,eh,x.ptr,a.ptr,1);
        fuse<<<dim/256,256,0,s>>>(anchor,embed,a.ptr,gate[0],gate[1],gate[2],hidden.ptr);
        for (int i = 0; i < 5; ++i)
            decode(q,layers[i],views[i],pos);
        normalize<<<queries,256,0,s>>>(hidden.ptr,final_norm,hidden.ptr,width,width);
        q.draft(head,hidden.ptr,logits.ptr,true);
        for (int i = 0; i < queries; ++i) {
            auto* h = hidden.ptr+i*width;
            normalize<<<1,256,0,s>>>(h,lc.hn,x.ptr,width,width);
            previous_embed<<<1,256,0,s>>>(embed,lc.en,x.ptr+width,anchor,output.ptr,i);
            q.lc(lc.gate,x.ptr,a.ptr);
            q.lc(lc.up,x.ptr,b.ptr);
            swiglu<<<width/256,256,0,s>>>(a.ptr,b.ptr);
            q.lc(lc.down,a.ptr,x.ptr);
            scale_low<<<1,rank,0,s>>>(x.ptr,lc.scales,i);
            q.lc(lc.out,x.ptr,delta.ptr);
            confidence<<<1,256,0,s>>>(h,x.ptr,lc.w_conf,lc.bias,output.ptr,i);
            correct<<<1,512,0,s>>>(logits.ptr+i*vocab,delta.ptr,output.ptr,i);
        }
        HY4_HIP(hipGetLastError());
        Output result;
        auto started = std::chrono::steady_clock::now();
        HY4_HIP(hipMemcpyAsync(&result,output.ptr,sizeof result,hipMemcpyDeviceToHost,s));
        HY4_HIP(hipStreamSynchronize(s));
        if (readback_us) *readback_us = std::chrono::duration<double,std::micro>(
            std::chrono::steady_clock::now()-started).count();
        if (result.invalid) throw std::runtime_error("invalid target index or nonfinite draft");
        return result.proposals;
    }
};

DFly::DFly(Weights& w, Activations act) : impl_(std::make_unique<Impl>(w,act)) {}
DFly::~DFly() = default;
Proposal DFly::propose(int anchor, const BF* target, const Cache& cache, hipStream_t s, int pos) {
    if (cache.device() != 0 || cache.active()) throw std::invalid_argument("draft cache");
    Views views{};
    for (size_t i = 0; i < views.size(); ++i) {
        auto v = cache.view(shared_layers[i]);
        views[i] = {v.kv,nullptr,v.selected,v.end};
    }
    return impl_->run(anchor,target,views,s,pos == -1 ? cache.size() : pos);
}
Proposal DFly::propose(int anchor, const TargetPrefix& p, hipStream_t s, double* readback_us) {
    if (!p.collapsed || p.length < 1 || p.length > 1048576-queries ||
        anchor < 0 || anchor >= vocab) throw std::invalid_argument("draft prefix");
    Views views{};
    for (size_t i = 0; i < views.size(); ++i) {
        if (!p.kv[i] || (p.length > topk && !p.selected[i]))
            throw std::invalid_argument("missing target tap");
        views[i] = {nullptr,p.kv[i],p.selected[i],p.length};
    }
    cast_hidden<<<width/256,256,0,s>>>(p.collapsed,impl_->collapsed.ptr);
    return impl_->run(anchor,impl_->collapsed.ptr,views,s,p.length,readback_us);
}
const BF* DFly::normalized_hidden() const { return impl_->hidden.ptr; }
const BF* DFly::logits() const { return impl_->logits.ptr; }

}  // namespace hy4::runtime
