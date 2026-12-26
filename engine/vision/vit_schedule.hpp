#pragma once
#include "vit_hip.hpp"
#include <cstring>
#include <initializer_list>

namespace hy4::vision {
using BF = const uint16_t*;
struct Affine { BF weight, bias; };

struct Bank {
    const Request& request;
    uint16_t* host;
    BF device;
    size_t capacity, used = 0;

    BF tensor(const std::string& name, std::initializer_list<int> shape) {
        size_t count = 1;
        for (int axis : shape) count *= axis;
        if ((used + count)*2 > capacity) throw std::logic_error("ViT bank overflow");
        if (request.read(request.context, ("vit."+name).c_str(), shape.begin(),
                         int(shape.size()), host+used))
            throw std::runtime_error("failed BF16 read: vit."+name);
        auto p = device+used;
        used += count;
        return p;
    }
    Affine affine(const std::string& name, std::initializer_list<int> shape) {
        return {tensor(name+".weight",shape), tensor(name+".bias",{*shape.begin()})};
    }
};

inline void check(const Request& r) {
    if (!r.grid.valid() || r.grid.bytes() > limit || !r.read || !r.patches || !r.features)
        throw std::invalid_argument("invalid ViT input");
    for (auto p : r.trace)
        if (p && r.grid.n() > 1024) throw std::invalid_argument("ViT trace too large");
}

// One schedule for device execution and the offline host replay. 'done' is
// recorded after the last consumer, never just after the upload.
template<class Ops>
void run(Ops& op, const Request& r, unsigned char* arena, uint16_t* pinned) {
    Grid grid = r.grid;
    int n = grid.n(), step = grid.batch();
    auto x = reinterpret_cast<float*>(arena+even+odd);
    auto k = x+n*dim, v = k+grid.kv_rows()*dim, a = v+grid.kv_rows()*dim, b = a+step*dim;

    auto acquire = [&](int slot) {
        op.acquire(slot);
        size_t offset = slot ? even : 0;
        return Bank{r,pinned+offset/2,reinterpret_cast<BF>(arena+offset),slot ? odd : even};
    };
    auto trace = [&](int j) {
        if (r.trace[j]) op.download(r.trace[j],x,n*dim);
    };

    auto emb = acquire(0);
    auto conv = emb.affine("embeddings.patch_embedding",{dim,3,16,16});
    auto pos = emb.tensor("embeddings.position_embedding.weight",{16385,dim});
    op.upload(0,emb);
    op.input(k,r.patches,n*patch);
    op.linear(k,conv,x,n,patch,dim);
    op.position(x,pos,grid);
    trace(0);
    op.done(0);

    for (int layer = 0; layer < layers; ++layer) {
        int slot = (layer+1)%2;
        auto bank = acquire(slot);
        std::string p = "layers."+std::to_string(layer)+".";
        auto ln = bank.affine(p+"input_layernorm",{dim});
        auto q = bank.affine(p+"self_attn.q_proj",{dim,dim});
        auto key = bank.affine(p+"self_attn.k_proj",{dim,dim});
        auto val = bank.affine(p+"self_attn.v_proj",{dim,dim});
        auto o = bank.affine(p+"self_attn.o_proj",{dim,dim});
        auto post = bank.affine(p+"post_attention_layernorm",{dim});
        auto up = bank.affine(p+"mlp.dense_h_to_4h",{mlp,dim});
        auto down = bank.affine(p+"mlp.dense_4h_to_h",{dim,mlp});
        op.upload(slot,bank);

        // K/V must see the unmodified residual of *every* row. Once they
        // have been produced, queries and both residual adds are row-local.
        // Finish K/V with tile zero. keys() only reads a, so Q can
        // reuse that normalization without another kernel or extra storage.
        for (int i = (n-1)/step*step; i >= 0; i -= step) {
            int m = std::min(n-i,step);
            op.norm(x+i*dim,ln,a,m);
            op.keys(a,key,val,k,v,b,i,m,n);
        }
        for (int i = 0; i < n; i += step) {
            int m = std::min(n-i,step);
            auto rows = x+i*dim;
            if (i) op.norm(rows,ln,a,m);
            op.linear(a,q,b,m,dim,dim);
            op.attention(b,k,v,a,m,n);
            op.linear(a,o,rows,m,dim,dim,true);
            op.norm(rows,post,a,m);
            op.linear(a,up,b,m,dim,mlp,false,true);
            op.linear(b,down,rows,m,mlp,dim,true);
        }
        if (layer == 0 || layer == layers-1) trace(layer ? 2 : 1);
        op.done(slot);
    }

    auto first = acquire(0);
    auto scale = first.tensor("perceive.norm.weight",{dim});
    auto merge = first.affine("perceive.proj.0",{merged,dim,2,2});
    op.upload(0,first);
    // Four adjacent patches are interleaved by channel to match OIHW.
    // Each merged tensor has exactly n*dim elements: reuse K and V.
    op.norm(x,{scale,nullptr},x,n);
    op.gather(x,k,grid);
    op.linear(k,merge,v,n/4,merged,merged,false,true);
    op.done(0);

    auto second = acquire(1);
    auto project = second.affine("perceive.proj.2",{out,merged,1,1});
    size_t offset = second.used;
    second.tensor("perceive.image_newline",{out});
    op.upload(1,second);
    op.linear(v,project,k,n/4,merged,out);
    op.download(r.features,k,n/4*out);
    op.done(1);
    op.finish();

    // Insert from the end so even a tall, narrow image needs no extra arena.
    float newline[out];
    for (int j = 0; j < out; ++j) {
        uint32_t bits = uint32_t(second.host[offset+j]) << 16;
        std::memcpy(newline+j,&bits,4);
    }
    int cols = grid.w/2;
    for (int row = grid.h/2-1; row >= 0; --row) {
        auto dst = r.features+row*(cols+1)*out;
        std::memmove(dst,r.features+row*cols*out,cols*out*sizeof(float));
        std::memcpy(dst+cols*out,newline,sizeof newline);
    }
}
} // namespace hy4::vision
