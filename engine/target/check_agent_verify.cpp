// Bitwise checks for the fused Agent verifier; no checkpoint or server.
#include "runtime.hpp"
#include "../prefill/turbo.hpp"
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <random>
#include <type_traits>

using namespace hy4;
using namespace hy4::target;

namespace {
std::mt19937 rng(929);
constexpr int K = max_batch;
template<class T> void fill(Buffer<T>& dst, int n) {
    vector<T> h(n);
    for (auto& v : h) {
        float f = (int(rng()%2049)-1024)/1024.f;
        if constexpr (std::is_same_v<T,float>) v = f;
        else if constexpr (std::is_same_v<T,uint16_t>) v = kv_bf(f);
        else v = (rng()&128)|(rng()%100);
    }
    upload(dst.p,h.data(),n*sizeof(T));
}

// Keep all observed addresses in a single buffer, including poisoned tails.
struct Check {
    vector<float> value;
    void read(const float* p, int n) {
        size_t first = value.size();
        value.resize(first+n);
        download(value.data()+first,p,n*sizeof(float));
    }
    void compare(const Check& ref, const char* name) const {
        if (value.size() != ref.value.size() ||
            std::memcmp(value.data(),ref.value.data(),value.size()*sizeof(float)))
            throw std::runtime_error(name);
    }
};

void check_hc(Stream s) {
    constexpr int n = K*width, f = 8*4*width;
    Floats weights(f+10), orig(n*4), branch(n), extra(n), post(4*K), ini(4*K);
    Floats streams(n*4), scratch(9*32*K), mixed(n), tmp(n);
    Buffer<uint16_t> gamma(2*width);
    fill(weights,f+10); fill(orig,n*4); fill(branch,n); fill(extra,n); fill(ini,4*K);
    fill(gamma,2*width);
    HC hc{weights.p,weights.p+f,weights.p+f+8,streams.p,scratch.p,post.p,mixed.p};
    for (int k = 1; k <= K; ++k) for (auto residual : {extra.p,static_cast<float*>(nullptr)}) {
        enum Mode { separate, normalized, bridged };
        auto run = [&](Mode mode) {
            HY4_HIP(hipMemcpyAsync(streams.p,orig.p,4*n*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemcpyAsync(post.p,ini.p,4*K*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemsetAsync(mixed.p,255,n*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(scratch.p,255,9*32*K*sizeof(float),s));
            if (mode == bridged) {
                hc_bridge(hc,branch.p,residual,gamma.p,streams.p,hc.fn,k,s);
                hc_finish_norm(hc,gamma.p+width,k,s);
            } else if (mode == normalized) {
                hc_post_norm(hc,branch.p,residual,gamma.p,streams.p,k,s);
                hc_pre_norm(hc,gamma.p+width,k,s);
            } else {
                HY4_HIP(hipMemcpyAsync(tmp.p,branch.p,n*sizeof(float),hipMemcpyDeviceToDevice,s));
                rms(tmp.p,gamma.p,width,width,k,s,1.e-5f,residual);
                hc_post(hc,tmp.p,streams.p,k,s);
                hc_pre(hc,k,s);
                rms(mixed.p,gamma.p+width,width,width,k,s);
            }
            sync(s);
            Check c; c.read(streams.p,4*n); c.read(post.p,4*K); c.read(mixed.p,n);
            c.read(scratch.p,9*32*K);
            return c;
        };
        auto ref = run(separate);
        run(normalized).compare(ref,"normalized HC");
        run(bridged).compare(ref,"in-place HC bridge");
    }
}

void check_shared(Stream s) {
    constexpr int panel = width*dim, span = K*dim+64;
    Buffer<uint16_t> weights(2*panel);
    Floats x(K*width), y(span), up(K*dim);
    fill(weights,2*panel); fill(x,K*width);
    for (int k = 1; k <= K; ++k) {
        auto run = [&](bool fused) {
            HY4_HIP(hipMemsetAsync(y.p,255,span*sizeof(float),s));
            if (fused) bf_shared(weights.p,weights.p+panel,x.p,y.p,k,s);
            else {
                bf_pair(weights.p,weights.p+panel,x.p,y.p,up.p,dim,dim,k,s);
                swiglu(y.p,up.p,k*dim,s);
            }
            sync(s);
            Check c; c.read(y.p,span);
            return c;
        };
        auto ref = run(false);
        run(true).compare(ref,"shared activation");
    }
}

void check_pair(Stream s) {
    constexpr int N = 16384, cols = 3072, rows = 16, pos = 13;
    Buffer<uint8_t> raw(N*cols), packed(N*24*fp6_bytes);
    Buffer<uint16_t> scales(24*(N/128)), gamma(1536), ring(rows*576);
    Floats x(K*cols), init(K*1600), qa(K*1024), kv(K*576), q(N*K), gate(N*K);
    Floats rot((rows+K)*64), scratch(32*520+3*N*K);
    Buffer<int> position(1);
    upload(position.p,&pos,sizeof(int));
    fill(raw,N*cols); fill(scales,24*(N/128)); fill(gamma,1536);
    fill(rot,(rows+K)*64); fill(init,K*1600); fill(x,K*cols);
    pack_fp6(raw.p,packed.p,cols,0,N*cols,s);
    sync(s);
    for (int size : {8192,N}) for (int k = 1; k <= K; ++k) {
        Linear query{raw.p,scales.p,size,1024};
        FP6Linear g{packed.p,scales.p,size,cols};
        auto run = [&](bool fast) {
            HY4_HIP(hipMemcpyAsync(qa.p,init.p,K*1024*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemcpyAsync(kv.p,init.p+K*1024,K*576*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemsetAsync(q.p,255,N*K*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(gate.p,255,N*K*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(ring.p,255,rows*576*2,s));
            if (fast) {
                VerifyPair job{query,g,qa.p,kv.p,gamma.p,gamma.p+1024,x.p,q.p,gate.p,scratch.p,
                               size == N ? ring.p : nullptr,rows,rot.p,position.p};
                verify_pair(job,k,s);
            } else {
                rms(qa.p,gamma.p,1024,1024,k,s);
                verify_fp8(query,qa.p,q.p,scratch.p,k,s);
                rms(kv.p,gamma.p+1024,512,576,k,s);
                if (size == N) swa_rope(q.p,kv.p,ring.p,KVFormat::bf16,rows,rot.p,position.p,k,s);
                fp6_linear(g,x.p,gate.p,scratch.p,k,s);
            }
            sync(s);
            Check c;
            c.read(qa.p,K*1024); c.read(kv.p,K*576); c.read(q.p,N*K); c.read(gate.p,N*K);
            c.read(reinterpret_cast<const float*>(ring.p),rows*288);
            return c;
        };
        auto ref = run(false);
        run(true).compare(ref,"paired query and gate");
    }
}

static void check_memory(Stream s) {
    constexpr int panel = width*dim, n = K*width;
    Buffer<uint16_t> weights(5*panel), bias(18*width);
    Floats features(K*dim), init(n*4), value(n), keys(n*4), streams(n*4);
    fill(weights,5*panel); fill(bias,18*width);
    fill(features,K*dim); fill(init,n*4);
    MemoryPacket p{};
    p.x = features.p; p.value = value.p; p.keys = keys.p; p.streams = streams.p;
    for (int i = 0; i < 5; ++i) {
        p.mat[i] = {weights.p+i*panel,bias.p+i*width,bias.p+(i+5)*width};
        if (i) {
            p.q_norm[i-1] = bias.p+(i+9)*width;
            p.scale[i-1] = bias.p+(i+13)*width;
        }
    }
    for (int k = 1; k <= K; ++k) {
        auto run = [&](bool fast) {
            HY4_HIP(hipMemcpyAsync(streams.p,init.p,4*n*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemsetAsync(keys.p,255,4*n*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(value.p,255,n*sizeof(float),s));
            if (fast) project_memory(p,k,s);
            else for (int j = 0; j < 5; ++j) {
                const auto& w = p.mat[j];
                auto out = j ? keys.p+(j-1)*k*width : value.p;
                bf_linear(w.w,features.p,out,width,dim,k,s,w.bias);
                rms(out,w.norm,width,width,k,s,FLT_EPSILON);
                if (j) inject(streams.p,nullptr,out,value.p,p.q_norm[j-1],p.scale[j-1],j-1,k,s,0,0);
            }
            sync(s);
            Check c; c.read(keys.p,4*n); c.read(value.p,n); c.read(streams.p,4*n);
            return c;
        };
        auto ref = run(false);
        run(true).compare(ref,"Engram branches");
    }
}

void check_sparse(Stream s) {
    constexpr int cap = 12, live = K*32*256, slots = (K+3)*128;
    Floats q(live), kv(K*576), init(live+K*576), angles(K*64);
    Floats raw(cap*128), recent(cap*128), keys(slots), factors(K*16), iq(K*2048);
    Floats qa(K*1024), mix(K*width);
    Buffer<Q8Row> cache(K);
    Buffer<uint16_t> qw(2048*1024), tw(128*width), hw(16*width), nw(128);
    fill(init,live+K*576); fill(angles,K*64); fill(qa,K*1024); fill(mix,K*width);
    fill(raw,cap*128); fill(qw,2048*1024); fill(tw,128*width); fill(hw,16*width); fill(nw,128);
    // Always include a zero Q8 block, beside nonzero scales and rotary data.
    HY4_HIP(hipMemsetAsync(init.p+live,0,32*sizeof(float),s));
    for (int pos = 6000; pos < 6000+cap; ++pos) for (int k = 1; k <= K; ++k) {
        int carry = pos%4;
        auto run = [&](bool fast) {
            HY4_HIP(hipMemcpyAsync(q.p,init.p,live*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemcpyAsync(kv.p,init.p+live,K*576*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemcpyAsync(recent.p,raw.p,cap*128*sizeof(float),hipMemcpyDeviceToDevice,s));
            HY4_HIP(hipMemsetAsync(cache.p,255,K*sizeof(Q8Row),s));
            HY4_HIP(hipMemsetAsync(keys.p,255,slots*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(iq.p,255,K*2048*sizeof(float),s));
            HY4_HIP(hipMemsetAsync(factors.p,255,K*16*sizeof(float),s));
            if (fast) {
                dsa_store(q.p,kv.p,cache.p,angles.p,k,s);
                project_index({qw.p,tw.p,hw.p,nw.p,qa.p,mix.p,angles.p,iq.p,keys.p,
                               factors.p,recent.p,pos,cap},k,s);
            } else {
                rotate(q.p,256,32,angles.p,k,s);
                rotate(kv.p,576,1,angles.p,k,s);
                store_kv(cache.p,KVFormat::q8_0_v1,K,0,kv.p,k,s);
                if (carry) HY4_HIP(hipMemcpyAsync(keys.p,recent.p+((pos-carry)%cap)*128,
                                  carry*128*sizeof(float),hipMemcpyDeviceToDevice,s));
                auto next = keys.p+carry*128;
                bf_linear(tw.p,mix.p,next,128,width,k,s);
                rms(next,nw.p,128,128,k,s);
                for (int i = 0; i < k; ++i)
                    HY4_HIP(hipMemcpyAsync(recent.p+((pos+i)%cap)*128,next+i*128,
                                           128*sizeof(float),hipMemcpyDeviceToDevice,s));
                bf_linear(qw.p,qa.p,iq.p,2048,1024,k,s);
                rotate(iq.p,128,16,angles.p,k,s);
                bf_linear(hw.p,mix.p,factors.p,16,width,k,s);
            }
            sync(s);
            Check c; c.read(q.p,live); c.read(kv.p,K*576); c.read(keys.p,slots);
            c.read(iq.p,K*2048); c.read(factors.p,K*16); c.read(recent.p,cap*128);
            c.read(reinterpret_cast<const float*>(cache.p),K*sizeof(Q8Row)/sizeof(float));
            return c;
        };
        auto ref = run(false);
        run(true).compare(ref,"sparse cache and index");
    }
}

// Include exact register tails, one-token decode, the full shared MLP
// versus four previous subtiles, both FP6 directions and a masked guard.
int check_bulk(Stream s) {
    constexpr int max_n = 16384, guard = 64, live = 2048*width;
    Floats input(live), result(live+guard), scratch(live/4+live/128);
    Buffer<uint16_t> weight(width*width), bias(width);
    fill(input,live); fill(weight,width*width); fill(bias,width);
    int tests = 0;
    auto compare = [&](int count, auto launch) {
        if (count > live) throw std::logic_error("bulk fixture size");
        auto run = [&](bool fast) {
            HY4_HIP(hipMemsetAsync(result.p,255,(count+guard)*sizeof(float),s));
            launch(fast);
            sync(s);
            Check c;
            c.read(result.p,count+guard);
            for (int i = 0; i < count; ++i)
                if (!std::isfinite(c.value[i])) throw std::runtime_error("nonfinite bulk result");
            return c;
        };
        auto ref = run(false);
        run(true).compare(ref,"Agent bulk projection");
        ++tests;
    };
    for (int n : {16,128,512,576,1024,1536,3072}) {
        int d = n == width ? dim : width;
        for (int k : {31,32,33,106,118,256,319,320,322,362,374,1024,2048}) {
            compare(k*n,[&](bool fast) {
                bf_linear(weight.p,input.p,result.p,n,d,k,s,n == width ? bias.p : nullptr,false,fast);
            });
        }
    }
    for (int k = 1; k <= max_batch; ++k) {
        compare(k*width,[&](bool fast) {
            bf_linear(weight.p,input.p,result.p,width,dim,k,s,nullptr,false,fast);
        });
    }
    for (int n : {1024,1536,2048,3072}) {
        int d = n == width ? dim : n == 2048 ? 1024 : width;
        Linear w{reinterpret_cast<const uint8_t*>(weight.p),nullptr,n,d};
        for (int k : {256,1024}) for (bool split : {false,true}) {
            if (split && k == 256) continue;
            compare(k*n,[&](bool fast) {
                int step = split && !fast ? 256 : k;
                for (int i = 0; i < k; i += step)
                    prefill::matrix_linear(w,input.p+i*d,result.p+i*n,step,scratch.p,s,fast);
            });
        }
    }
    constexpr int max_w = max_n*width;
    Buffer<uint8_t> raw(max_w), packed(max_w/128*fp6_bytes);
    Buffer<uint16_t> scales(max_w/16384);
    fill(raw,max_w); fill(scales,max_w/16384);
    for (int wide : {8192,max_n}) for (bool down : {false,true}) {
        int n = down ? width : wide, d = down ? wide : width;
        pack_fp6(raw.p,packed.p,d,0,n*d,s);
        FP6Linear w{packed.p,scales.p,n,d};
        for (int k : {32,64,192,256}) compare(k*n,[&](bool fast) {
            prefill::matrix_linear(w,input.p,result.p,k,scratch.p,s,fast);
        });
    }
    return tests;
}

void check_peer(Stream s) {
    constexpr int count = K*(experts+dim);
    DeviceGuard restore;
    if (!enable_peer_access(0,1)) throw std::runtime_error("no peer access");
    HY4_HIP(hipSetDevice(1));
    Buffer<uint16_t> remote(K*dim);
    HY4_HIP(hipSetDevice(0));
    Buffer<uint16_t> local(K*dim);
    Floats in(count);
    Pinned stage(count*sizeof(float));
    void* ptr;
    HY4_HIP(hipHostGetDevicePointer(&ptr,stage.data(),0));
    std::vector<float> x(count), scores(count);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-3.f,3.f)(rng);
    for (int i = 0; i < count; i += 13) x[i] = std::ldexp(x[i],-7-int(rng()%18));
    upload(in.p,x.data(),x.size()*sizeof(float));
    for (int k = 1; k <= K; ++k) {
        auto host = static_cast<float*>(ptr);
        publish_router(in.p,host,nullptr,k,s);
        sync(s);
        std::memcpy(scores.data(),stage.data(),k*(experts+dim)*sizeof(float));
        std::memset(stage.data(),0,stage.size());
        publish_half(in.p,host,local.p,remote.p,k,s);
        sync(s);
        if (std::memcmp(scores.data(),stage.data(),k*(experts+dim)*sizeof(float)))
            throw std::runtime_error("changed host packet");
        std::vector<uint16_t> a(k*dim), b(k*dim);
        download(a.data(),local.p,a.size()*2);
        HY4_HIP(hipSetDevice(1));
        download(b.data(),remote.p,b.size()*2);
        HY4_HIP(hipSetDevice(0));
        for (int i = 0; i < k*dim; ++i) {
            _Float16 v = _Float16(x[k*experts+i]);
            if (a[i] != b[i] || std::memcmp(&v,&a[i],2)) throw std::runtime_error("peer latent");
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    bool peer = argc == 2 && !std::strcmp(argv[1],"--peer");
    if (argc > 1 && !peer) return 2;
    Queue q(0);
    hipDeviceProp_t prop{};
    HY4_HIP(hipGetDeviceProperties(&prop,0));
    if (std::strncmp(prop.gcnArchName,"gfx1201",7)) throw std::runtime_error("requires gfx1201");
    check_hc(q.s);
    check_shared(q.s);
    check_pair(q.s);
    check_sparse(q.s);
    check_memory(q.s);
    if (peer) check_peer(q.s);
    std::printf("Agent: %d bitwise dense and bulk projections passed\n",check_bulk(q.s));
    std::printf("Verify: 16 HC + 16 bridges, 8 shared, 16 projections, 8 Engram, 96 DSA and %d peer checks passed\n",peer ? 8 : 0);
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
