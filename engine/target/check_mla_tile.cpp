// Exact L85 layout check on the target GPU. No model load needed.
#include "runtime.hpp"
#include "../prefill/turbo.hpp"
#include "../kernels/mla_tile.hpp"
#include <cmath>
#include <cstdio>
#include <random>

using namespace hy4;
using namespace hy4::target;

int main() try {
    HY4_HIP(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HY4_HIP(hipGetDeviceProperties(&prop,0));
    if (std::strncmp(prop.gcnArchName,"gfx1201",7)) throw std::runtime_error("requires gfx1201");
    constexpr int max_rows = 32, heads = 64, channels = 256;
    constexpr int batch_rows = max_rows*heads, size = batch_rows*channels;
    constexpr int capacity = 2048+max_rows;
    std::mt19937 rng(852);
    auto bf = [&]() { return uint16_t((rng()&0x83ffu)|0x3800u); };
    std::vector<uint16_t> w(heads*448*512), kv(capacity*576);
    for (auto& v : w) v = bf();
    for (auto& v : kv) v = bf();
    Buffer<uint16_t> plain(w.size()), tiled(w.size()), cache(kv.size());
    upload(plain.p,w.data(),w.size()*2);
    auto bytes = reinterpret_cast<std::byte*>(w.data());
    mla_layout::pack(bytes,bytes,0,w.size()*2);
    upload(tiled.p,w.data(),w.size()*2);
    upload(cache.p,kv.data(),kv.size()*2);
    std::vector<float> data(2*size+heads);
    for (auto& v : data) v = float(int(rng()%2049)-1024)/1024.f;
    std::vector<int> indices(max_rows*2048);
    for (int i = 0; i < max_rows*2048; ++i) indices[i] = i/2048 + (i%2048);
    Buffer<int> ids(indices.size());
    upload(ids.p,indices.data(),indices.size()*sizeof(int));
    Floats x(data.size()), result(size), absorbed(batch_rows*576), context(batch_rows*2048);
    Floats parts(batch_rows*32*514);
    upload(x.p,data.data(),data.size()*sizeof(float));
    Queue q(0);
    int tests = 0;
    for (int h : {32,64}) for (int n : {1,2,3,4,5,6,7,8,13,16,32}) {
        for (int mode : {0,1,2}) {
            if (!mode && n > max_batch) continue;
            const int cols = h == 32 ? 2048 : 512;
            MLA p{plain.p,{cache.p,KVFormat::bf16,capacity},x.p,x.p+size,x.p+2*size,
                  h == 32 ? ids.p : nullptr,h,cols,absorbed.p,parts.p,context.p,result.p,cols};
            if (!mode) p.length += n-1; // mla takes the last causal length
            auto run = [&](bool tiled_layout) {
                p.tiled = tiled_layout;
                p.kv_b = tiled_layout ? tiled.p : plain.p;
                std::vector<float> y(n*h*channels);
                HY4_HIP(hipMemsetAsync(result.p,0xff,y.size()*sizeof(float),q.s));
                if (mode == 0) mla(p,q.s,n);
                if (mode == 1) mla_tile(p,n,q.s);
                if (mode == 2) prefill::matrix_attention(p,n,q.s);
                sync(q.s);
                download(y.data(),result.p,y.size()*sizeof(float));
                for (float v : y) if (!std::isfinite(v)) throw std::runtime_error("invalid MLA output");
                return y;
            };
            const auto base = run(false), test = run(true);
            if (std::memcmp(base.data(),test.data(),base.size()*sizeof(float))) {
                std::fprintf(stderr,"mismatch h=%d k=%d mode=%d\n",h,n,mode);
                return 1;
            }
            ++tests;
        }
    }
    std::printf("MLA: %d bitwise layout checks passed\n",tests);
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
