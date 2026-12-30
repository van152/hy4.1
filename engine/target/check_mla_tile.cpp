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
    std::vector<Q8Row> packed(capacity);
    for (int i = 0; i < capacity; ++i) {
        for (auto& block : packed[i].block) {
            block.d = _Float16((rng()%8+1)/512.f);
            for (auto& v : block.q) v = int(rng()%255)-127;
        }
        std::copy_n(kv.data()+i*576+512,64,packed[i].rope);
    }
    Buffer<Q8Row> q8(capacity);
    upload(q8.p,packed.data(),packed.size()*sizeof(Q8Row));
    Buffer<int> ids(indices.size());
    upload(ids.p,indices.data(),indices.size()*sizeof(int));
    Floats x(data.size()), result(size), absorbed(batch_rows*576), context(batch_rows*2048);
    Floats parts(batch_rows*32*514);
    upload(x.p,data.data(),data.size()*sizeof(float));
    Queue q(0);
    int tests = 0;
    for (int h : {32,64}) for (int n : {1,2,3,4,5,6,7,8,13,16,32}) {
        for (int mode : {0,1,2,3,4,5}) {
            if (mode >= 3 && h != 32) continue;
            if (!mode && n > max_batch) continue;
            const int cols = h == 32 ? 2048 : 512;
            MLA p{plain.p,{cache.p,KVFormat::bf16,capacity},x.p,x.p+size,x.p+2*size,
                  h == 32 ? ids.p : nullptr,h,cols,absorbed.p,parts.p,context.p,result.p,cols};
            if (mode >= 3) {
                // Compare the new tiled pipeline to the old generic layout.
                // Include a masked tail in both 512- and 2048-key histories.
                p.cache = {q8.p,KVFormat::q8_0_v1,capacity};
                p.window = mode == 3 ? 512 : 2048;
                p.length = mode == 5 ? 455 : p.window;
                if (mode == 5) p.ids = nullptr;
                else {
                    auto selected = indices;
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < 3; ++j) selected[i*2048+p.window-1-j] = -1;
                    upload(ids.p,selected.data(),selected.size()*sizeof(int));
                }
            } else if (h == 32) upload(ids.p,indices.data(),indices.size()*sizeof(int));
            if (!mode) p.length += n-1; // mla takes the last causal length
            auto run = [&](bool tiled_layout) {
                p.tiled = tiled_layout;
                p.kv_b = tiled_layout ? tiled.p : plain.p;
                std::vector<float> y(n*h*channels);
                HY4_HIP(hipMemsetAsync(result.p,0xff,y.size()*sizeof(float),q.s));
                if (mode == 0) mla(p,q.s,n);
                if (mode == 1) mla_tile(p,n,q.s);
                if (mode >= 2) prefill::matrix_attention(p,n,q.s);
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
