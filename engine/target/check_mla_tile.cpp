// Exact L85 layout check on the target GPU. No model load needed.
#include "runtime.hpp"
#include "../prefill/turbo.hpp"
#include "../kernels/mla_tile.hpp"
#include <cmath>
#include <cstdio>
#include <random>

using namespace hy4;
using namespace hy4::target;

static int check_scores(hipStream_t stream) {
    constexpr int keys = 8200;
    Floats q(max_batch*2048), factors(max_batch*16), pooled(keys*128), scores(max_batch*keys);
    Buffer<int> ids(max_batch*2048);
    std::mt19937 gen(8393);
    auto init = [&](float* p, int count) {
        std::vector<float> a(count);
        for (float& f : a) f = float(int(gen()%2049)-1024)/1024.f;
        upload(p,a.data(),count*sizeof(float));
    };
    init(q.p,max_batch*2048);
    init(factors.p,max_batch*16);
    init(pooled.p,keys*128);
    int checks = 0;
    for (bool ties : {false,true}) {
        if (ties) HY4_HIP(hipMemsetAsync(factors.p,0,max_batch*16*sizeof(float),stream));
        for (int n = 1; n <= max_batch; ++n) {
            for (int tokens : {2049,2056,6201,6874,16381,32760,32769,32773}) {
                auto run = [&](bool fused) {
                    HY4_HIP(hipMemsetAsync(scores.p,0xff,max_batch*keys*sizeof(float),stream));
                    HY4_HIP(hipMemsetAsync(ids.p,0xfe,max_batch*2048*sizeof(int),stream));
                    auto select = fused ? prefill::verify_index : select_tile;
                    select(q.p,factors.p,pooled.p,tokens,n,scores.p,ids.p,stream);
                    sync(stream);
                    std::vector<uint32_t> bits(max_batch*(keys+2048));
                    download(bits.data(),scores.p,max_batch*keys*sizeof(float));
                    download(bits.data()+max_batch*keys,ids.p,max_batch*2048*sizeof(int));
                    return bits;
                };
                auto reference = run(false);
                if (reference != run(true)) throw std::runtime_error("sparse scores or selected IDs");
                ++checks;
            }
        }
    }
    return checks;
}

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
        for (int mode : {0,1,2,3,4,5,6}) {
            if (mode >= 3 && h != 32) continue;
            if (!mode && n > max_batch) continue;
            const int cols = h == 32 ? 2048 : 512;
            MLA p{plain.p,{cache.p,KVFormat::bf16,capacity},x.p,x.p+size,x.p+2*size,
                  h == 32 ? ids.p : nullptr,h,cols,absorbed.p,parts.p,context.p,result.p,cols};
            if (mode >= 3) {
                // Compare the new tiled pipeline to the old generic layout.
                // Include a masked tail in both 512- and 2048-key histories.
                p.cache = {q8.p,KVFormat::q8_0_v1,capacity};
                p.window = mode == 3 ? 512 : (mode == 6 ? 1024 : 2048);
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
                if (mode >= 2) prefill::matrix_attention(p,n,q.s,tiled_layout);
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
    // Capture once per width. Change only device data on wrap, a jump and
    // a rewind, and compare with a fresh, absolute-position gather each time.
    constexpr int ring = 557;
    Buffer<int> position(1);
    int replays = 0;
    for (int n = 1; n <= max_batch; ++n) {
        MLA p{tiled.p,{cache.p,KVFormat::bf16,ring},x.p,x.p+size,x.p+2*size,
              nullptr,heads,512,absorbed.p,parts.p,context.p,result.p,512};
        p.tiled = true;
        p.position = position.p;
        auto reject = [&](MLA invalid) {
            try { prefill::matrix_attention(invalid,n,q.s,true); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("accepted invalid SWA replay shape");
        };
        auto bad = p;
        bad.length = 511;
        reject(bad);
        bad = p;
        bad.cache.capacity = 512+n-2;
        reject(bad);
        int start = 555;
        upload(position.p,&start,sizeof(start));
        prefill::matrix_attention(p,n,q.s,true);
        sync(q.s);
        hipGraph_t graph;
        hipGraphExec_t exec;
        HY4_HIP(hipStreamBeginCapture(q.s,hipStreamCaptureModeThreadLocal));
        prefill::matrix_attention(p,n,q.s,true);
        HY4_HIP(hipStreamEndCapture(q.s,&graph));
        HY4_HIP(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        HY4_HIP(hipGraphDestroy(graph));
        std::vector<float> before(n*heads*channels), after(before.size());
        size_t bytes = before.size()*sizeof(float);
        for (int j : {511,512,554,556,557,613,2048,6144,6376,6352,6382,182010}) {
            upload(position.p,&j,sizeof(j));
            auto reference = p;
            reference.position = nullptr;
            reference.length = j+1;
            prefill::matrix_attention(reference,n,q.s,true);
            sync(q.s);
            download(before.data(),result.p,bytes);
            HY4_HIP(hipMemsetAsync(result.p,0xff,bytes,q.s));
            HY4_HIP(hipGraphLaunch(exec,q.s));
            sync(q.s);
            download(after.data(),result.p,bytes);
            for (float v : after) if (!std::isfinite(v)) throw std::runtime_error("invalid SWA output");
            if (std::memcmp(before.data(),after.data(),bytes)) {
                std::fprintf(stderr,"SWA replay mismatch k=%d pos=%d\n",n,j);
                return 1;
            }
            ++replays;
        }
        HY4_HIP(hipGraphExecDestroy(exec));
    }
    std::printf("SWA: %d bitwise graph replays passed\n",replays);
    std::printf("MLA: %d bitwise layout checks, %d score/selection checks passed\n",tests,check_scores(q.s));
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
