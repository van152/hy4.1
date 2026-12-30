// Device-side regression for the fixed native Agent decoder. No model load.
#include "runtime.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace hy4;
using namespace hy4::target;

// An independent reference for the transposed FP6 grid: extract each
// 1024-column stripe and add the per-stripe device outputs in host order.
static void check_fp6(Queue& q, std::mt19937& rng) {
    constexpr int n = 512, d = width, slab = 1024, stripes = d/slab;
    constexpr int tile = 16*fp6_bytes, span = n*(slab/128)*fp6_bytes;
    std::vector<uint8_t> data(stripes*span), small(span);
    std::vector<uint16_t> scales(n/128*(d/128)), sc(scales.size()/stripes);
    std::vector<float> x(d*max_batch), slice(slab*max_batch);
    for (auto& v : data) v = uint8_t(rng());
    for (size_t i = 0; i < data.size(); i += tile)
        for (int j = tile-64; j < tile; ++j) data[i+j] = uint8_t((rng()%12)*8);
    for (auto& v : scales) v = kv_bf((1+rng()%127)/1024.f);
    for (auto& v : x) v = (int(rng()%2049)-1024)/512.f;
    Buffer<uint8_t> bank(data.size()), sub(small.size());
    Buffer<uint16_t> all(scales.size()), part(sc.size());
    Floats input(x.size()), scratch((d/128)*520+stripes*max_batch*n), result(n*max_batch);
    upload(bank.p,data.data(),data.size());
    upload(all.p,scales.data(),scales.size()*sizeof(uint16_t));
    for (int k = 1; k <= max_batch; ++k) {
        std::vector<float> ref(k*n), got(k*n);
        auto run = [&](FP6Linear a, const float* src) {
            upload(input.p,src,k*a.cols*sizeof(float));
            fp6_linear(a,input.p,result.p,scratch.p,k,q.s);
            sync(q.s);
            download(got.data(),result.p,got.size()*sizeof(float));
        };
        for (int j = 0; j < stripes; ++j) {
            for (int r = 0; r < n/16; ++r)
                std::copy_n(data.data()+(r*stripes+j)*8*tile,8*tile,small.data()+r*8*tile);
            for (int r = 0; r < n/128; ++r)
                std::copy_n(scales.data()+(r*stripes+j)*8,8,sc.data()+r*8);
            for (int t = 0; t < k; ++t)
                std::copy_n(x.data()+t*d+j*slab,slab,slice.data()+t*slab);
            upload(sub.p,small.data(),small.size());
            upload(part.p,sc.data(),sc.size()*sizeof(uint16_t));
            run({sub.p,part.p,n,slab},slice.data());
            for (int i = 0; i < k*n; ++i) ref[i] += got[i];
        }
        run({bank.p,all.p,n,d},x.data());
        if (!std::all_of(got.begin(),got.end(),[](float v) { return std::isfinite(v); }) ||
            std::memcmp(got.data(),ref.data(),got.size()*sizeof(float)))
            throw std::runtime_error("FP6 stripe reduction mismatch");
    }
}

int main() try {
    HY4_HIP(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HY4_HIP(hipGetDeviceProperties(&prop,0));
    if (std::strncmp(prop.gcnArchName,"gfx1201",7)) throw std::runtime_error("requires gfx1201");
    Queue q(0);
    std::mt19937 rng(691);
    constexpr int wide = 16384, guard = 32;
    std::vector<float> x(max_batch*width);
    for (auto& v : x) v = (int(rng()%2049)-1024)/512.f;
    Floats input(x.size()), actual(max_batch*wide+guard), expected(max_batch*wide+guard);
    upload(input.p,x.data(),x.size()*sizeof(float));
    std::vector<uint16_t> w(2*dim*width);
    for (auto& v : w) v = uint16_t((rng()&0x83ffu)|0x3800u);
    Buffer<uint16_t> matrix(w.size());
    upload(matrix.p,w.data(),w.size()*sizeof(uint16_t));
    auto clear = [&](int count) {
        HY4_HIP(hipMemsetAsync(actual.p,0xff,(count+guard)*sizeof(float),q.s));
    };
    auto compare = [&](int count) {
        std::vector<float> got(count+guard), ref(count);
        sync(q.s);
        download(got.data(),actual.p,got.size()*sizeof(float));
        download(ref.data(),expected.p,ref.size()*sizeof(float));
        for (int i = 0; i < count; ++i)
            if (!std::isfinite(got[i]) || std::memcmp(&got[i],&ref[i],sizeof(float)))
                throw std::runtime_error("projection mismatch at "+std::to_string(i));
        const uint32_t untouched = 0xffffffffu;
        for (int i = count; i < count+guard; ++i)
            if (std::memcmp(&got[i],&untouched,sizeof(float)))
                throw std::runtime_error("store past live rows");
    };
    for (int n : {1024,experts,dim}) for (int k = 1; k <= max_batch; ++k) {
        int m = n == 1024 ? 576 : dim;
        auto b = matrix.p+n*width;
        bf_linear(matrix.p,input.p,expected.p,n,width,k,q.s);
        bf_linear(b,input.p,expected.p+n*k,m,width,k,q.s);
        clear((m+n)*k);
        bf_pair(matrix.p,b,input.p,actual.p,actual.p+n*k,n,m,k,q.s);
        compare((m+n)*k);
    }

    // One FP8 stripe: a full-width launch supplies the unpadded prefix
    // reference. Poison the entire result to catch writes to padded rows.
    std::vector<uint8_t> codes(wide*1024);
    for (auto& v : codes) v = uint8_t((rng()&0x80u)|(rng()%100));
    Buffer<uint8_t> bytes(codes.size());
    upload(bytes.p,codes.data(),codes.size());
    Floats scratch(8*520+max_batch*wide);
    Linear a{bytes.p,matrix.p,wide,1024};
    verify_fp8(a,input.p,expected.p,scratch.p,max_batch,q.s);
    for (int k = 1; k <= max_batch; ++k) {
        clear(max_batch*wide);
        verify_fp8(a,input.p,actual.p,scratch.p,k,q.s);
        compare(k*wide);
    }
    check_fp6(q,rng);
    std::puts("Agent: 24 paired BF16, 8 direct FP8 and 8 FP6 stripe comparisons passed");
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
