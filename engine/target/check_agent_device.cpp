// Device-side regression for the fixed native Agent decoder. No model load.
#include "runtime.hpp"
#include "../prefill/dispatch.hpp"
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

// Exercise the mapped gate return on both GPUs. The prefill CPU reference owns
// every route including the long groups, so all live buffers must match.
static void check_gate(int device, GQuant gt, GQuant dt, std::mt19937& rng) {
    DeviceGuard restore;
    Queue q(device);
    constexpr int k = 113, counts[] = {113,97,49,39,32,25,17,8,3,2,1};
    constexpr int count = sizeof(counts)/sizeof(counts[0]), prefix = 6;
    auto fill = [&](GQuant t, int copies) {
        int stride = gq_block_bytes(t);
        std::vector<uint8_t> bytes(copies*gq_tensor_bytes(t));
        for (auto& v : bytes) v = uint8_t(rng());
        for (size_t off = 0; off < bytes.size(); off += stride) {
            auto scale = [&](int i) {
                uint16_t h = 1+rng()%0x1800;
                std::memcpy(bytes.data()+off+i,&h,2);
            };
            if (t == GQuant::Q2_K) { scale(80); scale(82); }
            if (t == GQuant::Q3_K) scale(108);
            if (t == GQuant::IQ4_XS || t == GQuant::Q4_K) scale(0);
            if (t == GQuant::Q4_K) scale(2);
        }
        return bytes;
    };
    auto weights = fill(gt,count*2), down = fill(dt,count);
    std::vector<QuantExpertView> views(count);
    std::vector<float> x(k*dim), gain(k*routes), mid(k*routes*dim), part(mid.size()), out(k*dim);
    for (auto& f : x) f = (int(rng()%2049)-1024)/1024.f;
    std::vector<Job> jobs;
    std::vector<int> offsets{0};
    uint16_t mask[k]{};
    for (int e = 0; e < count; ++e) {
        int id = count-1-e;
        auto gate = weights.data()+2*e*gq_tensor_bytes(gt);
        views[id] = {gate,gate+gq_tensor_bytes(gt),down.data()+id*gq_tensor_bytes(dt)};
        for (int t = 0; t < counts[e]; ++t) {
            int rank = (e+3*t)%routes, r = t*routes+rank;
            mask[t] |= uint16_t(1u<<rank);
            gain[r] = float(1+rng()%128)/512.f;
            if (t%max_batch == 0) jobs.push_back({id,0,{}});
            auto& job = jobs.back();
            job.route[job.count++] = r;
        }
        offsets.push_back(int(jobs.size()));
    }
    MoE p{nullptr,jobs.data(),x.data(),gain.data(),mid.data(),part.data(),out.data()};
    p.qviews = views.data();
    p.qtype[0] = p.qtype[1] = uint8_t(gt); p.qtype[2] = uint8_t(dt);
    cpu_grouped_q(p,offsets,mask,k);
    auto ref_mid = mid, ref_part = part, ref_out = out;
    std::fill(mid.begin(),mid.end(),-17.f);
    std::fill(part.begin(),part.end(),-17.f);
    std::fill(out.begin(),out.end(),-17.f);
    const int n = offsets[prefix];
    size_t bytes = prefix*2*gq_tensor_bytes(gt), result = n*max_batch*2*dim*sizeof(float);
    Pinned stage(std::max(bytes,result));
    void* mapped;
    HY4_HIP(hipHostGetDevicePointer(&mapped,stage.data(),0));
    std::copy_n(reinterpret_cast<const std::byte*>(weights.data()),bytes,stage.data());
    Buffer<uint8_t> raw(bytes);
    Buffer<Job> list(n);
    std::vector<Job> h(jobs.begin(),jobs.begin()+n);
    for (auto& j : h) j.expert = count-1-j.expert;
    Floats input(x.size()), gu(result/sizeof(float));
    upload(input.p,x.data(),x.size()*sizeof(float));
    upload(list.p,h.data(),n*sizeof(Job));
    pull_packet(raw.p,mapped,bytes,q.s);
    prefill::host_gate(gt,raw.p,list.p,input.p,gu.p,n,q.s);
    pull_packet(mapped,gu.p,result,q.s);
    Fence done;
    done.record(q.s);
    int issued = 0;
    cpu_grouped_q(p,offsets,mask,k,prefix,[&] {
        if (issued != 1) throw std::runtime_error("owner issue order");
        HY4_HIP(hipEventSynchronize(done.event));
        return reinterpret_cast<const float*>(stage.data());
    },[&] { ++issued; });
    for (auto& j : jobs) for (int b = 0; b < j.count; ++b) {
        int off = j.route[b]*dim;
        if (std::memcmp(mid.data()+off,ref_mid.data()+off,dim*sizeof(float)) ||
            std::memcmp(part.data()+off,ref_part.data()+off,dim*sizeof(float)))
            throw std::runtime_error("gate intermediate mismatch on GPU "+std::to_string(device));
    }
    if (std::memcmp(out.data(),ref_out.data(),out.size()*sizeof(float)))
        throw std::runtime_error("gate merge mismatch on GPU "+std::to_string(device));
}

int main(int argc, char** argv) try {
    const bool peer = argc == 2 && !std::strcmp(argv[1],"--peer");
    if (argc > 1 && !peer) return 2;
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
    if (peer) {
        for (int device : {1,0}) {
            auto sample = rng; // compare both devices against exactly the same inputs
            check_gate(device,GQuant::Q2_K,GQuant::Q3_K,sample);
            check_gate(device,GQuant::Q3_K,GQuant::Q4_K,sample);
            check_gate(device,GQuant::IQ4_XS,GQuant::IQ4_XS,sample);
            std::printf("Agent: 3 bitwise GPU%d/AVX2 gate, down and reduction checks passed\n",device);
        }
    }
    std::puts("Agent: 24 paired BF16, 8 direct FP8 and 8 FP6 stripe comparisons passed");
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
