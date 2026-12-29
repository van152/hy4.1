// Four-layer projection race. Use the same compiled kernels as build/target.
#include "runtime.hpp"
#include <cmath>
#include <cstdio>
#include <random>

using namespace hy4;
using namespace hy4::target;

static void load(const Tensor& t, void* dst) {
    size_t capacity = ((t.bytes+page-1)/page+1)*page;
    void* buf = std::aligned_alloc(page,capacity);
    if (!buf) throw std::bad_alloc();
    auto data = t.file->read(t.offset,t.bytes,buf,capacity);
    HY4_HIP(hipMemcpy(dst,data,t.bytes,hipMemcpyHostToDevice));
    std::free(buf);
}

struct Projection {
    int n, d;
    Buffer<uint8_t> source, packed;
    Buffer<uint16_t> scales;
    Floats ref, out;
    Projection(const Catalog& c, const Tensor& t, Stream s)
        : n(t.shape.at(0)), d(t.shape.at(1)), source(t.bytes),
          packed(n*d/128*fp6_bytes), scales(t.scale.empty()?1:n*d/16384),
          ref(n*8), out(n*8) {
        load(t,source.p);
        if (!t.scale.empty()) load(c.at(t.scale),scales.p);
        pack_fp6(source.p,packed.p,d,0,n*d,s);
    }
};

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    Catalog c(argv[1]);
    Queue q(0);
    auto s = q.s;
    hipDeviceProp_t prop{};
    HY4_HIP(hipGetDeviceProperties(&prop,0));
    if (std::strncmp(prop.gcnArchName,"gfx1201",7)) return 3;
    printf("%s wave=%d; device us / four-layer sweep, incl. activation pack and reduce\n",
           prop.gcnArchName,prop.warpSize);
    Floats input(8*16384), scratch(3*1024*1024);
    vector<float> x(8*16384);
    std::mt19937 rng(69);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    HY4_HIP(hipMemcpy(input.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
    hipEvent_t a,b;
    HY4_HIP(hipEventCreate(&a));
    HY4_HIP(hipEventCreate(&b));
    auto race = [&](const char* label, const string& name) {
        vector<std::unique_ptr<Projection>> matrices;
        for (int l : {2,1,10,25})
            matrices.emplace_back(new Projection(c,c.at("model.layers."+to_string(l)+".self_attn."+name+".weight"),s));
        for (int k : {1,2,3,4,8}) {
            auto run = [&](bool quant) {
                for (auto& p : matrices) {
                    int n=p->n, d=p->d;
                    if (quant)
                        fp6_linear({p->packed.p,p->scales.p,n,d},input.p,p->out.p,scratch.p,k,s);
                    else {
                        Linear w{p->source.p,p->scales.p,n,d};
                        if (k>=5) verify_fp8(w,input.p,p->ref.p,scratch.p,k,s);
                        else fp8_linear(w,input.p,p->ref.p,k,s);
                    }
                }
            };
            auto time = [&](bool quant) {
                for (int j=0;j<3;j++) run(quant);
                HY4_HIP(hipEventRecord(a,s));
                for (int j=0;j<32;j++) run(quant);
                HY4_HIP(hipEventRecord(b,s));
                HY4_HIP(hipEventSynchronize(b));
                float ms;
                HY4_HIP(hipEventElapsedTime(&ms,a,b));
                return ms*1000/32;
            };
            double base=time(false), fast=time(true);
            fast=(fast+time(true))*.5;
            base=(base+time(false))*.5;
            double err=0, power=0;
            for (auto& p : matrices) {
                vector<float> ref(k*p->n), out(ref.size());
                download(ref.data(),p->ref.p,ref.size()*4);
                download(out.data(),p->out.p,out.size()*4);
                for (size_t i=0;i<ref.size();++i) {
                    double e=out[i]-ref[i];
                    err+=e*e;
                    power+=ref[i]*ref[i];
                }
            }
            printf("%-10s K%d %7.2f -> %7.2f us  L2 %.3f%%\n",label,k,base,fast,100*sqrt(err/power));
            fflush(stdout);
        }
    };
    race("FP6 gate","linear_gate");
    race("FP6 o","o_proj");
    race("FP6 q_b","q_b_proj");
    HY4_HIP(hipEventDestroy(a));
    HY4_HIP(hipEventDestroy(b));
}
