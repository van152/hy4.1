#include "runtime.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace hy4;
using namespace hy4::target;
int main(int argc, char** argv) try {
    if (argc != 5) { std::fprintf(stderr,"usage: check_quant MODEL LAYER EXPERT DEVICE\n"); return 2; }
    Catalog c(argv[1]);
    int layer = std::atoi(argv[2]), expert = std::atoi(argv[3]);
    if (!c.compact_experts() || expert < 0 || expert >= experts) return 2;
    auto qt = c.expert_qtype(layer);
    const Tensor* ts[3];
    for (int p = 0; p < 3; ++p) ts[p] = &c.at(Catalog::expert_quant_name(layer,p));
    size_t stride[3] = {ts[0]->bytes/experts, ts[1]->bytes/experts, ts[2]->bytes/experts};
    std::vector<std::vector<std::byte>> host(3);
    for (int p = 0; p < 3; ++p) {
        host[p].resize(stride[p]);
        size_t cap = ((stride[p]+page-1)/page+1)*page;
        void* buf = std::aligned_alloc(page,cap);
        auto data = ts[p]->file->read(ts[p]->offset + size_t(expert)*stride[p], stride[p], buf, cap);
        std::memcpy(host[p].data(),data,stride[p]);
        std::free(buf);
    }
    int device=std::atoi(argv[4]); HY4_HIP(hipSetDevice(device));
    Buffer<uint8_t> dg(stride[0]), du(stride[1]), dd(stride[2]);
    HY4_HIP(hipMemcpy(dg.p,host[0].data(),stride[0],hipMemcpyHostToDevice));
    HY4_HIP(hipMemcpy(du.p,host[1].data(),stride[1],hipMemcpyHostToDevice));
    HY4_HIP(hipMemcpy(dd.p,host[2].data(),stride[2],hipMemcpyHostToDevice));
    QuantExpertView hv{reinterpret_cast<const uint8_t*>(host[0].data()),
                       reinterpret_cast<const uint8_t*>(host[1].data()),
                       reinterpret_cast<const uint8_t*>(host[2].data())};
    Buffer<QuantExpertView> dv(1);
    QuantExpertView dev{dg.p, du.p, dd.p};
    HY4_HIP(hipMemcpy(dv.p,&dev,sizeof(dev),hipMemcpyHostToDevice));
    Queue q(device);
    for (int batch : {1, 2, 3, 4, 5, 8}) {
        std::vector<int> ids(batch*routes, 1);
        for (int t=0;t<batch;t++) ids[t*routes]=0;
        int slots[experts];
        for (int i=0;i<experts;i++) slots[i]=-1;
        slots[0]=0;
        Plan plan(batch,ids.data(),slots);
        const Job& job = plan.jobs.at(0);
        std::vector<float> x(batch*dim), gains(batch*routes,0.f), mid(batch*routes*dim), part(batch*routes*dim), out(batch*dim), ref(batch*dim);
        for (int t=0;t<batch;t++) for (int i=0;i<dim;i++) x[t*dim+i]=std::sin(i*0.013f+t*0.37f)*0.5f;
        for (int t=0;t<batch;t++) gains[t*routes]=1.f;
        Buffer<float> dx(batch*dim), dgains(batch*routes), dmid(batch*routes*dim), dpart(batch*routes*dim), dout(batch*dim);
        Buffer<Job> djobs(1);
        HY4_HIP(hipMemcpy(dx.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
        HY4_HIP(hipMemcpy(dgains.p,gains.data(),gains.size()*4,hipMemcpyHostToDevice));
        HY4_HIP(hipMemcpy(djobs.p,&job,sizeof(job),hipMemcpyHostToDevice));
        MoE gm{nullptr,djobs.p,dx.p,dgains.p,dmid.p,dpart.p,dout.p,nullptr,nullptr,dv.p,{qt[0],qt[1],qt[2]}};
        gpu_quant_moe(plan,gm,q.s);
        HY4_HIP(hipStreamSynchronize(q.s));
        HY4_HIP(hipMemcpy(out.data(),dout.p,out.size()*4,hipMemcpyDeviceToHost));
        MoE cm{nullptr,plan.jobs.data(),x.data(),gains.data(),mid.data(),part.data(),ref.data(),nullptr,nullptr,&hv,{qt[0],qt[1],qt[2]}};
        cpu_moe_q(plan,cm);
        double maxerr=0, dot=0, err=0; int bad=0;
        for (size_t i=0;i<out.size();i++) { double d=std::fabs(out[i]-ref[i]); err+=d*d; maxerr=std::max(maxerr,d); dot+=ref[i]*ref[i]; if (!std::isfinite(d)) bad++; }
        printf("device=%d layer=%d batch=%d types=%d,%d,%d maxerr=%g rel=%g bad=%d gpu[0]=%g cpu[0]=%g\n",device,layer,batch,qt[0],qt[1],qt[2],maxerr,std::sqrt(err/(dot+1e-30)),bad,out[0],ref[0]);
        if(bad || !(err < 0.0001*(dot+1e-30))) return 5;
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
