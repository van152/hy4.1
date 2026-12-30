#include "runtime.hpp"
#include "../prefill/plan.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace hy4;
using namespace hy4::target;

// Each job has a different number of active routes, with sparse, noncontiguous
// positions. Compare a single mixed grid against the same jobs one width at
// a time. No CPU rounding tolerance is needed for either projection.
static void check_mixed(const QuantExpertView* table, const uint8_t* types, hipStream_t stream) {
    constexpr int k = max_batch, span = k*routes*dim;
    std::vector<int> ids(k*routes, k);
    std::vector<float> x(k*dim), gain(k*routes);
    for (int i = 0; i < k*dim; ++i) x[i] = std::cos(i*.00471f)*.5f;
    int slots[experts];
    std::fill_n(slots,experts,-1);
    for (int e = 0; e < k; ++e) {
        slots[e] = e;
        for (int b = 0; b <= e; ++b) {
            const int t = (3*b+e)%k, r = t*routes+(e+5*t)%routes;
            ids[r] = e;
            gain[r] = (1+e)/32.f;
        }
    }
    Plan plan(k,ids.data(),slots);
    if (!plan.partial || plan.offsets != std::array<int,5>{0,1,2,4,8})
        throw std::logic_error("mixed plan fixture");
    Buffer<Job> jobs(k);
    Floats dx(k*dim), dg(k*routes), mid(span), part(span), out(k*dim);
    upload(dx.p,x.data(),x.size()*sizeof(float));
    upload(dg.p,gain.data(),gain.size()*sizeof(float));
    upload(jobs.p,plan.jobs.data(),k*sizeof(Job));
    MoE p{nullptr,jobs.p,dx.p,dg.p,mid.p,part.p,out.p,nullptr,nullptr,table,
          {types[0],types[1],types[2]}};
    auto run = [&](bool mixed, bool tiles = false) {
        HY4_HIP(hipMemsetAsync(mid.p,255,span*sizeof(float),stream));
        HY4_HIP(hipMemsetAsync(part.p,255,span*sizeof(float),stream));
        HY4_HIP(hipMemsetAsync(out.p,255,k*dim*sizeof(float),stream));
        if (tiles) {
            p.batch = k;
            // The prefill combine consumes an explicitly cleared part array.
            HY4_HIP(hipMemsetAsync(part.p,0,span*sizeof(float),stream));
            gpu_quant_tiles(p,int(plan.jobs.size()),stream,mixed ? plan.offsets[3] : 0);
            gpu_reduce(p,k,stream);
        } else gpu_quant_moe(plan,p,stream,mixed);
        sync(stream);
        std::vector<std::byte> values(span*(sizeof(uint16_t)+sizeof(float))+k*dim*sizeof(float));
        download(values.data(),mid.p,span*sizeof(uint16_t));
        download(values.data()+span*sizeof(uint16_t),part.p,span*sizeof(float));
        download(values.data()+span*(sizeof(uint16_t)+sizeof(float)),out.p,k*dim*sizeof(float));
        for (size_t i = span*(sizeof(uint16_t)+sizeof(float)); i < values.size(); i += sizeof(float)) {
            float value;
            std::memcpy(&value,values.data()+i,sizeof(value));
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite mixed-grid reduction");
        }
        return values;
    };
    auto ref = run(false);
    if (ref != run(true)) throw std::runtime_error("mixed-grid output mismatch");
    auto full = run(false,true);
    if (full != run(true,true)) throw std::runtime_error("narrow prefill output mismatch");
}

// Sparse ranks in each of four old tiles. At least one full 8-way
// packet, narrow tails, genuinely empty tokens, and a partial last job.
static void check_live(const QuantExpertView* table, const uint8_t* types, hipStream_t stream, bool full) {
    using namespace hy4::prefill;
    constexpr int n = device_rows, arena = 2*packed_routes*dim;
    std::vector<int> ids(n*routes);
    std::vector<float> x(n*dim), gains(n*routes);
    for (int i = 0; i < n*dim; ++i) x[i] = std::sin(i*.00137f)*.125f;
    for (int t = 0; t < n; ++t) {
        if (!full && t%31 == 11) continue;
        for (int e = 0; e < max_batch; ++e) {
            if (full ? e >= 5 : (e >= 6 ? t >= e-3 : (t+e*3)%13 > e)) continue;
            int r = t*routes+(7*t+5*e)%routes;
            ids[r] = e;
            gains[r] = (e+1)*.025f;
        }
    }
    auto owner = Schedule::prefix(max_batch,0);
    Schedule old(n,ids.data(),owner,Policy::cpu,false,gains.data(),true,true);
    Schedule packed(n,ids.data(),owner,Policy::cpu,false,gains.data(),true,true,true);
    const auto& live = packed.local;
    if (!live.packed() || live.hits != old.local.hits || live.separate != int(old.local.jobs.size()) ||
        (full ? live.hits != 5120 : !live.narrow[0] || live.jobs.size() >= old.local.jobs.size()))
        throw std::runtime_error("live fixture");
    Floats dx(n*dim), dg(n*routes), buf(arena+16), out(n*dim);
    Buffer<Job> jobs(n*routes);
    Buffer<uint32_t> rows(n);
    upload(dx.p,x.data(),x.size()*sizeof(float));
    upload(dg.p,gains.data(),gains.size()*sizeof(float));
    auto run = [&](bool compact) {
        const auto& list = compact ? live.jobs : old.local.jobs;
        upload(jobs.p,list.data(),list.size()*sizeof(Job));
        upload(rows.p,live.rows.data(),n*sizeof(uint32_t));
        HY4_HIP(hipMemsetAsync(buf.p,255,(arena+16)*sizeof(float),stream));
        HY4_HIP(hipMemsetAsync(out.p,255,n*dim*sizeof(float),stream));
        MoE p{nullptr,jobs.p,dx.p,dg.p,buf.p,buf.p+packed_routes*dim,out.p,
              nullptr,nullptr,table,{types[0],types[1],types[2]}};
        if (compact) {
            p.batch = n;
            if (full) {
                // One float short must reject before publishing any work.
                try {
                    gpu_quant_live(p,int(list.size()),live.narrow[0],live.hits,rows.p,arena-1,stream);
                    throw std::runtime_error("accepted undersized live arena");
                } catch (const std::invalid_argument&) {}
            }
            gpu_quant_live(p,int(list.size()),live.narrow[0],live.hits,rows.p,arena,stream);
        } else {
            p.batch = tile_rows;
            int done = 0;
            for (int i = 0; i < n/tile_rows; ++i) {
                int count = old.local.ends[i]-done;
                HY4_HIP(hipMemsetAsync(p.part,0,packed_routes*dim*sizeof(float),stream));
                gpu_quant_tiles(p,count,stream,old.local.narrow[i]);
                gpu_reduce(p,tile_rows,stream);
                p.jobs += count; p.x += tile_rows*dim; p.gains += packed_routes;
                p.out += tile_rows*dim;
                done += count;
            }
        }
        sync(stream);
        uint32_t guard[16];
        download(guard,buf.p+arena,sizeof guard);
        for (auto word : guard) if (word != ~0u) throw std::runtime_error("live bounds");
        std::vector<float> y(n*dim);
        download(y.data(),out.p,y.size()*sizeof(float));
        for (float v : y) if (!std::isfinite(v)) throw std::runtime_error("nonfinite live output");
        return y;
    };
    auto ref = run(false), dense = run(true);
    if (std::memcmp(ref.data(),dense.data(),ref.size()*sizeof(float)))
        throw std::runtime_error("live output mismatch");
}

int main(int argc, char** argv) try {
    if (argc != 5) { std::fprintf(stderr,"usage: check_quant MODEL LAYER EXPERT DEVICE\n"); return 2; }
    Catalog c(argv[1]);
    int layer = std::atoi(argv[2]), expert = std::atoi(argv[3]);
    if (!c.compact_experts() || expert < 0 || expert >= experts) return 2;
    auto qt = c.expert_qtype(layer);
    const Tensor* ts[3];
    for (int p = 0; p < 3; ++p) ts[p] = &c.at(Catalog::expert_quant_name(layer,p));
    size_t stride[3] = {ts[0]->bytes/experts, ts[1]->bytes/experts, ts[2]->bytes/experts};
    const int base = std::min(expert,experts-max_batch);
    std::vector<std::vector<std::byte>> host(3);
    for (int p = 0; p < 3; ++p) {
        const size_t bytes = stride[p]*max_batch;
        host[p].resize(bytes);
        size_t cap = ((bytes+page-1)/page+1)*page;
        void* buf = std::aligned_alloc(page,cap);
        if (!buf) throw std::bad_alloc();
        auto data = ts[p]->file->read(ts[p]->offset + size_t(base)*stride[p], bytes, buf, cap);
        std::memcpy(host[p].data(),data,bytes);
        std::free(buf);
    }
    int device=std::atoi(argv[4]); HY4_HIP(hipSetDevice(device));
    Buffer<uint8_t> dg(host[0].size()), du(host[1].size()), dd(host[2].size());
    upload(dg.p,host[0].data(),host[0].size());
    upload(du.p,host[1].data(),host[1].size());
    upload(dd.p,host[2].data(),host[2].size());
    const int off = expert-base;
    auto ptr = [&](int i) { return reinterpret_cast<const uint8_t*>(host[i].data())+off*stride[i]; };
    QuantExpertView hv{ptr(0),ptr(1),ptr(2)}, table[max_batch];
    for (int i = 0; i < max_batch; ++i)
        table[i] = {dg.p+i*stride[0],du.p+i*stride[1],dd.p+i*stride[2]};
    Buffer<QuantExpertView> dv(max_batch);
    upload(dv.p,table,sizeof table);
    Queue q(device);
    check_mixed(dv.p,qt.data(),q.s);
    check_live(dv.p,qt.data(),q.s,false);
    check_live(dv.p,qt.data(),q.s,true);
    std::printf("mixed-grid exact device=%d layer=%d prefill=exact live=exact\n",device,layer);
    for (int batch = 1; batch <= max_batch; ++batch) {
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
        MoE gm{nullptr,djobs.p,dx.p,dgains.p,dmid.p,dpart.p,dout.p,nullptr,nullptr,dv.p+off,{qt[0],qt[1],qt[2]}};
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
