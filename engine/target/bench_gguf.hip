#include "device.hpp"
#include "../core/hip_util.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <type_traits>

using namespace hy4;

// ---------------- original W4 project kernel (unchanged reference) ----------------
namespace w4ref {
#include "w4.inc"
void launch(MoE p, int first, int count, int batch, bool down, hipStream_t s) {
    dim3 grid(dim*lanes/threads, count);
    if (!down) {
        if (batch == 1) project<1,false><<<grid,threads,0,s>>>(p,first);
        else if (batch == 2) project<2,false><<<grid,threads,0,s>>>(p,first);
        else if (batch == 4) project<4,false><<<grid,threads,0,s>>>(p,first);
        else project<8,false><<<grid,threads,0,s>>>(p,first);
    } else {
        if (batch == 1) project<1,true><<<grid,threads,0,s>>>(p,first);
        else if (batch == 2) project<2,true><<<grid,threads,0,s>>>(p,first);
        else if (batch == 4) project<4,true><<<grid,threads,0,s>>>(p,first);
        else project<8,true><<<grid,threads,0,s>>>(p,first);
    }
}
} // namespace w4ref


#include "planes.inc"

// Exercise every finite binary16 global scale, including subnormals,
// signed zero and products that overflow on rounding. Each lane pair
// covers four of the 16 different Q2_K scale/minimum bytes. Compare
// against the original float multiply -> half conversion, not against
// another batch shape using the same unpacker.
__global__ void check_q2_scales(unsigned* mismatches) {
    const unsigned h = blockIdx.x*blockDim.x+threadIdx.x;
    if ((h & 0x7c00u) == 0x7c00u) return;
    const unsigned m = h ^ 0x83ffu;
    const float d = __half2float(__ushort_as_half(h));
    const float dm = __half2float(__ushort_as_half(m));
    uint8_t block[84];
    for (int i = 0; i < 16; ++i) block[i] = (i*17) ^ ((h&15)*16);
    for (int i = 0; i < 64; ++i) block[16+i] = 0xe4 ^ ((i&3)*0x55);
    block[80] = h; block[81] = h>>8;
    block[82] = m; block[83] = m>>8;
    for (int lane = 0; lane < 8; lane += 2) {
        QPack w[4];
        q_planes<int(GQuant::Q2_K)>(block,lane,w);
        for (int j = 0; j < 4; ++j) {
            unsigned s = block[(lane/4)*8+2*j+(lane%4)/2];
            auto scale = __float2half2_rn(d*float(s&15));
            auto bias = __float2half2_rn(-dm*float(s>>4));
            for (int k = 0; k < 4; ++k) {
                int i = 16+lane*8+k*2;
                auto a = __floats2half2_rn((block[i]>>(2*j))&3,(block[i+1]>>(2*j))&3);
                auto ref = __hfma2(a,scale,bias);
                if (qh_u32(w[j].v[k]) != qh_u32(ref)) atomicAdd(mismatches,1u);
            }
        }
    }
}

template<int B,bool D,int T> void go(MoE m,int jobs,hipStream_t s,int dev){
    constexpr int L=8;
    constexpr int R=D?2:1;
    project_planes<R,B,D,T><<<dim3(dim*L/(128*R),jobs),128,0,s>>>(m,0);
}
void launch_q(MoE m,int jobs,int batch,int t,bool d,hipStream_t s,int dev){
#define Q(B,T) if(t==T && batch==B){if(d)go<B,true,T>(m,jobs,s,dev);else go<B,false,T>(m,jobs,s,dev);return;}
 Q(1,1) Q(1,2) Q(2,1) Q(2,2) Q(4,1) Q(4,2) Q(8,1) Q(8,2)
#undef Q
}
static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    size_t n = f.tellg(); f.seekg(0); std::vector<uint8_t> b(n); f.read((char*)b.data(), n); if (!f) throw std::runtime_error("short fixture"); return b;
}

static float fp(const uint8_t* p){ _Float16 v; memcpy(&v,p,2); return float(v); }
static float refdot(const uint8_t* p,int t,const float* x){
    double a=0;
    for(int k=0;k<dim;k++){
        int i=k%256, g=i/16; const auto q=p+(k/256)*(t==1?84:110);
        int z=(q[(t==1?16:32)+i/128*32+i%32]>>(2*(i/32%4)))&3;
        float w;
        if(t==1) w=fp(q+80)*(q[g]&15)*z-fp(q+82)*(q[g]>>4);
        else { int sc=((q[96+g%8]>>(4*(g/8)))&15)+16*((q[104+g%4]>>(2*(g/4)))&3)-32;
               w=fp(q+108)*sc*(z-((q[i%32]>>(i/32))&1?0:4)); }
        a+=double(w)*x[k];
    } return a;
}
int main(int argc, char** argv) {
    int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    int jobs = argc>3 ? atoi(argv[3]) : 64;
    const int batch = argc > 2 ? std::atoi(argv[2]) : 8;
    if(jobs<1 || jobs>64 || (batch!=1 && batch!=2 && batch!=4 && batch!=8)) return 2;
    HY4_HIP(hipSetDevice(dev));
    HY4_HIP(hipFree(nullptr));
    unsigned *errors, count;
    HY4_HIP(hipMalloc(&errors,sizeof(unsigned)));
    HY4_HIP(hipMemset(errors,0,sizeof(unsigned)));
    check_q2_scales<<<256,256>>>(errors);
    HY4_HIP(hipGetLastError());
    HY4_HIP(hipMemcpy(&count,errors,sizeof(count),hipMemcpyDeviceToHost));
    HY4_HIP(hipFree(errors));
    if (count) {
        std::fprintf(stderr,"device=%d Q2_K mismatch in %u half pairs\n",dev,count);
        return 6;
    }
    const size_t q_rows_gate = 1536, q_gate_bytes = q_rows_gate * 504, q_gate_bytes3 = q_rows_gate * 660;
    std::vector<uint8_t> qbuf[2][3];
    size_t qper[2][3];
    for (int t=0;t<2;t++) {
        const char* tn = t==0?"Q2":"Q3";
        for (int p=0;p<3;p++) {
            const char* pn = p==0?"gate":p==1?"up":"down";
            qbuf[t][p] = read_file(std::string("./")+tn+"_"+pn+".bin");
            qper[t][p] = qbuf[t][p].size()/64;
            if (qbuf[t][p].size()!=64*(t?q_gate_bytes3:q_gate_bytes)) return 3;
        }
    }
    // Device quant buffers and view table
    void* dq[2][3];
    for (int t=0;t<2;t++) for (int p=0;p<3;p++) {
        HY4_HIP(hipMalloc(&dq[t][p], qbuf[t][p].size()));
        HY4_HIP(hipMemcpy(dq[t][p], qbuf[t][p].data(), qbuf[t][p].size(), hipMemcpyHostToDevice));
    }
    QuantExpertView* dqv[2];
    for (int t=0;t<2;t++) {
        std::vector<QuantExpertView> hv(64);
        for (int e=0;e<64;e++) {
            hv[e].gate = (const uint8_t*)dq[t][0] + e*qper[t][0];
            hv[e].up   = (const uint8_t*)dq[t][1] + e*qper[t][1];
            hv[e].down = (const uint8_t*)dq[t][2] + e*qper[t][2];
        }
        HY4_HIP(hipMalloc(&dqv[t], 64*sizeof(QuantExpertView)));
        HY4_HIP(hipMemcpy(dqv[t], hv.data(), 64*sizeof(QuantExpertView), hipMemcpyHostToDevice));
    }
    // W4 synthetic panels: 64 zero/patterned experts. 0x3c gives finite scales.
    void* dw4;
    size_t w4bytes = 64*sizeof(Expert);
    HY4_HIP(hipMalloc(&dw4, w4bytes));
    HY4_HIP(hipMemset(dw4, 0x3c, w4bytes));
    std::vector<ExpertView> wv(64);
    for (int e=0;e<64;e++) {
        Expert* ex = (Expert*)dw4 + e;
        wv[e] = {ex->gu, ex->gu_scale, ex->down, ex->down_scale};
    }
    ExpertView* dwv;
    HY4_HIP(hipMalloc(&dwv, 64*sizeof(ExpertView)));
    HY4_HIP(hipMemcpy(dwv, wv.data(), 64*sizeof(ExpertView), hipMemcpyHostToDevice));
    // Inputs: 64 jobs, each count=batch, disjoint routes; enough unique routes for count1 too.
    const int tokens = 64;
    const int n_routes = tokens*routes;
    std::vector<Job> hjobs(jobs);
    for (int j=0;j<jobs;j++) {
        hjobs[j] = {};
        hjobs[j].expert = j % 64;
        hjobs[j].count = batch;
        for (int b=0;b<batch;b++) hjobs[j].route[b] = (j/routes*batch + b)*routes + j%routes;
    }
    Job* djobs; HY4_HIP(hipMalloc(&djobs, jobs*sizeof(Job)));
    HY4_HIP(hipMemcpy(djobs, hjobs.data(), jobs*sizeof(Job), hipMemcpyHostToDevice));
    float *dx, *dmid, *dpart;
    HY4_HIP(hipMalloc(&dx, tokens*dim*sizeof(float)));
    __half *dxh, *dxmh;
    HY4_HIP(hipMalloc(&dxh, tokens*dim*sizeof(__half)));
    HY4_HIP(hipMalloc(&dxmh, n_routes*dim*sizeof(__half)));
    HY4_HIP(hipMalloc(&dmid, n_routes*dim*sizeof(float)));
    HY4_HIP(hipMalloc(&dpart, n_routes*dim*sizeof(float)));

    hipStream_t s; HY4_HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    hipEvent_t a,b; HY4_HIP(hipEventCreate(&a)); HY4_HIP(hipEventCreate(&b));
    std::vector<float> x(tokens*dim), mid(n_routes*dim), output(mid.size());
    auto init=[&](std::vector<float>& v, float* f, __half* h) {
        std::vector<__half> q(v.size()); unsigned seed=137;
        for(size_t i=0;i<v.size();i++){seed=1664525*seed+1013904223; v[i]=(int(seed>>20)-2048)/4096.f; q[i]=__float2half(v[i]);}
        HY4_HIP(hipMemcpyAsync(f,v.data(),v.size()*4,hipMemcpyHostToDevice,s));
        HY4_HIP(hipMemcpyAsync(h,q.data(),v.size()*2,hipMemcpyHostToDevice,s)); HY4_HIP(hipStreamSynchronize(s));
    };
    init(x,dx,dxh); init(mid,dmid,dxmh);
    MoE m{}; m.jobs=djobs; m.x=dx; m.mid=dmid; m.part=dpart; m.views=dwv;
    m.xh=(uint16_t*)dxh; m.midh=(uint16_t*)dxmh; m.batch=tokens;
    auto run=[&](int t,bool down){
        if(!t) return w4ref::launch(m,0,jobs,batch,down,s);
        m.qviews=dqv[t-1];
        launch_q(m,jobs,batch,t,down,s,dev);
    };
    for(int i=0;i<100;i++) for(int t:{0,1,2}) run(t,false);
    HY4_HIP(hipGetLastError()); HY4_HIP(hipStreamSynchronize(s));
    printf("dev=%d B=%d jobs=%d",dev,batch,jobs);
    for(bool down:{false,true}) {
        if(down) init(mid,dmid,dxmh);
        for(int t:{0,1,2}){
            float* dst=down?dpart:dmid; bool packed=t && !down; void* target=packed?(void*)dxmh:(void*)dst;
            HY4_HIP(hipMemsetAsync(target,255,mid.size()*(packed?2:4),s)); run(t,down);
            HY4_HIP(hipGetLastError()); HY4_HIP(hipStreamSynchronize(s));
            if(packed){ std::vector<_Float16> h(mid.size());
                HY4_HIP(hipMemcpy(h.data(),target,mid.size()*2,hipMemcpyDeviceToHost));
                std::copy(h.begin(),h.end(),output.begin());
            } else HY4_HIP(hipMemcpy(output.data(),dst,mid.size()*4,hipMemcpyDeviceToHost));
            for(int j=0;j<jobs;j++) for(int z=0;z<batch;z++){
                int r=hjobs[j].route[z];
                for(int i=0;i<dim;i++) if(!std::isfinite(output[r*dim+i])) return 4;
                if(!t || (j && j!=jobs-1 && j!=jobs/2)) continue;
                for(int row:{0,1,19,93,599,1028,1535}) {
                    auto dot=[&](int l){return refdot(qbuf[t-1][l].data()+j*qper[t-1][l]+row*(t==1?504:660),t,down?&mid[r*dim]:&x[r/routes*dim]);};
                    float y=down?dot(2):fminf(dot(0),10.f);
                    if(!down)y=y/(1.f+expf(-y))*std::clamp(dot(1),-10.f,10.f);
                    float v=output[r*dim+row];
                    if(!(fabsf(v-y)<0.003f+0.008f*fabsf(y))){fprintf(stderr,"FAIL t%d d%d job%d r%d row%d %g vs %g\n",t,down,j,r,row,v,y);return 5;}
                }
            }
            int n=30; double us[5];
            for(int i=0;i<5;i++){
                HY4_HIP(hipEventRecord(a,s));
                for(int k=0;k<n;k++)run(t,down);
                HY4_HIP(hipGetLastError()); HY4_HIP(hipEventRecord(b,s)); HY4_HIP(hipEventSynchronize(b));
                float ms; HY4_HIP(hipEventElapsedTime(&ms,a,b)); us[i]=ms*1000./n;
            }
            std::sort(us,us+5); double bytes=(t?qper[t-1][0]:sizeof(Expert)/3)*jobs*(down?1:2);
            printf(" %s%s %.1f/%.1f",t==0?"W4":t==1?"Q2":"Q3",down?"D":"U",us[2],bytes/(us[2]*1000));
        }
    } puts("");
}
