// Exercise the real host schedule, bank packing, offsets, reuse and newline
// insertion without ROCm. Only operator launches are delegated to CPU Torch.
#include "vit_schedule.hpp"
#include <vector>

using namespace hy4::vision;
namespace {
using Kernel = int (*)(const char*, const float*, const void*, const void*, float*, int, int, int);
struct Replay {
    Kernel kernel;
    bool busy[2]{};
    void acquire(int slot) {
        if (busy[slot]) throw std::logic_error("busy bank");
        busy[slot] = true;
    }
    void upload(int, const Bank& bank) { std::memcpy(const_cast<uint16_t*>(bank.device),bank.host,bank.used*2); }
    void done(int slot) { busy[slot] = false; }
    void finish() {
        if (busy[0] || busy[1]) throw std::logic_error("bank leak");
    }
    void input(float* dst, const float* src, int n) { std::memcpy(dst,src,n*4); }
    void download(float* dst, const float* src, int n) { input(dst,src,n); }
    void call(const char* op, const float* x, const void* w, const void* b, float* y,
              int m, int k, int n = 0) {
        if (kernel(op,x,w,b,y,m,k,n)) throw std::runtime_error(op);
    }
    void linear(const float* x, Affine w, float* y, int m, int k, int n,
                bool add = false, bool gelu = false) {
        call(add ? "add" : gelu ? "gelu" : "linear",x,w.weight,w.bias,y,m,k,n);
    }
    void keys(const float* a, Affine key, Affine val, float* k, float* v,
              float*, int i, int m, int) {
        linear(a,key,k+i*dim,m,dim,dim);
        linear(a,val,v+i*dim,m,dim,dim);
    }
    void norm(const float* x, Affine w, float* y, int m) {
        call("norm",x,w.weight,w.bias,y,m,dim);
    }
    void position(float* x, BF table, Grid g) { call("pos",x,table,nullptr,x,g.h,g.w); }
    void attention(const float* q, const float* k, const float* v, float* y, int m, int n) {
        call("sdpa",q,k,v,y,m,n);
    }
    void gather(const float* x, float* y, Grid g) {
        for (int row = 0; row < g.n()/4; ++row) {
            int first = 2*((row/(g.w/2))*g.w+row%(g.w/2));
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < 4; ++j)
                    y[row*merged+4*i+j] = x[(first+j/2*g.w+j%2)*dim+i];
        }
    }
};
}

extern "C" size_t hy4_vit_bytes(int h, int w) { return Grid{h,w}.bytes(); }

extern "C" HY4_VIT_API int hy4_vit_replay(const Request* r, Kernel kernel) try {
    check(*r);
    std::vector<unsigned char> arena(r->grid.bytes()+128,0x5a);
    std::vector<uint16_t> pinned((even+odd)/2);
    Replay op{kernel};
    run(op,*r,arena.data(),pinned.data());
    return std::all_of(arena.end()-128,arena.end(),[](auto v) { return v == 0x5a; }) ? 0 : 1;
} catch (const std::exception&) {
    return 1;
}
