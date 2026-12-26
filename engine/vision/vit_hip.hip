#include "vit_schedule.hpp"
#include "../core/hip_util.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <mutex>

namespace hy4::vision {
namespace {
__device__ float bf(uint16_t v) { return __uint_as_float(unsigned(v) << 16); }

// The AVX2 CPU oracle uses the Abramowitz-Stegun 7.1.26 approximation,
// not libm erf. The small, systematic tail difference accumulates over
// 27 residual blocks. Keep the polynomial and final affine fused.
__device__ inline float gelu_erf(float x) {
    float z = fabsf(x)*0.7071067811865475f;
    float t = __fdiv_rn(1.f,fmaf(0.3275911f,z,1.f));
    float p = fmaf(1.061405429f,t,-1.453152027f);
    p = fmaf(p,t,1.421413741f);
    p = fmaf(p,t,-0.284496736f);
    p = fmaf(p,t,0.254829592f);
    float e = fmaf(-p,t*expf(-z*z),1.f);
    return fmaf(0.5f*x,copysignf(e,x),0.5f*x);
}

constexpr int panel_k = 192; // AVX2 oracle's projection reduction block

#include "vit_wmma.hpp"

// The CPU patch convolution visits each pixel's three channels together,
// starting with bias. Keep its FP32 FMA order in both parity modes: rounding
// this first residual is amplified through all 27 transformer blocks.
__global__ __launch_bounds__(256) void embed(const float* x, Affine w, float* y, int m) {
    __shared__ float a[48][68], b[48][68];
    int t = threadIdx.x, r = t/16, c = t%16;
    int row = blockIdx.y*64, col = blockIdx.x*64;
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float bias = bf(w.bias[col+c+16*j]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][j] = bias;
    }
    // Read contiguous OIHW runs and transpose to HWC in LDS.
    for (int pixel = 0; pixel < 256; pixel += 16) {
        int i = t/4, j = t%4*4;
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int off = ch*256+pixel+j;
            float4 u{};
            if (row+i < m) u = *reinterpret_cast<const float4*>(x+(row+i)*patch+off);
            ushort4 v = *reinterpret_cast<const ushort4*>(w.weight+(col+i)*patch+off);
            int p = 3*j+ch;
            a[p][i] = u.x; a[p+3][i] = u.y; a[p+6][i] = u.z; a[p+9][i] = u.w;
            b[p][i] = bf(v.x); b[p+3][i] = bf(v.y); b[p+6][i] = bf(v.z); b[p+9][i] = bf(v.w);
        }
        __syncthreads();
        #pragma unroll 6
        for (int p = 0; p < 48; ++p) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int v = 0; v < 4; ++v)
                    acc[u][v] = fmaf(a[p][r+16*u],b[p][c+16*v],acc[u][v]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int src = row+r+16*i;
        if (src >= m) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[src*dim+col+c+16*j] = acc[i][j];
    }
}

// C[M,N] = A[M,K] W[N,K]^T. K is always a multiple of 16. Use 64x128
// blocks to fit a 4x8 partial and running sum without spilling on Wave64.
// The optional Wave64 DOT2 path rounds operand pairs, not accumulators.
template<bool Add, bool Gelu, bool Dot2>
__global__ __launch_bounds__(256) void product(const float* x, Affine w, float* y, int m, int k, int n) {
    __shared__ float left[16][68], right[16][132];
    int t = threadIdx.x, r = t/16, c = t%16;
    int row = blockIdx.y*64, col = blockIdx.x*128;
    float acc[4][8]{}, partial[4][8]{};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int dst = col+c+j*16;
        float bias = dst < n ? bf(w.bias[dst]) : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][j] = bias;
    }
    for (int base = 0; base < k; base += 16) {
        int i = t/4, j = t%4*4;
        float4 a{};
        if (row+i < m) a = *reinterpret_cast<const float4*>(x+(row+i)*k+base+j);
        left[j][i] = a.x; left[j+1][i] = a.y;
        left[j+2][i] = a.z; left[j+3][i] = a.w;
        #pragma unroll
        for (int part = 0; part < 128; part += 64) {
            int u = i+part;
            ushort4 b{};
            if (col+u < n) b = *reinterpret_cast<const ushort4*>(w.weight+(col+u)*k+base+j);
            right[j][u] = bf(b.x); right[j+1][u] = bf(b.y);
            right[j+2][u] = bf(b.z); right[j+3][u] = bf(b.w);
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < 16; d += Dot2 ? 2 : 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int a = r+i*16, b = c+j*16;
                    if constexpr (Dot2) {
#if defined(__gfx906__)
                        using Pair = _Float16 __attribute__((ext_vector_type(2)));
                        Pair u{_Float16(left[d][a]),_Float16(left[d+1][a])};
                        Pair v{_Float16(right[d][b]),_Float16(right[d+1][b])};
                        partial[i][j] = __builtin_amdgcn_fdot2(u,v,partial[i][j],false);
#endif
                    } else partial[i][j] = fmaf(left[d][a],right[d][b],partial[i][j]);
                }
            }
        }
        // Match the AVX2 oracle's K panels: bias plus the first dot,
        // followed by independently rounded panels and the final tail.
        if ((base+16)%panel_k == 0 || base+16 == k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] += partial[i][j];
                    partial[i][j] = 0;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int dst = col+c+j*16;
        if (dst >= n) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int src = row+r+i*16;
            if (src >= m) continue;
            float z = acc[i][j];
            if constexpr (Gelu) z = gelu_erf(z);
            if constexpr (Add) z += y[src*n+dst];
            y[src*n+dst] = z;
        }
    }
}

__device__ float reduce(float x) {
    __shared__ float sums[8];
    int t = threadIdx.x;
    #pragma unroll
    for (int d = 16; d; d /= 2) x += __shfl_xor(x,d,32);
    if (t%32 == 0) sums[t/32] = x;
    __syncthreads();
    x = sums[t%8];
    __syncthreads();
    #pragma unroll
    for (int d = 4; d; d /= 2) x += __shfl_xor(x,d,8);
    return x;
}

__global__ void normalize(const float* x, Affine w, float* y) {
    x += blockIdx.x*dim;
    y += blockIdx.x*dim;
    float mean = 0;
    if (w.bias) {
        for (int i = threadIdx.x; i < dim; i += 256) mean += x[i];
        mean = reduce(mean)/dim;
    }
    float ss = 0;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float d = x[i]-mean;
        ss = fmaf(d,d,ss);
    }
    float inv = rsqrtf(reduce(ss)/dim+1.e-5f);
    for (int i = threadIdx.x; i < dim; i += 256)
        y[i] = fmaf((x[i]-mean)*inv,bf(w.weight[i]),w.bias ? bf(w.bias[i]) : 0.f);
}

__device__ float source(int i, int size) {
    // Torch's same-size fast path also applies to just one unchanged axis.
    if (size == 128) return float(i);
    float scale = float(128.0/(size+0.1));
    return fmaxf(0.f,__fmul_rn(scale,i+0.5f)-0.5f);
}

__global__ void add_position(float* x, BF table, Grid g) {
    int row = blockIdx.x;
    float y = source(row/g.w,g.h), z = source(row%g.w,g.w);
    int top = int(y), left = int(z);
    int bottom = min(127,top+1), right = min(127,left+1);
    float fy = y-top, fx = z-left;
    // Channels-last bilinear interpolation rounds the four weights first.
    float tl = (1-fy)*(1-fx), tr = (1-fy)*fx, bl = fy*(1-fx), br = fy*fx;
    for (int i = threadIdx.x; i < dim; i += 256) {
        BF p = table+dim+i; // drop class row
        float pos = bl*bf(p[(bottom*128+left)*dim]);
        pos = fmaf(br,bf(p[(bottom*128+right)*dim]),pos);
        pos = fmaf(tr,bf(p[(top*128+right)*dim]),pos);
        pos = fmaf(tl,bf(p[(top*128+left)*dim]),pos);
        x[row*dim+i] += pos;
    }
}

__global__ void interleave(const float* x, float* y, int width) {
    int row = blockIdx.x;
    int first = 2*((row/(width/2))*width+row%(width/2));
    for (int i = threadIdx.x; i < dim; i += 256) {
        auto p = x+first*dim+i;
        reinterpret_cast<float4*>(y+row*merged)[i] =
            make_float4(p[0],p[dim],p[width*dim],p[(width+1)*dim]);
    }
}

// 64 queries x 32 keys per workgroup, 4x4 logits and 4x9 output values
// per thread. All lanes, including the tails, participate in every barrier.
// Groups of 8 lanes reduce within either a Wave32 or a Wave64.
__global__ __launch_bounds__(128) void sdpa(const float* q, const float* k, const float* v, float* y, int m, int n) {
    // Keys die before the value reduction. Reusing their LDS and keeping
    // probabilities in the producing subwave fits two blocks in 64 KiB.
    __shared__ float query[depth][65];
    union Tile { float key[depth][33], value[32][depth]; };
    __shared__ Tile kv;
    int t = threadIdx.x, lane = t%8, group = t/8;
    int start = blockIdx.x*64, h = blockIdx.y*depth;
    for (int z = t; z < 64*depth; z += 128) {
        int i = z/depth, d = z%depth;
        query[d][i] = start+i < m ? q[(start+i)*dim+h+d] : 0;
    }
    float peak[4], mass[4]{}, acc[4][9]{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) peak[i] = -INFINITY;
    for (int base = 0; base < n; base += 32) {
        for (int z = t; z < 32*depth; z += 128) {
            int j = z/depth, d = z%depth, off = (base+j)*dim+h+d;
            kv.key[d][j] = base+j < n ? k[off] : 0;
        }
        __syncthreads();
        float s[4][4]{};
        #pragma unroll 4
        for (int d = 0; d < depth; ++d) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    s[i][j] = fmaf(query[d][group+16*i],kv.key[d][lane+8*j],s[i][j]);
            }
        }
        __syncthreads();
        for (int z = t; z < 32*depth; z += 128) {
            int j = z/depth, d = z%depth;
            kv.value[j][d] = base+j < n ? v[(base+j)*dim+h+d] : 0;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float next = peak[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = base+lane+8*j < n ? s[i][j]*0.11785113019775792f : -INFINITY;
                next = fmaxf(next,s[i][j]);
            }
            #pragma unroll
            for (int d = 4; d; d /= 2) next = fmaxf(next,__shfl_xor(next,d,8));
            float scale = expf(peak[i]-next), sum = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p = expf(s[i][j]-next);
                s[i][j] = p;
                sum += p;
            }
            #pragma unroll
            for (int d = 4; d; d /= 2) sum += __shfl_xor(sum,d,8);
            mass[i] = mass[i]*scale+sum;
            peak[i] = next;
            #pragma unroll
            for (int d = 0; d < 9; ++d) acc[i][d] *= scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll 4
            for (int src = 0; src < 8; ++src) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float p = __shfl(s[i][j],src,8);
                    #pragma unroll
                    for (int d = 0; d < 9; ++d)
                        acc[i][d] = fmaf(p,kv.value[j*8+src][lane+8*d],acc[i][d]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = start+group+16*i;
        if (row < m) {
            #pragma unroll
            for (int d = 0; d < 9; ++d) y[row*dim+h+lane+8*d] = acc[i][d]/mass[i];
        }
    }
}

// One call owns all resources. A reader failure or cancellation can occur
// with the previous layer still in flight: drain both queues before freeing.
template<Math P, bool Dot2 = false>
struct Device {
    hipStream_t copy{}, compute{};
    hipEvent_t ready[2]{}, retired[2]{};
    bool submitted[2]{};
    unsigned char* arena = nullptr;
    uint16_t* pinned = nullptr;

    void open(size_t bytes) {
        HY4_HIP(hipStreamCreateWithFlags(&copy,hipStreamNonBlocking));
        HY4_HIP(hipStreamCreateWithFlags(&compute,hipStreamNonBlocking));
        for (int j = 0; j < 2; ++j) {
            HY4_HIP(hipEventCreateWithFlags(&ready[j],hipEventDisableTiming));
            HY4_HIP(hipEventCreateWithFlags(&retired[j],hipEventDisableTiming));
        }
        HY4_HIP(hipHostMalloc(reinterpret_cast<void**>(&pinned),even+odd,hipHostMallocDefault));
        size_t free, total;
        HY4_HIP(hipMemGetInfo(&free,&total));
        if (free < bytes+(768u<<20)) throw std::runtime_error("ViT VRAM reserve");
        HY4_HIP(hipMalloc(reinterpret_cast<void**>(&arena),bytes));
    }
    ~Device() {
        if (copy) (void)hipStreamSynchronize(copy);
        if (compute) (void)hipStreamSynchronize(compute);
        for (int j = 0; j < 2; ++j) {
            if (ready[j]) (void)hipEventDestroy(ready[j]);
            if (retired[j]) (void)hipEventDestroy(retired[j]);
        }
        if (copy) (void)hipStreamDestroy(copy);
        if (compute) (void)hipStreamDestroy(compute);
        if (arena) (void)hipFree(arena);
        if (pinned) (void)hipHostFree(pinned);
    }
    void acquire(int j) {
        if (submitted[j]) HY4_HIP(hipEventSynchronize(retired[j]));
    }
    void upload(int j, const Bank& bank) {
        HY4_HIP(hipMemcpyAsync(const_cast<uint16_t*>(bank.device),bank.host,bank.used*2,
                                hipMemcpyHostToDevice,copy));
        HY4_HIP(hipEventRecord(ready[j],copy));
        HY4_HIP(hipStreamWaitEvent(compute,ready[j],0));
    }
    void done(int j) {
        HY4_HIP(hipEventRecord(retired[j],compute));
        submitted[j] = true;
    }
    void finish() { HY4_HIP(hipStreamSynchronize(compute)); }
    void input(float* dst, const float* src, int count) {
        HY4_HIP(hipMemcpyAsync(dst,src,count*sizeof(float),hipMemcpyHostToDevice,compute));
    }
    void download(float* dst, const float* src, int count) {
        HY4_HIP(hipMemcpyAsync(dst,src,count*sizeof(float),hipMemcpyDeviceToHost,compute));
    }
    template<bool Add, bool Gelu>
    void project(const float* x, Affine w, float* y, int m, int k, int n) {
        if constexpr (P == Math::fp32) {
            dim3 blocks((n+127)/128,(m+63)/64);
            product<Add,Gelu,Dot2><<<blocks,256,0,compute>>>(x,w,y,m,k,n);
        } else {
            constexpr int side = matrix::side<P>;
            dim3 blocks((n+side-1)/side,(m+side-1)/side);
            matrix::linear<P,Add,Gelu><<<blocks,2*side,0,compute>>>(x,w,y,m,k,n);
        }
        HY4_HIP(hipGetLastError());
    }
    void linear(const float* x, Affine w, float* y, int m, int k, int n,
                bool add = false, bool gelu = false) {
        if (k == patch && (P == Math::fp32 || P == Math::fp16x2) && !Dot2) {
            static_assert(dim%64 == 0);
            embed<<<dim3(dim/64,(m+63)/64),256,0,compute>>>(x,w,y,m);
            HY4_HIP(hipGetLastError());
        } else if (add) project<true,false>(x,w,y,m,k,n);
        else if (gelu) project<false,true>(x,w,y,m,k,n);
        else project<false,false>(x,w,y,m,k,n);
    }
    void keys(const float* a, Affine key, Affine val, float* k, float* v,
              float* scratch, int i, int m, int n) {
        if constexpr (P == Math::fp32) {
            linear(a,key,k+i*dim,m,dim,dim);
            linear(a,val,v+i*dim,m,dim,dim);
        } else {
            // Reuse the unused MLP tile. Pack once, not per query wave.
            dim3 blocks((m+15)/16,heads);
            linear(a,key,scratch,m,dim,dim);
            matrix::pack<P,false><<<blocks,matrix::stride,0,compute>>>(
                scratch,reinterpret_cast<matrix::Frag*>(k),i,m,(n+15)/16);
            HY4_HIP(hipGetLastError());
            linear(a,val,scratch,m,dim,dim);
            matrix::pack<P,true><<<blocks,matrix::stride,0,compute>>>(
                scratch,reinterpret_cast<matrix::Frag*>(v),i,m,(n+15)/16);
            HY4_HIP(hipGetLastError());
        }
    }
    void norm(const float* x, Affine w, float* y, int m) {
        normalize<<<m,256,0,compute>>>(x,w,y);
        HY4_HIP(hipGetLastError());
    }
    void position(float* x, BF table, Grid g) {
        add_position<<<g.n(),256,0,compute>>>(x,table,g);
        HY4_HIP(hipGetLastError());
    }
    void gather(const float* x, float* y, Grid g) {
        interleave<<<g.n()/4,256,0,compute>>>(x,y,g.w);
        HY4_HIP(hipGetLastError());
    }
    void attention(const float* q, const float* k, const float* v, float* y, int m, int n) {
        if constexpr (P == Math::fp32)
            sdpa<<<dim3((m+63)/64,heads),128,0,compute>>>(q,k,v,y,m,n);
        else
            matrix::attention<P><<<dim3((m+15)/16,heads),32,0,compute>>>(
                q,reinterpret_cast<const matrix::Frag*>(k),reinterpret_cast<const matrix::Frag*>(v),y,m,n);
        HY4_HIP(hipGetLastError());
    }
};

template<Math P, bool Dot2 = false>
void execute(const Request& request) {
    Device<P,Dot2> op;
    op.open(request.grid.bytes());
    run(op,request,op.arena,op.pinned);
}
} // namespace
} // namespace hy4::vision

extern "C" size_t hy4_vit_bytes(int h, int w) {
    return hy4::vision::Grid{h,w}.bytes();
}

extern "C" int hy4_vit_encode(int device, const hy4::vision::Request* request,
                              char* error, size_t error_size) {
    return hy4_vit_encode_ex(device,int(hy4::vision::Math::fp32),request,error,error_size);
}

extern "C" int hy4_vit_encode_ex(int device, int math, const hy4::vision::Request* request,
                                 char* error, size_t error_size) try {
    using namespace hy4::vision;
    if (math < 0 || math > int(Math::fp16x2)) throw std::invalid_argument("ViT precision");
    if (!request || device < 0 || device > 1) throw std::invalid_argument("ViT request");
    check(*request);
    static std::mutex lease;
    std::unique_lock<std::mutex> lock(lease,std::try_to_lock);
    if (!lock) throw std::runtime_error("ViT already active");
    hy4::DeviceGuard guard;
    HY4_HIP(hipSetDevice(device));
    hipDeviceProp_t prop{};
    HY4_HIP(hipGetDeviceProperties(&prop,device));
    std::string arch = prop.gcnArchName;
    arch = arch.substr(0,arch.find(':'));
    if (arch == "gfx1201" && prop.warpSize == 32) {
        switch (Math(math)) {
        case Math::fp32: execute<Math::fp32>(*request); break;
        case Math::bf16: execute<Math::bf16>(*request); break;
        case Math::fp16: execute<Math::fp16>(*request); break;
        case Math::fp16x2: execute<Math::fp16x2>(*request); break;
        }
    } else if (arch == "gfx906" && prop.warpSize == 64) {
        if (Math(math) == Math::fp16) execute<Math::fp32,true>(*request);
        else execute<Math::fp32>(*request);
    } else throw std::runtime_error("unsupported ViT GPU: "+arch);
    return 0;
} catch (const std::exception& e) {
    if (error && error_size) std::snprintf(error,error_size,"%s",e.what());
    return 1;
}
