#include "../kernels/device.hpp"
#include "../core/expert_morph.hpp"
#include "ops.hpp"
#include "state.hpp"
#include <cfloat>

namespace hy4::target {
namespace {
// Eight independent logical subwaves on both Wave32 and Wave64.
__device__ GreedyKey wave_max(GreedyKey key) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        auto other = __shfl_down(static_cast<unsigned long long>(key),d,32);
        if (other > key) key = other;
    }
    return key;
}

template<bool Final>
__global__ void greedy_reduce(const float* logits, const GreedyKey* tiles, GreedyKey* out) {
    __shared__ GreedyKey partial[8];
    int row = blockIdx.y, t = threadIdx.x;
    GreedyKey key = 0;
    if constexpr (Final) {
        if (t < greedy_tiles) key = tiles[row*greedy_tiles+t];
    } else {
        for (int id = blockIdx.x*256+t; id < vocab; id += 256*greedy_tiles) {
            auto k = greedy_key(__float_as_uint(logits[row*vocab+id]),id);
            if (k > key) key = k;
        }
    }
    key = wave_max(key);
    if (!(t%32)) partial[t/32] = key;
    __syncthreads();
    if (t < 32) {
        key = wave_max(t < 8 ? partial[t] : 0);
        if (!t) out[row*gridDim.x+blockIdx.x] = key;
    }
}

__global__ void lookup(BF table, Tokens ids, float* streams, int pos, int* position,
                       const float* image, int first) {
    if (position && !blockIdx.x && !blockIdx.y && !threadIdx.x) *position = pos;
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    float x = image && ids.id[b] == 120120 ? image[(b-first)*width+i] : bf(table[ids.id[b]*width+i]);
    for (int j = 0; j < 4; ++j) streams[(b*4+j)*width+i] = x;
}

// B25 transports the original BF16 row, not four copies of its FP32 expansion.
__global__ void gather(BF table, Tokens ids, uint16_t* rows, int pos, int* position) {
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    if (!b && !i) *position = pos;
    rows[b*width+i] = table[ids.id[b]*width+i];
}

__global__ void expand(BF rows, Tokens ids, float* streams, int pos, int* position,
                       const float* image, int first) {
    int b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    if (!b && !i) *position = pos;
    float x = image && ids.id[b] == 120120 ? image[(b-first)*width+i] : bf(rows[b*width+i]);
    for (int j = 0; j < 4; ++j) streams[(b*4+j)*width+i] = x;
}

// A proposal more than five nats below the local maximum is unlikely
// under the proxy. This is a pruning heuristic, never an acceptance test.
__global__ void screen_rows(const float* logits, Tokens ids, unsigned* rejected) {
    int b = blockIdx.x, t = threadIdx.x;
    auto row = logits+b*vocab;
    float candidate = row[ids.id[b+1]];
    unsigned mask = 0;
    for (int j = t; j < vocab; j += blockDim.x) {
        if (!isfinite(row[j])) mask |= screen_invalid;
        if (row[j] > candidate+5.f) mask |= 1u<<b;
    }
    if (mask) atomicOr(rejected,mask);
}

// Advisory counts only: selection and combination still run through
// the normal router. This stream writes no host memory during decode.
__global__ void count_routes(const float* logits, RouterTap tap) {
    __shared__ float scores[experts];
    int e = threadIdx.x;
    float s = sigmoid(logits[blockIdx.x*experts+e])+tap.bias[e];
    scores[e] = s;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < experts && rank < routes; ++i)
        rank += scores[i] > s || (scores[i] == s && i < e);
    if (rank < routes) atomicAdd(tap.hits+e,1u);
}

// Each subwave loads a full 128-channel stripe. Reuse it across verify slots.
template<int B, bool Exact = true>
__global__ void project(BF w, const float* x, float* y, int rows, int cols, int k, BF bias) {
    int lane = threadIdx.x%32, r = blockIdx.x*8+threadIdx.x/32;
    x += blockIdx.y*B*cols;
    y += blockIdx.y*B*rows;
    k -= blockIdx.y*B;
    float acc[B]{};
    auto words = reinterpret_cast<const uint2*>(w + r*cols);
    for (int i = lane; i < cols/4; i += 32) {
        auto p = words[i];
        float a = bf(p.x), b = bf(p.x>>16), c = bf(p.y), d = bf(p.y>>16);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (!Exact && t >= k) break;
            auto v = reinterpret_cast<const float4*>(x+t*cols)[i];
            acc[t] = fmaf(a,v.x,fmaf(b,v.y,fmaf(c,v.z,fmaf(d,v.w,acc[t]))));
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        if (!Exact && t >= k) break;
        float z = sum<32>(acc[t]);
        if (!lane) y[t*rows+r] = bias ? z+bf(bias[r]) : z;
    }
}

__device__ float reduce(float x) {
    __shared__ float part[8];
    int lane = threadIdx.x%32;
    float a = sum<32>(x);
    if (!lane) part[threadIdx.x/32] = a;
    __syncthreads();
    float total = sum<32>(lane < 8 ? part[lane] : 0.f);
    __syncthreads();
    return __shfl(total,0,32);
}

__global__ void normalize(float* data, BF w, int cols, int stride, float eps, const float* residual) {
    int base = blockIdx.x*stride;
    auto x = data + base;
    float ss = 0;
    for (int i = threadIdx.x; i < cols; i += 256) {
        float v = x[i];
        if (residual) x[i] = v += residual[base+i];
        ss = fmaf(v,v,ss);
    }
    float inv = rsqrtf(reduce(ss)/cols+eps);
    for (int i = threadIdx.x; i < cols; i += 256) x[i] = (x[i]*inv)*bf(w[i]);
}

__global__ void rotary(float* x, int channels, const float* table) {
    int t = threadIdx.x;
    auto pair = x+((blockIdx.y*gridDim.x+blockIdx.x)+1)*channels-64+2*t;
    auto rot = table+blockIdx.y*64+t;
    float a = pair[0], b = pair[1];
    pair[0] = a*rot[0]-b*rot[32];
    pair[1] = b*rot[0]+a*rot[32];
}

// K=1 SWA: graph arguments cannot contain the original absolute row.
__global__ void stage_swa(float* q, const float* kv, float* cache, const float* angles,
                          const int* position) {
    int pos = *position, h = blockIdx.x, t = threadIdx.x;
    if (h > 64) {
        int d = (h-65)*32+t;
        cache[pos*576+d] = kv[d];
        return;
    }
    auto in = h == 64 ? kv+512+2*t : q+h*256+192+2*t;
    auto out = h == 64 ? cache+pos*576+512+2*t : q+h*256+192+2*t;
    auto rot = angles+pos*64+t;
    float a = in[0], b = in[1];
    out[0] = a*rot[0]-b*rot[32];
    out[1] = b*rot[0]+a*rot[32];
}

__global__ void activate(float* gate, const float* up) {
    int i = blockIdx.x*256+threadIdx.x;
    float g = gate[i];
    gate[i] = g*sigmoid(g)*up[i];
}

__global__ void add_memory(float* streams, float* delta, const float* key, const float* value,
                           BF query_norm, BF scale, int branch, int start, int end) {
    if (int(blockIdx.x) >= start && int(blockIdx.x) < end) {
        for (int i = threadIdx.x; i < width; i += 256)
            delta[(blockIdx.x*4+branch)*width+i] = 0;
        return;
    }
    auto x = streams+(blockIdx.x*4+branch)*width;
    auto out = delta+(blockIdx.x*4+branch)*width;
    int base = blockIdx.x*width;
    float ss = 0;
    for (int i = threadIdx.x; i < width; i += 256) ss = fmaf(x[i],x[i],ss);
    float inv = rsqrtf(reduce(ss)/width+FLT_EPSILON);
    float dot = 0;
    for (int i = threadIdx.x; i < width; i += 256)
        dot = fmaf((x[i]*inv)*bf(query_norm[i]), key[base+i], dot);
    float z = reduce(dot)*rsqrtf(float(width));
    float g = sigmoid(z == 0.f ? 0.f : copysignf(sqrtf(fmaxf(fabsf(z),1.e-6f)),z));
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = value[base+i];
        out[i] = g*v+bf(scale[i])*v;
        x[i] += out[i];
    }
}
} // namespace

void greedy_reduce_rows(const float* logits, GreedyKey* tiles, GreedyKey* out, int k, Stream s) {
    static_assert(greedy_tiles <= 256 && sizeof(GreedyKey)*max_batch < 256);
    greedy_reduce<false><<<dim3(greedy_tiles,k),256,0,s>>>(logits,nullptr,tiles);
    greedy_reduce<true><<<dim3(1,k),256,0,s>>>(nullptr,tiles,out);
}

void lookup_rows(BF table, Tokens ids, uint16_t* rows, int k, Stream s, int pos, int* position) {
    gather<<<dim3(width/256,k),256,0,s>>>(table,ids,rows,pos,position);
}
void expand_rows(BF rows, Tokens ids, float* streams, int k, Stream s, int pos, int* position,
                 const float* image, int first) {
    expand<<<dim3(width/256,k),256,0,s>>>(rows,ids,streams,pos,position,image,first);
}
void screen_mask(const float* logits, Tokens ids, unsigned* rejected, int k, Stream s) {
    auto rc = hipMemsetAsync(rejected,0,sizeof(unsigned),s);
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    screen_rows<<<k,256,0,s>>>(logits,ids,rejected);
}
void embed(BF table, Tokens ids, float* streams, int k, Stream s, int pos, int* position,
           const float* image, int first) {
    lookup<<<dim3(width/256,k),256,0,s>>>(table,ids,streams,pos,position,image,first);
}
void swa_rope(float* q, const float* kv, float* cache, const float* angles,
              const int* position, Stream s) {
    stage_swa<<<65+512/32,32,0,s>>>(q,kv,cache,angles,position);
}
void bf_linear(BF w, const float* x, float* y, int rows, int cols, int k, Stream s, BF bias) {
    if (rows%8 || cols%128) throw std::invalid_argument("BF16 projection shape");
    // Decode verification is never wider than eight. Specialize the
    // live width so short proposals do not reserve eight accumulators
    // and test the tail inside every 128-channel stripe.
    switch (k) {
    case 1: project<1><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 2: project<2><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 3: project<3><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 4: project<4><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 5: project<5><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 6: project<6><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 7: project<7><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    case 8: project<8><<<rows/8,256,0,s>>>(w,x,y,rows,cols,k,bias); break;
    default: project<8,false><<<dim3(rows/8,(k+7)/8),256,0,s>>>(w,x,y,rows,cols,k,bias);
    }
    if (rows == experts && cols == width) {
        auto tap = router_tap(w);
        if (tap.hits) count_routes<<<k,experts,0,s>>>(y,tap);
    }
}
void rms(float* data, BF w, int cols, int stride, int k, Stream s, float eps, const float* residual) {
    normalize<<<k,256,0,s>>>(data,w,cols,stride,eps,residual);
}
void rotate(float* data, int channels, int heads, const float* angles, int k, Stream s) {
    rotary<<<dim3(heads,k),32,0,s>>>(data,channels,angles);
}
void swiglu(float* gate, const float* up, int elements, Stream s) {
    activate<<<elements/256,256,0,s>>>(gate,up);
}
void inject(float* streams, float* delta, const float* key, const float* value,
            BF norm, BF scale, int branch, int k, Stream s, int start, int end) {
    add_memory<<<k,256,0,s>>>(streams,delta,key,value,norm,scale,branch,start,end);
}
} // namespace hy4::target
