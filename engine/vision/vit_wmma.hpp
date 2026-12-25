#pragma once

// Included inside hy4::vision's device implementation. RDNA4 uses *compact*
// Wave32 operands: lane l supplies row (or column) l%16, K=8*(l/16)+[0,8).
// Its eight FP32 results are rows 8*(l/16)+[0,8) of column l%16.
namespace matrix {
using Frag = short __attribute__((ext_vector_type(8)));
using Half = _Float16 __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
struct Parts { Frag hi, lo; };
constexpr float scale = 4096.f;

template<Math P>
__device__ inline Parts split(Acc x) {
    Parts a{};
    if constexpr (P == Math::bf16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned u = __float_as_uint(x[i]);
            a.hi[i] = short((u+0x7fffu+((u>>16)&1))>>16);
        }
    } else {
        Half h = __builtin_convertvector(x,Half);
        a.hi = __builtin_bit_cast(Frag,h);
        if constexpr (P == Math::fp16x2) {
            Acc low = (x-__builtin_convertvector(h,Acc))*scale;
            a.lo = __builtin_bit_cast(Frag,__builtin_convertvector(low,Half));
        }
    }
    return a;
}

template<Math P>
__device__ inline Acc mma(Frag a, Frag b, Acc c) {
#if defined(__gfx1201__)
    if constexpr (P == Math::bf16)
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,c);
    else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            __builtin_bit_cast(Half,a),__builtin_bit_cast(Half,b),c);
#else
    (void)a; (void)b;
    return c; // not dispatched on Wave64
#endif
}

// One workgroup loads each activation/weight fragment once per K step.
// Keep two independent sums in the compensated path and combine before bias.
template<Math P> constexpr int side = P == Math::fp16x2 ? 64 : 128;
template<Math P, bool Add, bool Gelu>
__global__ void linear(const float* x, Affine w, float* y, int m, int k, int n) {
    constexpr int size = side<P>, cols = size/32;
    constexpr bool paired = P == Math::fp16x2;
    __shared__ Frag left[paired ? 4*size : 2*size], right[2*size];
    const int t = threadIdx.x, l = t%16, half = t/16%2, wave = t/32;
    const int row = blockIdx.y*size, col = blockIdx.x*size;
    const int mr = row+wave/2*32, nc = col+wave%2*(16*cols);
    Acc acc[2][cols]{}, low[2][cols]{};
    for (int base = 0; base < k; base += 16) {
        const int off = (t/2)*k+base+(t%2)*8;
        Acc a{};
        Frag b{};
        if (row+t/2 < m) a = *reinterpret_cast<const Acc*>(x+row*k+off);
        if (col+t/2 < n) b = *reinterpret_cast<const Frag*>(w.weight+col*k+off);
        Parts f = split<P>(a);
        // Store half-fragments in separate planes for contiguous LDS reads.
        int slot = t/2 + (t%2)*size;
        left[slot] = f.hi;
        if constexpr (paired) left[slot+2*size] = f.lo;
        if constexpr (P != Math::bf16) {
            Acc z;
            #pragma unroll
            for (int d = 0; d < 8; ++d) z[d] = bf(uint16_t(b[d]));
            b = split<Math::fp16>(z).hi;
        }
        right[slot] = b;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = half*size+mr-row+i*16+l;
            #pragma unroll
            for (int j = 0; j < cols; ++j) {
                Frag v = right[half*size+nc-col+j*16+l];
                acc[i][j] = mma<P>(left[r],v,acc[i][j]);
                if constexpr (paired) low[i][j] = mma<P>(left[r+2*size],v,low[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < cols; ++j) {
        int dst = nc+16*j+l;
        if (dst >= n) continue;
        float bias = bf(w.bias[dst]);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            Acc sum = acc[i][j];
            if constexpr (paired) sum += low[i][j]*(1.f/scale);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                int src = mr+16*i+8*half+d;
                if (src >= m) continue;
                float z = sum[d]+bias;
                if constexpr (Gelu) z = 0.5f*z*(1.f+erff(z*0.7071067811865475f));
                if constexpr (Add) z += y[src*n+dst];
                y[src*n+dst] = z;
            }
        }
    }
}

// K: [head,tile,d/8,key,8]; V: [head,tile,key/8,d,8]. No 80-wide
// expansion: the last half-fragment of depth 72 is synthesized in registers.
constexpr int groups = depth/8, stride = 16*groups;
static_assert(depth == 72 && tile%16 == 0);
template<Math P, bool Value>
__global__ void pack(const float* src, Frag* dst, int start, int m, int tiles) {
    __shared__ float sm[16][depth+4];
    int t = threadIdx.x, h = blockIdx.y, i = t/groups, d = t%groups*8;
    int token = blockIdx.x*16+i;
    Acc x{};
    if (token < m) x = *reinterpret_cast<const Acc*>(src+token*dim+h*depth+d);
    int slot = d/8*16+i;
    if constexpr (Value) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm[i][d+j] = x[j];
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sm[t/depth*8+j][t%depth];
        slot = t;
    }
    auto a = split<P>(x);
    int off = (h*tiles+start/16+blockIdx.x)*stride+slot;
    dst[off] = a.hi;
    if constexpr (P == Math::fp16x2) dst[off+heads*tiles*stride] = a.lo;
}

template<Math P>
__device__ inline Parts load(const Frag* x, int off, int plane) {
    Parts a{x[off],{}};
    if constexpr (P == Math::fp16x2) a.lo = x[off+plane];
    return a;
}

template<Math P>
__device__ inline void multiply(Parts a, Parts b, Acc& hi, Acc& lo) {
    hi = mma<P>(a.hi,b.hi,hi);
    if constexpr (P == Math::fp16x2) {
        lo = mma<P>(a.lo,b.hi,lo);
        lo = mma<P>(a.hi,b.lo,lo);
    }
}

// K Q^T leaves one query in each lane pair. After the FP32 softmax the
// probabilities *already* have the B layout for V^T P. No score matrix,
// inter-wave reductions or synchronization in the attention loop.
template<Math P>
__global__ void attention(const float* q, const Frag* k, const Frag* v,
                          float* y, int m, int n) {
    constexpr int slices = (depth+15)/16;
    constexpr int keys = P == Math::fp16x2 ? 2 : 4;
    int l = threadIdx.x%16, half = threadIdx.x/16;
    int row = blockIdx.x*16+l, h = blockIdx.y;
    int tiles = (n+15)/16, plane = heads*tiles*stride;
    Parts query[slices]{};
    Acc acc[slices]{};
    #pragma unroll
    for (int d = 0; d < slices; ++d) {
        int offset = 16*d+8*half;
        if (row < m && offset < depth)
            query[d] = split<P>(*reinterpret_cast<const Acc*>(q+row*dim+h*depth+offset));
    }
    float peak = -INFINITY, mass = 0;
    for (int base = 0; base < tiles; base += keys) {
        Acc score[keys]{};
        float next = peak;
        #pragma unroll
        for (int j = 0; j < keys; ++j) {
            Acc lo{};
            int tile_id = base+j;
            if (tile_id < tiles) {
                int b = (h*tiles+tile_id)*stride;
                #pragma unroll
                for (int d = 0; d < slices; ++d) {
                    int g = 2*d+half;
                    Parts key{};
                    if (g < groups) key = load<P>(k,b+g*16+l,plane);
                    multiply<P>(key,query[d],score[j],lo);
                }
                if constexpr (P == Math::fp16x2) score[j] += lo*(1.f/scale);
            }
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                float s = tile_id*16+half*8+z < n ? score[j][z]*0.11785113019775792f : -INFINITY;
                score[j][z] = s;
                next = fmaxf(next,s);
            }
        }
        next = fmaxf(next,__shfl_xor(next,16,32));
        float factor = expf(peak-next), sum = 0;
        peak = next;
        Parts prob[keys];
        #pragma unroll
        for (int j = 0; j < keys; ++j) {
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                float p = expf(score[j][z]-peak);
                score[j][z] = p;
                sum += p;
            }
            prob[j] = split<P>(score[j]);
        }
        sum += __shfl_xor(sum,16,32);
        mass = fmaf(mass,factor,sum);
        #pragma unroll
        for (int d = 0; d < slices; ++d) {
            acc[d] *= factor;
            Acc lo{};
            #pragma unroll
            for (int j = 0; j < keys; ++j) {
                int b = (h*tiles+base+j)*stride;
                Parts val{};
                if (base+j < tiles && d*16+l < depth)
                    val = load<P>(v,b+half*depth+16*d+l,plane);
                multiply<P>(val,prob[j],acc[d],lo);
            }
            if constexpr (P == Math::fp16x2) acc[d] += lo*(1.f/scale);
        }
    }
    #pragma unroll
    for (int d = 0; d < slices; ++d) {
        int offset = 16*d+8*half;
        if (row < m && offset < depth)
            *reinterpret_cast<Acc*>(y+row*dim+h*depth+offset) = acc[d]/mass;
    }
}
} // namespace matrix
