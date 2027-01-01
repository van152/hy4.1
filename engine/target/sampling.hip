#include "ops.hpp"
#include "sampling.hpp"
#include <cfloat>
#include <hip/hip_runtime.h>

namespace hy4::target {
namespace {

// The projection is dead after this append. Each distinct id has one
// writer, including when it occurs both in history and in the draft.
__global__ void penalize(float* logits, SampleBatch batch) {
    int row = blockIdx.x, end = batch.n+row;
    float* scores = logits+row*vocab;
    if (threadIdx.x == 0) {
        scores[runtime::pad] = scores[sample_image_pad] = scores[sample_video_pad] = -FLT_MAX;
    }
    if (batch.config.repetition == 1 && batch.config.presence == 0) return;
    int i = end-1-int(threadIdx.x);
    if (i < 0) return;
    int id = batch.tokens[i];
    for (int j = i+1; j < end; ++j) if (batch.tokens[j] == id) return;
    float& x = scores[id];
    float r = batch.config.repetition;
    x = (x > 0 ? x/r : x*r)-batch.config.presence;
}

constexpr int tile = 256, tiles = vocab/tile;
static_assert(vocab%tile == 0 && tiles <= 512);

// Order the entire vocabulary, not a top-K approximation. Keep even
// invalid keys unique during merges; they sort first and poison the row.
__global__ void sort_tiles(const float* logits, GreedyKey* keys) {
    __shared__ GreedyKey a[tile];
    int t = threadIdx.x, id = blockIdx.x*tile+t, offset = blockIdx.y*vocab;
    auto key = greedy_key(__float_as_uint(logits[offset+id]),id);
    a[t] = (key & 0xffffffff00000000ULL) | ~unsigned(id);
    __syncthreads();
    #pragma unroll
    for (int size = 2; size <= tile; size *= 2) {
        #pragma unroll
        for (int d = size/2; d; d /= 2) {
            int other = t^d;
            if (t < other) {
                auto x = a[t], y = a[other];
                if ((x < y) != bool(t & size)) { a[t] = y; a[other] = x; }
            }
            __syncthreads();
        }
    }
    keys[offset+id] = a[t];
}

// Merge path: partition two descending runs by output diagonal, then
// emit eight consecutive keys. The last run need not be a power of two.
constexpr int stride = 8;
__global__ void merge_runs(const GreedyKey* src, GreedyKey* dst, int width) {
    int pos = (blockIdx.x*blockDim.x+threadIdx.x)*stride;
    if (pos >= vocab) return;
    int base = pos/(2*width)*(2*width), d = pos-base;
    int n = min(width,vocab-base), m = min(width,vocab-base-n);
    auto a = src+blockIdx.y*vocab+base, b = a+n;
    int lo = max(0,d-m), hi = min(d,n);
    while (lo < hi) {
        int i = (lo+hi)/2;
        if (a[i] > b[d-i-1]) lo = i+1;
        else hi = i;
    }
    int i = lo, j = d-lo;
    #pragma unroll
    for (int q = 0; q < stride; ++q)
        dst[blockIdx.y*vocab+pos+q] = j == m || (i < n && a[i] > b[j]) ? a[i++] : b[j++];
}

__device__ float score(GreedyKey key) {
    unsigned bits = unsigned(key>>32);
    return __uint_as_float(bits < 0x80000000u ? 0u-bits : bits-0x80000000u);
}

__global__ void masses(const GreedyKey* keys, float temperature, double* sums) {
    __shared__ double w[tile];
    int t = threadIdx.x;
    keys += blockIdx.y*vocab;
    w[t] = expf((score(keys[blockIdx.x*tile+t])-score(keys[0]))/temperature);
    __syncthreads();
    for (int d = tile/2; d; d /= 2) {
        if (t < d) w[t] += w[t+d];
        __syncthreads();
    }
    if (!t) sums[blockIdx.y*tiles+blockIdx.x] = w[0];
}

// Locate just two tiles: the first rank crossing p * total, then the
// draw inside that inclusive prefix. Accumulate in double to avoid
// losing the tail of a sharp distribution.
__global__ void nucleus(const GreedyKey* keys, const double* sums, SampleBatch batch, GreedyKey* out) {
    __shared__ double mass[tiles], w[tile];
    __shared__ int start;
    int row = blockIdx.x, t = threadIdx.x;
    keys += row*vocab;
    if (unsigned(keys[0]>>32) == 0xffffffffu) {
        if (!t) out[row] = ~GreedyKey(0);
        return;
    }
    for (int i = t; i < tiles; i += tile) mass[i] = sums[row*tiles+i];
    __syncthreads();
    double goal = 0, prefix = 0;
    if (!t) {
        for (int i = 0; i < tiles; ++i) goal += mass[i];
        goal *= batch.config.top_p;
    }
    for (int draw = 0; draw <= 1; ++draw) {
        if (!t) {
            prefix = 0;
            int i = 0;
            while (i+1 < tiles && (draw ? prefix+mass[i] <= goal : prefix+mass[i] < goal))
                prefix += mass[i++];
            start = i*tile;
        }
        __syncthreads();
        w[t] = expf((score(keys[start+t])-score(keys[0]))/batch.config.temperature);
        __syncthreads();
        if (!t) {
            int i = 0;
            while (i+1 < tile && (draw ? prefix+w[i] <= goal : prefix+w[i] < goal))
                prefix += w[i++];
            if (draw) out[row] = keys[start+i];
            else goal = (prefix+w[i])*batch.uniform[row];
        }
    }
}
} // namespace

void sample_rows(float* logits, const SampleBatch& batch, void* scratch,
                 GreedyKey* partial, GreedyKey* picks, int k, Stream s) {
    penalize<<<k,repeat_window,0,s>>>(logits,batch);
    if (!batch.config.temperature) {
        greedy_reduce_rows(logits,partial,picks,k,s);
        return;
    }
    auto a = static_cast<GreedyKey*>(scratch), b = a+k*vocab;
    sort_tiles<<<dim3(tiles,k),tile,0,s>>>(logits,a);
    for (int width = tile; width < vocab; width *= 2) {
        merge_runs<<<dim3((vocab+stride*127)/(stride*128),k),128,0,s>>>(a,b,width);
        std::swap(a,b);
    }
    auto sums = reinterpret_cast<double*>(b);
    masses<<<dim3(tiles,k),tile,0,s>>>(a,batch.config.temperature,sums);
    nucleus<<<k,tile,0,s>>>(a,sums,batch,picks);
}

} // namespace hy4::target
