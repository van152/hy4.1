#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// Single normalized image. All lengths here are in patch units except rows()
// (including newline, excluding the two text boundaries) and byte counts.
namespace hy4::vision {
constexpr int dim = 1152, heads = 16, depth = 72, patch = 768, layers = 27;
constexpr int mlp = 4304, merged = 4608, out = 3072, tile = 2048;
constexpr size_t limit = 350u << 20;
constexpr size_t align256(size_t bytes) { return (bytes + 255) & ~size_t(255); }

// The embedding and first merge convolution use the even bank. The last
// transformer layer and the second merge convolution use the odd bank.
constexpr size_t block_bytes = 2 * (4*dim + 4*dim*(dim+1) + mlp*(dim+1) + dim*(mlp+1));
constexpr size_t even = align256(2 * (dim + merged*(merged+1)));
constexpr size_t odd = align256(block_bytes);
static_assert(even >= 2*(dim*(patch+1) + 16385*dim) && even >= odd);
static_assert(odd >= 2*(out*(merged+1) + out));

struct Grid {
    int h, w;
    bool valid() const {
        return h >= 2 && w >= 2 && !(h%2 || w%2) && h <= 16384/w;
    }
    int n() const { return h*w; }
    int rows() const { return h/2*(w/2+1); }
    int batch() const { return std::min(n(),tile); }
    size_t bytes() const {
        return valid() ? even + odd + sizeof(float)*(3*n()*dim + batch()*(dim+mlp)) : 0;
    }
};

// Reader must fill the exact BF16 shape or fail. Trace buffers, when non-null,
// each hold n*dim FP32 values; image features are always FP32 host output.
using Read = int (*)(void*, const char*, const int*, int, uint16_t*);
struct Request {
    Grid grid;
    const float* patches;
    float* features;
    Read read;
    void* context;
    float* trace[3]; // embedding, layer 0, layer 26
};
} // namespace hy4::vision

#ifdef _WIN32
#define HY4_VIT_API __declspec(dllexport)
#else
#define HY4_VIT_API
#endif

extern "C" {
HY4_VIT_API size_t hy4_vit_bytes(int h, int w);
int hy4_vit_encode(int device, const hy4::vision::Request* request,
                   char* error, size_t error_size);
}
