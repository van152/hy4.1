#pragma once
#include "../kernels/gpu.hpp"

namespace hy4::prefill {
void matrix_linear(Linear, const float* x, float* y, int rows, float* scratch, hipStream_t, bool agent = false);
void matrix_linear(FP6Linear, const float* x, float* y, int rows, float* scratch, hipStream_t, bool agent = false);
void owner_tiles(MoE, int pairs, hipStream_t);
void peer_tiles(MoE, float* x, int batch, int count, hipStream_t);
void matrix_index(const float* q, const float* factors, const float* pooled, int tokens,
                  int queries, float* scores, int* ids, int keep, hipStream_t);
void verify_index(const float* q, const float* heads, const float* pooled, int tokens,
                  int queries, float* scores, int* ids, hipStream_t);
void matrix_attention(MLA, int queries, hipStream_t, bool fuse = false);
} // namespace hy4::prefill
