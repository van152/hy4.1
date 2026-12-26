#pragma once
#include "../kernels/gpu.hpp"

namespace hy4::prefill {
void matrix_linear(Linear, const float* x, float* y, int rows, float* scratch, hipStream_t);
void peer_tiles(MoE, float* x, int batch, int count, hipStream_t);
void matrix_attention(MLA, int queries, hipStream_t);
} // namespace hy4::prefill
