#pragma once
#include "../kernels/gpu.hpp"
#include "greedy.hpp"

namespace hy4::target {
constexpr int width = 3072, vocab = 120832, layers = 42;
using BF = const uint16_t*;
using Stream = hipStream_t;

struct Tokens { int id[max_batch]; };

struct PhraseScore;
void score_phrase(const float* logits, Tokens ids, PhraseScore* out, int k, Stream s);
void merge_shards(float* merged, const float* peer, const float* cpu, bool local, int k, Stream s);
void publish_router(const float* packet, float* host, float* peer_x, int k, Stream s);
void pull_packet(void* dst, const void* src, size_t bytes, Stream s);
void greedy_reduce_rows(const float* logits, GreedyKey* tiles, GreedyKey* out, int k, Stream s);
void lookup_rows(BF table, Tokens ids, uint16_t* rows, int k, Stream s, int pos, int* position);
void expand_rows(BF rows, Tokens ids, float* streams, int k, Stream s, int pos, int* position,
                 const float* image, int first);
void screen_mask(const float* logits, Tokens ids, unsigned* rejected, int k, Stream s);
void embed(BF table, Tokens ids, float* streams, int k, Stream s, int pos = 0, int* position = nullptr,
           const float* image = nullptr, int first = 0);
void swa_rope(float* q, const float* kv, void* cache, KVFormat format, int rows,
              const float* angles, const int* position, int k, Stream s);
void fp6_linear(FP6Linear, const float* x, float* y, float* scratch, int k, Stream s);
void verify_fp8(Linear, const float*, float*, float* scratch, int k, Stream s);
// Native decode only. Independent BF16 matrices share a 3072-wide FP32
// input but keep their own leading dimensions and reduction chains.
void bf_pair(BF w0, BF w1, const float* x, float* y0, float* y1,
             int rows0, int rows1, int k, Stream s);
void bf_linear(BF weight, const float* x, float* y, int rows, int cols, int k,
               Stream s, BF bias = nullptr, bool packed = false);
void restore_bf(BF, uint16_t*, int count, bool kv, Stream);
void rms(float* data, BF weight, int cols, int stride, int k, Stream s,
         float eps = 1.e-5f, const float* residual = nullptr);
void rotate(float* data, int channels, int heads, const float* angles, int k, Stream s);
void swiglu(float* gate, const float* up, int elements, Stream s);
void inject(float* streams, float* delta, const float* key, const float* value,
            BF query_norm, BF scale, int branch, int k, Stream s, int start, int end);
void lora_add(const float* a, const float* b, float* mid, const float* x, float* y,
              int rows, int cols, int rank, float scale, int k, Stream s);
} // namespace hy4::target
