#pragma once
#include "../kernels/gpu.hpp"
#include "greedy.hpp"

namespace hy4::target {
constexpr int width = 3072, vocab = 120832, layers = 42;
using BF = const uint16_t*;
using Stream = hipStream_t;

struct Tokens { int id[max_batch]; };

// Fixed decoded packet for the Agent Q-A/KV-A pair. The 8-row FP8
// operands are private scratch. Only live rows reach either output.
struct VerifyPair {
    Linear query;
    FP6Linear gate;
    float *qa, *kv;
    BF q_norm, kv_norm;
    const float* mix;
    float *q, *gates, *scratch;
    // Optional SWA store. Position is a device pointer for graph replay.
    uint16_t* ring = nullptr;
    int rows = 0;
    const float* angles = nullptr;
    const int* position = nullptr;
};
void verify_pair(VerifyPair, int k, Stream);

// Linear DSA Q8 storage. The rotary table points at this append only.
void dsa_store(float* q, float* kv, Q8Row* dest, const float* angles, int k, Stream);
struct IndexPacket {
    BF query, token, head, norm;
    const float *qa, *mix, *angles;
    float *q, *keys, *factors, *recent;
    int pos, capacity;
};
void project_index(IndexPacket, int k, Stream);

// Shared value, then four independent Engram keys. Weights remain
// distinct. The trace delta buffer is idle during native verification.
struct MemoryPacket {
    struct Projection { BF w, bias, norm; } mat[5];
    BF q_norm[4], scale[4];
    const float* x;
    float *value, *keys, *streams;
};
void project_memory(MemoryPacket, int k, Stream);

struct PhraseScore;
void score_phrase(const float* logits, Tokens ids, PhraseScore* out, int k, Stream s);
void merge_shards(float* merged, const float* peer, const float* cpu, bool local, int k, Stream s);
void publish_router(const float* packet, float* host, float* peer_x, int k, Stream s);
void publish_half(const float* packet, float* host, uint16_t* local, uint16_t* peer, int k, Stream s);
void pull_packet(void* dst, const void* src, size_t bytes, Stream s);
void greedy_reduce_rows(const float* logits, GreedyKey* tiles, GreedyKey* out, int k, Stream s);
struct SampleBatch;
void sample_rows(float* logits, const SampleBatch&, void* scratch,
                 GreedyKey* partial, GreedyKey* picks, int k, Stream s);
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
// Gate and up are two plain [dim,width] matrices. Only the activated
// result is live; no up-projection scratch is written.
void bf_shared(BF gate, BF up, const float* x, float* y, int k, Stream s);
void bf_linear(BF weight, const float* x, float* y, int rows, int cols, int k,
               Stream s, BF bias = nullptr, bool packed = false, bool agent = false);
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
