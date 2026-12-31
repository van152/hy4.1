#pragma once
#include "moe.hpp"
#include "packed.hpp"
#include "../kv.hpp"
#include <hip/hip_runtime_api.h>

namespace hy4 {
// All tensor pointers are 16-byte aligned device addresses in row-major order.
// Caller owns scratch, stream synchronization and HIP launch error checks.
void gpu_moe(const Plan& host, MoE p, hipStream_t stream);
// Decode only: mixed_grid schedules several route widths together. The plan
// and reduction order stay identical to the separate-grid reference.
// A non-null xh supplies the already converted [batch,dim] latent.
void gpu_quant_moe(const Plan& host, MoE p, hipStream_t stream, bool mixed_grid = false);
// Prefix of small jobs (1..4 routes), followed by eight-wide jobs.
void gpu_quant_tiles(MoE p, int count, hipStream_t stream, int narrow = 0);
// One resident packet with dense live slots. p.mid owns arena_floats;
// p.batch row words specify the first live slot and original rank mask.
void gpu_quant_live(MoE p, int count, int narrow, int hits, const uint32_t* rows,
                    size_t arena_floats, hipStream_t stream);

// Single-device approximation. Nonresident entries in views must be null.
void gpu_hot(const float* logits, const float* bias, Job* jobs, float* gains,
             MoE p, int batch, hipStream_t stream);

void add_shard(const float* peer, float* out, int batch, hipStream_t stream);

// [rows,cols] E4M3FN, [rows/128,cols/128] BF16. Both axes divisible
// by 128; x and y are token-major, batch 1..32768. Optional group activation
// quantize/dequantize is explicit, not silently applied to the FP32 path.
struct Linear {
    const uint8_t* weight;
    const uint16_t* scale;
    int rows, cols;
};
void pack_fp6(const void* src, void* dst, int cols, int first, int count, hipStream_t);
void fp8_linear(Linear w, const float* x, float* y, int batch, hipStream_t stream);
void fp8_roundtrip(const float* x, float* y, int groups128, hipStream_t stream);

// Per routed latent vector (1536 elements); x == y is allowed.
void fp8_tokens(const float* x, float* y, int tokens, hipStream_t stream);

void store_kv(void* dst, KVFormat format, int capacity, int pos, const float* rows,
              int count, hipStream_t stream);

struct MLA {
    const uint16_t* kv_b;  // logical [H,192+256,512] BF16
    KVView cache;
    const float *query, *gate, *sink; // [H,256] (last 64 rotated), [H,256], [H]
    const int* ids;        // DSA: [batch,2048], -1 pads; SWA: null
    int heads, length; // SWA ring: absolute valid count incl current token
    float *absorbed, *parts, *context, *output; // [H,576], [H,S,514], [H,512], [H,256]
    int window = 512; // contiguous DSA prefix can use 2048 before pruning
    // Optional dense replay: position changes within the captured tile count.
    const int* position = nullptr;
    bool packed = false; // kv_b uses the Z0 operand order instead of row-major BF16
    bool tiled = false;  // same bits as BF16; see mla_tile.hpp (never Z0)
};
// One query. S = ceil(min(length,window)/64) for SWA, 32 for DSA.
// For both selected and dense attention, batch queries end at p.length (inclusive
// count). Scratch and query/gate/output have an extra leading batch axis.
// All rows use the final row's S; earlier rows mask any surplus tiles.
void mla(MLA p, hipStream_t stream, int batch = 1);
// Consecutive causal queries starting at length-1. Scratch/ids have an
// outer query axis, with S determined by the last query in this tile.
void mla_tile(MLA p, int queries, hipStream_t stream);
void select_tile(const float* q, const float* heads, const float* pooled, int tokens,
                 int queries, float* scores, int* ids, hipStream_t stream);
// Apply the same causal radix selector to precomputed batched scores.
void select_scored(const float* scores, int tokens, int queries, int* ids, int keep, hipStream_t stream);
void gpu_tiles(MoE, int count, hipStream_t);
void gpu_reduce(MoE, int batch, hipStream_t);

struct HC {
    const float *fn, *base, *scale; // [8,4*3072], [8], [2]
    const float* x;                // [batch,4,3072]
    float *scratch, *post, *mixed; // [batch,9,32], [batch,4], [batch,3072]; null post: 4-row head
};
void hc_pre(HC p, int batch, hipStream_t stream);
void hc_post(HC p, const float* branch, float* y, int batch, hipStream_t stream);
// Bias-free Agent stages only. Both preserve the original two-stage
// normalization reduction; the normalized branch need not be materialized.
void hc_pre_norm(HC p, const uint16_t* gamma, int batch, hipStream_t stream);
void hc_post_norm(HC p, const float* branch, const float* residual, const uint16_t* gamma,
                  float* streams, int batch, hipStream_t stream);

// Post the normalized branch in-place and compute all 9 x 32 partials
// of the following HC. No injection may intervene before the finish.
void hc_bridge(HC p, const float* branch, const float* residual, const uint16_t* gamma,
               float* streams, const float* next_fn, int batch, hipStream_t stream);
void hc_finish_norm(HC p, const uint16_t* gamma, int batch, hipStream_t stream);

struct Pool {
    const float *value, *gate, *ape, *norm; // [128,128] x2, [4,128], [128]
    const float *keys, *cos_sin; // normalized [N,4,128], group-start [N,2,32]
    float* pooled; // [N,128], also intermediate workspace
    bool adjacent = false; // HF target uses adjacent RoPE pairs
};
void pool_keys(Pool p, int groups, hipStream_t stream);
// Optional long-context workspace: 32 disjoint chunks x 511 local winners.
struct Selection {
    struct Entry { unsigned key; int group; };
    Entry best[32*511];
};
// Single unpadded sequence. q [16,128] already rotated, head weights [16]
// unscaled. tokens includes current token. Scores need floor((tokens-1)/4)
// floats, ids 2048 ints. The selected set, not score order, is the contract.
void select_keys(const float* q, const float* heads, const float* pooled,
                 int tokens, float* scores, int* ids, hipStream_t stream,
                 Selection* scratch = nullptr);
} // namespace hy4
