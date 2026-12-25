# Hy4.1-flash-INT4: numerical contract (L0)

Applies to `/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4` only. **Use the actual shard
headers, not the quantizer's pre-fusion regexes or the charter's estimates.**
Zero-based text layers: **12 DSA** (0,1,5,9,13,17,21,25,29,33,37,41), **30 SWA**
(all others); dense FFN only at 0. Engram config IDs are **one-based**.
132 files, 2,213 tensors, 215,391,551,556 payload bytes. The four giant tables
alone are 126,721,231,872 bytes; routed expert payload incl. scales is
76,611,059,712 bytes. No conversion or whole-model load is necessary.

## Reproduce

Run on Linux, from the checkout. Tested on oak-direct (Ryzen 3900X, Python
3.14.8, torch 2.16.0+cpu, NumPy 2.5.5, tokenizers 1.0.1). The L0 work directory
`/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec` has `.small/bin/python`
and replayed `build-gold/*.npz`. For another checkout use an isolated CPU torch
environment; tokenizers is needed only for `--text`, not `--ids`.

```sh
# Standard library only: index/header/shape/length audit; offsets from file start
python3 oracle/checkpoint.py --manifest layout.json
P=.small/bin/python
$P oracle/run.py --ids 120000 12433 --layers 2 --check two --out two.npz
$P oracle/run.py --text "Hello, world!" --layers 3 --check smoke --out smoke.npz
$P oracle/run.py --ids 12433 11 3048 0 --layers 3 --a8 --check a8 --out a8.npz
$P oracle/run.py --text "The capital of France is" --layers 42 --check full --out full.npz
$P oracle/run.py --ids 802 8778 299 12749 341 --layers 42 \
  --draft-prev 15641 13 12433 11 3048 0 198 --check draft --out draft.npz
$P -c 'import numpy as n; n.save("rgb.npy",n.linspace(-1,1,64*96*3,dtype=n.float32).reshape(64,96,3))'
$P oracle/run.py --vision rgb.npy --check vit --out vit.npz
```

* One unpadded text sequence (1–16 IDs), no cache, positions 0..T−1. `--layers N`
  executes [0,N); **only N=42 produces `logits`**. Earlier `probe_logits` apply
  the real final head to a truncated stream, **not** next-token predictions.
  Output covers every position and all 120,832 columns. No sampling.
* `numpy.load(path, allow_pickle=False)`: metadata is a scalar JSON string.
  Arrays are C-order, no batch axis; FP32 unless IDs/indices (I64) or masks (bool).
  Default trace layers are the first min(3,N); e.g. use `--trace-layers 11 21 31 41`
  for a custom run without `--check`. `L1.streams` is [T,4,3072] after the layer,
  `L1.kv_cache` [T,576], `q,k,v` [T,H,256], `qk` unmasked scaled [H,T,T],
  `probs_with_sink` [H,T,T+1]. `expert_gate_up` and `expert_out` use
  [token,route slot,channel], aligned with `route_ids`. `--check` compares the
  named fixture's selected raw array SHA-256s in [golden.json](../oracle/golden.json)
  before writing. It is strict for this CPU build, **not** a tolerance test for HIP.
* Reader checks the config and layout fingerprints, exact index coverage, contiguous
  offsets and file lengths, not every payload byte. Only selected expert slices
  and 16 Engram rows/token/site are requested. Single reads capped at 128 MiB;
  head streamed in 4,096-row chunks. RAM guard: 4 GiB available before running
  and between text layers. `bytes_read` is requested payload, not physical SSD traffic.

## Token contract

`tokenizer.json`: BPE 120,000 + 832 added (820 flagged special), empty normalizer;
use its three isolated regex splits (1–3 digit groups, CJK/kana, then text/punctuation/
whitespace), then ByteLevel without regex or prefix space. ByteLevel decoder.
`--text` is raw, no BOS, template, or post-generation filtering. "Hello, world!" →
[12433,11,3048,0]; "你好，世界！" → [17134,298,3913,1855].
BOS/start=120000, middle=120001, pad=120002, draft mask=120009, EOS/end=120025.
Image start/end/pad/newline=120118/120119/120120/120121;
video start/end/pad=120122/120123/120124. For chat, render the checkpoint's
`chat_template.jinja` first (start + role + middle, thinking/generation branches);
do not synthesize another BOS. Text max positions 1,048,576, not the tokenizer sentinel.

## Storage and precision

All names below are literal dot paths; linear, embedding and norm names imply
`.weight` unless an explicit suffix is shown. Matrices [out,in] row-major,
little-endian. Default BF16, bias-free except where noted. `L(x)=x Wᵀ+b`.
Default oracle **f32** widens stored values, dequantizes weights in FP32 and uses
FP32 eager operations, no general activation quantization or intermediate BF16
rounding. It includes the model's explicit Engram QAT operation. This defines a
kernel parity target, not bit parity with an arbitrary quantized serving backend.

* **INT4 g128.** Per row and input k: `q=((uint32(P[k//8]) >> (4*(k%8))) & 15)-8`;
  `W[k]=q*float(S[k//128])`. Low nibble first, offset binary **not** signed
  two's complement. I32 P and BF16 S, no zero tensor. E.g. layer 1 expert 0
  gate_up row 0 word 0 = `0xd762889a` → [2,1,0,0,−6,−2,−1,5],
  S[0]=0.000045299530029296875. See [official packer](https://raw.githubusercontent.com/vllm-project/compressed-tensors/main/src/compressed_tensors/compressors/pack_quantized/helpers.py).
* **FP8 block.** `.weight` F8_E4M3 = E4M3FN (not FNUZ); `.weight_scale`
  BF16 [out/128,in/128]. Multiply (never divide) decoded value by
  S[row//128,k//128]. For sign bit s, exponent e, mantissa m, value =
  (−1)^s × (m + 8·[e≠0]) × 2^(max(e,1)−10); e=15,m=7 is NaN.
  L1 q_b[0,:4] bytes e6 e6 d5 62 → [−56,−56,−13,40], S[0,0]=0.00023555755615234375.
* **Optional `--a8`**: explicit QDQ emulation, not independently certified native
  FP8. For the indicated region use a=max(max|x|,1e−12)/448,
  Q(x)=float(E4M3FN(clamp(x/a,−448,448)))·a (nearest-even). Target FP8
  projections and private draft lm_head: per token per 128 input channels;
  packed experts and draft correction linears: per token; draft FP8 layer
  linears: per tensor. The private head and correction groups are nested in
  `quantization_config.config_groups.draft_fp8_block_dfly`. No KV quantization.

## Text forward ([HF reference](https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py), [name map](https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/conversion_mapping.py))

D=3072. R(x;w)=w·(x·rsqrt(mean_last(x²)+1e−5)). Start with four identical
streams X from `model.embed_tokens` [120832,D]. Layer prefix `model.layers.i.`.
Add Engram if present, then perform the following independently twice, for
attention and FFN, using **updated** X each time:

1. `hc_{attn,mlp}_layer.hc_pre.hc_{fn,base,scale}` are F32 [8,12288],[8],[2].
   f=flatten(X); m=(f fnᵀ)·rsqrt(mean(f²)+1e−5).
   pre=σ(m[:4]·scale[0]+base[:4])+1e−6,
   post=2σ(m[4:]·scale[1]+base[4:])+1e−6. No Sinkhorn, no stream permutation.
2. x=R(Σⱼ preⱼ Xⱼ) with `input_layernorm` or `post_attention_layernorm` [D].
   y is the post-normalized sublayer below. Xⱼ ← Xⱼ + postⱼ·y.
3. After the last layer, `model.hc_head.hc_head_{fn,base,scale}` F32
   [4,12288],[4],[1] uses only the pre formula. R(collapse;`model.norm` [D])
   → untied `lm_head` [120832,D], no softmax.

### MLA and selection

Under `self_attn.`, H=32 DSA / 64 SWA. q=R(q_a_proj[D→1024](x);
`q_a_layernorm`[1024]), Q=q_b_proj[1024→256H](q) viewed H×(192+64).
Split `kv_a_proj_with_mqa`[576,D](x) as (512,64); normalize **only** 512
with `kv_a_layernorm`[512]. Cache that latent and the rotated shared 64.
`kv_b_proj`[448H,512] gives per-head (K_nope[192],V[256]); append shared
rotated 64 to each K. No extra per-head Q/K normalization.

Rotate **adjacent pairs** of trailing 64 of Q and shared K by (a c−b s,b c+a s).
FP32 angle = position × (1 / θ^(j/32)), j=0..31; θ=10⁷ DSA, 10⁴ SWA.
M-RoPE uses H at j=1,4,…,28 and W at j=2,5,…,29, T elsewhere; equal for text.
SWA keeps max(0,t−511)..t inclusive. DSA keeps these indices instead:

* `compressed_indexer.` query_projection [2048,1024] on q → 16×128;
  rotate last 64. token_key_projection [128,D] on x → R(token_key_norm [128]).
  Group four consecutive keys (zero-fill partial tail for diagnostic scores).
  For each channel pool Σᵣ softmax_over_r(key_gate_projection(kᵣ)+intra_group_ape[r])
  · key_value_projection(kᵣ). Both projections F32 [128,128], APE F32 [4,128].
  R(key_norm F32 [128]), rotate last 64 at **first** token of group.
* Score group g by Σₕ head_weight_projection(x)ₕ · 16^−½ · 128^−½ ·
  ReLU(Qₕ·K_g); head weights [16,D], not softmaxed. Select top **511**
  strictly earlier complete groups, expand all four positions; always add
  current group's start..t, even at its fourth token. No fine pass. Maximum
  2048 keys; short sequences are causal. Do not rank the zero-filled tail.

Attention = softmax([masked QKᵀ/16, `learnable_sink_param` F32 [H]]) with
per-row max subtraction, then discard sink column **without renormalization**.
Multiply by V, flatten heads, multiply elementwise by σ(linear_gate[256H,D](x)).
`o_proj`[D,256H] → R(post_proj_norm [D]). Only q_b_proj, linear_gate and
o_proj are FP8 in layers 1..41; all three are BF16 at 0.

### FFN and latent MoE

Under `mlp.`, dense(x,I)=down_proj(SiLU(gate_proj(x))·up_proj(x)); gate/up
[I,D], down [D,I]. At layer 0 I=13824, finish with R(post_fc2_norm [D]).
At layers 1..41:

* p=σ(gate[512,D](x)). Pick 16 by p+`gate.e_score_correction_bias`
  F32 [512], one group. Weight=3.998·(p_selected/(sum(p_selected)+1e−20)).
  Bias affects **selection only**. CPU torch.topk(sorted=False); compare sets
  and weights by expert ID, not slot order, on other backends.
* `routed_expert_down_proj`[1536,D] maps x into latent space. Fused
  `experts.gate_up_proj_{packed,scale}` [512,3072,192/12] means packed
  [512,3072,192] and scales [512,3072,12]; output rows 0:1536 gate, rest up.
  Apply SiLU(min(g,10))·clip(u,−10,10). `experts.down_proj_{packed,scale}`
  [512,1536,192/12] projects back to latent. Accumulate weighted outputs
  in ascending expert ID, then `routed_expert_up_proj`[D,1536].
* Add `shared_experts.` dense(x,1536) **unclipped**, then a single
  R(combine_output_norm [D]). No per-expert `.weight_shape` in this subtree.

### Engram

Under `engram_layer.` at i=1,11,21,31, let L=i+1. Stack current, previous,
two-back IDs, missing history → pad. Map via `lookup_table` I32 [120818];
IDs ≥120818 map to lookup[pad]=91804. Max mapped ID 92619.
Draw 3 odd int64 multipliers as
`2*np.random.default_rng(10007*L).integers(0,(2**63-1)//92620//2,3,dtype=np.int64)+1`
(seed 0, **not** embed_random_seed 1234). L=2 → [81853575799317,39690085502883,24229915018165].

For order n=2 then 3, XOR the first n products (mapped ID × corresponding
multiplier), mod each of the eight primes in
`text_config.engram_layer_head_vocab_sizes[str(L)][n-2]`. Add the **exclusive**
prefix sum of the flattened 16 primes. `multi_head_embedding.embedding.weight`
[164994380/164999008/165004086/165008942,96] respectively, **192 bytes/row**.
For each row e use e+(Q(e)−e) per 96-vector even with BF16 storage. Engram
norms here are torch RMSNorm **eps=FP32 machine epsilon (2^−23)**, not R above.

Concatenate `lookup_per_head_norms.h` [96] of each row into z[1536].
`value_proj` and four `key_projs.j` [D,1536] all have bias [D].
v=`unified_pre_gamma`[D]·unweighted_RMS(value_proj(z)).
dⱼ=dot(RMS(key_projs.j(z);norm_key.j), RMS(Xⱼ;norm_query.j))/√D, both norms [D].
gⱼ=σ(sign(dⱼ)√max(|dⱼ|,1e−6)).
Add gⱼ·v + `unified_per_hc_scales.j`[D]·v to stream j **before** attention.
Suppress injection for pad, image-pad, video-pad.

## DFly2.1 conditional block

The HF target loader ignores `model.dfly_layers.`. Here use the [AngelSpec
MLA](https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/angelspec/models/draft/hy4_mla.py), [fusion/LC](https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/angelspec/models/draft/dflash.py)
and [vLLM slot convention](https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/dfly_speculator.py).
For a completed short prefix, provide an anchor a (the target bonus token)
and six teacher-forced successors. With sample_from_anchor, seven proposal
steps use **seven query rows** at positions T..T+6, not eight predictions
from block_size=8. Inputs use target embeddings [a,mask×6]; only the correction
head consumes the six supplied successors.

* `mtp_fusion.eh_proj`[D,2D] on concat(R(E(a);enorm),R(last normalized
  target hidden;hnorm)). Add its product with `gate`, `gate1`, `gate2` [D]
  to slots 0,1,2 respectively (raw gates). Dense draft layers 0..4: no iHC.
  x+=MLA(R(x;input_layernorm)), x+=dense(R(x;post_attention_layernorm),9216).
  Each layer's `self_attn.` has the DSA dimensions above, BF16 sink and no
  indexer. Use target layers [25,29,33,37,41] respectively: reuse recalled
  **normalized latent + rotated key**, expand with draft kv_b, and append
  causal draft KV. For T≤16 every prefix key is recalled. Contract RoPE channels
  in split-half order; divide via exp(score−logaddexp(logsumexp(scores),sink)).
  Same post_proj_norm. FP8 q_b/linear_gate/o_proj and all three `mlp.` matrices.
* h=R(x;final_norm), base=`lm_head` FP8 [120832,D], applied to h.
  Under `logit_correction.`, z=concat(R(h;hidden_norm),R(E(previous);embed_norm)).
  low=slot_scale[s]·down_proj(SiLU(gate_proj(z))·up_proj(z));
  `slot_scale` [7]. Previous ID starts at a. Logits=base+out_proj(low).
  All four LC matrices use `.weight_packed` I32 [M,K/8], `.weight_scale`
  BF16 [M,K/128], `.weight_shape` I64 [2] containing [M,K]:
  gate/up [3072,6144], down [128,3072], out [120832,128].
  Confidence=σ(`confidence_head.proj`[1,3200]([h,low])+bias [1]).
  This is a conditional oracle, not a speculative sampler/acceptance loop.

## ViT ([HF vision tower](https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py))

All BF16 weights. `--vision` takes one already-resized RGB float32 HWC .npy,
pixel/255 normalized by mean=std=0.5, H,W multiples of 32 from 32..512
(oracle safety bound, not model limit). No raw-media resizing or video decoder.

* Raster CHW 16×16 patches → `vit.embeddings.patch_embedding` conv
  [1152,3,16,16], stride 16. Add `position_embedding` [16385,1152],
  skip row 0, reshape remaining 128² grid, bilinear FP32, align_corners=False,
  **scale_factor** ((h+0.1)/128,(w+0.1)/128) for patch grid h,w. No CLS,
  extra pre-norm or 2-D rotary application in this reference.
* `vit.layers.0..26.`: pre-LayerNorm (eps=1e−5, affine [1152]) residual
  attention then pre-LayerNorm residual MLP. Norms `input_layernorm`,
  `post_attention_layernorm`. `self_attn.{q,k,v,o}_proj` [1152,1152],
  16 heads × 72, per-image bidirectional softmax(QKᵀ/√72), no sink.
  `mlp.dense_h_to_4h`[4304,1152] → exact GELU → `dense_4h_to_h`[1152,4304].
* `vit.perceive.norm` RMS [1152] then `proj.0` Conv [4608,1152,2,2] stride 2,
  GELU, `proj.2` Conv [3072,4608,1,1]. Every ViT conv/linear has output bias.
  Append `image_newline`[D] to **each** row, flatten to [(h/2)(w/2+1),D].
  The language positions for a single frame at offset p are (p,p+row,p+column)
  including newline. The CLI stops at image features; it does not splice them into text.

## Evidence and limits

See [L0 ledger](../control/ledger/L0-oracle-and-spec.json). Compared against
the [README-specified PR](https://github.com/huggingface/transformers/pull/50903)
at the pinned source above, **not** an AutoModel load: ran its eager module
bodies on CPU with meta construction, renamed real weights, lazy rows/experts,
independent safetensors reads, official INT4 unpack and separate FP8 bit decode.
For the full fixture, exact residuals at 0/1/2/11/21/31/41, six routed-ID
arrays, L0/L1 raw index scores and all 604,160 logits. Last top IDs [5586,15641,30558,220,30443].
Compared the isolated vision path and AngelSpec draft operators on the same
prefix contexts separately. DSA synthetic mask checks include 2,053 tokens;
no full long-context decode, combined image/text, native A8, BF16 or GPU
parity claim. Check first differing stage, routes and hash indices before
comparing final scores. Changing CPU backend, thread count or reduction order
may change low bits and even downstream top-k choices.
