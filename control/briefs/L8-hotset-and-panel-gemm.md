# L8: Wire L5 Asymmetric Hot-Expert Placement into Tier Loader + Zen 2 Unpadded Panel GEMM + Q8_0 MLA KV

Read `CHARTER.md`, `tracks/hotset/`, `engine/core/tier_loader.hpp`, `engine/kernels/`, `engine/target/`, `docs/research/R1-wave5-kvquant-and-promotion.md`, and `docs/research/R2-wave3-topology-and-spec.md` first. Branch: `exp/L8-hotset-and-panel-gemm`.

## Direction
L5 just proved on 2.12M real expert selections that **asymmetric per-layer static hot-expert placement** jumps held-out GPU hit rate from **25.39% → 58.55%** (-44.45% RAM reads, **1.61× faster K=1**, **1.71× faster K=8** with real `U(8) = 67.97`) with ZERO runtime transfer overhead! Meanwhile, R1 Wave 5 showed DSA-only Q8_0 MLA KV frees ~720 MiB on GPU0 (+206 single-layer hot-expert slots), and R2 Wave 3 showed Zen 2 unpadded multi-token panel GEMM eliminates wasted padded rows when `m = 2..8` tokens hit the same cold expert.

Your goal:
1. **Integrate asymmetric per-layer hot-expert placement natively into `engine/core/tier_loader` + `engine/target/`** (loading L5's profiled per-layer expert-to-device map directly at startup so hot experts land in VRAM and cold experts land in RAM with zero duplicate copies).
2. **Upgrade CPU AVX2 cold-expert execution for $K = 2..8$** to **unpadded multi-token panel GEMM** (reading each 3.48 MiB cold expert once for all $m$ tokens that routed to it, eliminating padded-row compute).
3. **Optional / bonus if clean**: add DSA-only Q8_0 MLA KV (keeping BF16 RoPE) to reclaim extra GPU0 hot-expert slots while verifying golden/recall parity.
4. Measure exact end-to-end **K=1 decode tok/s** and **K=8 batch verify latency (ms & pos/s)** on `oak-direct` vs L4's baseline (11.27 tok/s K=1, 301.8 ms K=8), verifying L0 golden parity, and log to `control/ledger/L8-hotset-and-panel-gemm.json`.

Implementation is completely yours.
