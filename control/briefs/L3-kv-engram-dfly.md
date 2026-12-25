# L3: KV Cache / IndexPool Manager, Full Engram Pipeline & DFly2.1 Drafter Runtime

Read `CHARTER.md`, `docs/research/R1-web-systems.md`, `docs/research/R2-algo-math.md`, and `engine/core/tier_loader.hpp` first. Branch: `exp/L3-kv-engram-dfly`.

## Direction
L1 proved we can load the full 200.6 GiB model in 21.7s with 0 page-cache growth (Engram 64-row p50 = 611 µs, DDR4 read = 46.44 GB/s, GPU0 H2D = 6.51 GB/s, GPU1 H2D = 14.18 GB/s). Now build the three remaining runtime subsystems needed for end-to-end accelerated decode, under `engine/runtime/`:

1. **Dynamic VRAM/RAM Budget + KV Cache & IndexPool Manager**:
   - Extend/wrap L1's placement so we reserve explicit VRAM headroom for BF16 MLA KV cache (`12 DSA + 30 SWA-512`), IndexPool compressed keys, activations/workspace, and DFly2.1 (e.g., configurable `max_ctx` 4K / 32K / 128K), automatically adjusting GPU0/GPU1/RAM expert counts while staying safely under VRAM and 57 GiB RAM.
   - Implement clean KV append, SWA-512 ring/window indexing, IndexPool 4-token group management, and **speculative rollback** (commit prefix `0..7`, cleanly rewind rejected slots).
2. **Full Engram Runtime (CPU Hash + Async `O_DIRECT` AIO Prefetch + Residual Projection)**:
   - Implement the exact 4-layer (`[1,11,21,31]` 0-based) compressed-vocab hashing, async AIO prefetch overlapped ahead of compute, and exact BF16/FP32 residual math (verify against R1's 4 real row fixtures).
3. **DFly2.1 Speculative Drafter (`engine/runtime/dfly.*`)**:
   - Build the standalone 5-layer dense MLA drafter (`fuse012` + 5 MLA layers reusing target KV/Index `[25,29,33,37,41]` + FP8 private head + sequential INT4-g128 Logit Correction + confidence head `w_conf`) so it's ready to plug into the main 42-layer target engine in Wave 2/3, and benchmark its standalone 7-query draft latency on `oak-direct`.

Commit clean code + `control/ledger/L3-kv-engram-dfly.json` to `exp/L3-kv-engram-dfly` and push.
