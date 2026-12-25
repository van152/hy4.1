# L2: Core Hy4.1 Compute Kernels (Dual-AMD HIP + Hybrid RAM MoE)

Read `CHARTER.md` first. Branch: `exp/L2-core-kernels`.

## Direction
Build the high-throughput compute building blocks for `Hy4.1-flash-INT4` targeting our heterogeneous dual-AMD GPUs (`gfx1201` Wave32 + `gfx906` Wave64 via `/mnt/z/aiproject/qwen4-infra2/rocm102`) and Ryzen 9 3900X (AVX2) for RAM-resident MoE experts.

Your goal:
- Prototype and benchmark the critical kernels under `engine/kernels/` (or `tracks/`):
  1. **INT4-g128 packed MoE** (both GPU VRAM-resident batched unique-expert GEMV/GEMM and RAM-resident CPU AVX2 or streaming-to-GPU execution — measure both so we know which wins at batch $K=1$ vs $K=8$!).
  2. **MLA + SWA-512 / DSA** (including `FP8-block128` dequant/GEMM handling on both `gfx1201` and `gfx906` without native FP8, `gated_mla`, and `learnable_sink`).
  3. **iHC (`hc_mult=4`)** & **Compressed Indexer** (feel free to adapt from `qwen4-infra2`).
- Verify numerical correctness on synthetic/real weight slices and log achieved GB/s & microsecond timings on `oak-direct` in `control/ledger/L2-core-kernels.json`.

You own the kernel design and parallelization strategy.
