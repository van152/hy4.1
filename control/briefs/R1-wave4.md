# R1 Wave 4: High-Speed Prefill (VRAM+RAM MoE Crossover), ROCm HIP Graph Quirks & Practical Eval Suite

Continue in your persistent session. `docs/research/R1-wave3-pcie-and-serving.md` is committed to `main`.

## Direction for Wave 4 (Zero GPU usage)
1. **Chunked Prefill Crossover (Ryzen 3900X AVX2 vs Radeon VII 14.2 GB/s PCIe Streaming)**:
   - For decode ($K=1..8$), L2 proved AVX2 in-place beats PCIe weight streaming by 6–10×.
   - For **prefill** ($B = 64, 128, 256, 512, 1024$ tokens/chunk), each cold expert is hit by $m \approx B \cdot 16 / 512$ tokens (e.g. $m=16$ at $B=512$!). Compute the exact compute/bandwidth crossover $B^*$ where double-buffered PCIe streaming to Radeon VII (14.2 GB/s H2D, 13.4 TFLOPS FP16) + 9070 XT (6.5 GB/s H2D, much higher FP16/WMMA TFLOPS) beats 3900X AVX2, and how to overlap H2D with GPU compute + Engram AIO prefetch for fast 32K–128K TTFT.
2. **ROCm / HIP Graph & Async Multi-Device Quirks (`gfx1201` + `gfx906`)**:
   - Research real-world ROCm 7.x / HIP Graph pitfalls (stream capture restrictions, multi-GPU event sync, `hipHostMalloc` vs `hipHostRegister` mapped polling, `rocBLAS`/`hipBLASLt` workspace capture) and cross-check what worked vs failed in `/mnt/z/aiproject/qwen4-infra2/main/GRAVEYARD.md` (read-only).
3. **Compact End-to-End Local Benchmark & Acceptance Spec (`bench/`)**:
   - Design a lean, high-signal local eval contract covering: (a) L0 golden logit parity, (b) coding/reasoning/CN-EN real decode tok/s + real DFly2.1 `AL`, (c) 32K/128K needle recall & TTFT, (d) `hy_v4` tool-calling & reasoning SSE, (e) 1-image ViT QA.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave4-prefill-and-hipgraph.md`.
