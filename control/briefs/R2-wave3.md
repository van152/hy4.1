# R2 Wave 3: Optimal 3-Way Device Topology, Zen 2 Multi-Token Panel GEMM Math & Hybrid Suffix+DFly Speculation

Continue in your persistent session. `docs/research/R2-wave2-breakthroughs.md` is committed to `main`.

## Direction for Wave 3 (Zero GPU usage)
Push the math directly into our next implementation wave (Wave 3/4 builders will implement your winning designs):

1. **Provably Optimal 3-Way Topology (GPU0 9070 XT vs GPU1 Radeon VII vs 3900X CPU)**:
   - Remember L1's measured PCIe asymmetry: **GPU0 (9070 XT) H2D/D2H = 6.5 GB/s**, **GPU1 (Radeon VII) H2D/D2H = 14.2 GB/s** (2.2× faster PCIe AND 1.6× higher HBM2 bandwidth: 1024 vs 640 GB/s!), while GPU0 has faster compute (Wave32 RDNA4).
   - Mathematically compare two topologies for 42-layer decode (both K=1 and K=4..8):
     * **Topology A (Asymmetric Island)**: Keep all 42-layer hot MLA/DSA/SWA/iHC/DFly/KV on **GPU0** (or GPU1), and dedicate the other GPU's ~15 GiB VRAM almost purely to **Hot MoE Experts** (eliminating cross-GPU KV/attention hops!).
     * **Topology B (Pipeline-Split Layers)**: Split layers `[0..M)` on GPU0 and `[M..42)` on GPU1 (only 1 cross-GPU activation hop per token!).
   - Derive exact per-token PCIe sync count, H2D/D2H latency, VRAM expert capacity, and total wall-clock floor for both topologies.
2. **Zen 2 (Ryzen 3900X) Multi-Token Cold-Expert Panel Reuse (`m = 1..8` tokens/expert)**:
   - When verifying `V_eff` tokens, a cold RAM expert hit by `m` tokens reads its 3.48 MiB weights **once** instead of `m` times.
   - Derive optimal Zen 2 cache-blocking (`32 KiB L1D / 512 KiB L2 / 4×16 MiB L3`) and thread-partitioning (across experts vs within an expert) for `m=1..8`, including exact roofline speedup vs L2's `m=1` 43.14 GB/s AVX2 baseline.
3. **Zero-Cost Suffix/N-gram + DFly2.1 Hybrid Speculation**:
   - Analyze combining a microsecond-cheap context suffix-automaton / prompt-lookup drafter with DFly2.1 (e.g., when suffix hits, skip or extend DFly to verify longer high-confidence spans where acceptance approaches 95–100%, breaking the DDR4 wall on coding/editing/long-context!).

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave3-topology-and-spec.md`.
