# R2 Wave 6: Crushing K=8 Target Verify (301.8 ms → ≤97 ms), Co-Activation Clustering & Fast Long-Context Prefill

Continue in your persistent session. `docs/research/R2-wave5-waterfall-and-trees.md` is committed to `main`.

## Direction for Wave 6 (Zero GPU usage)
1. **The 301.8 ms → ≤97 ms K=8 Verify Blueprint**:
   - Dissect L4's exact K=8 301.834 ms breakdown (`control/ledger/L4-e2e-target-engine.json`) stage-by-stage and design the exact lossless stack (hot-expert residency, asymmetric per-layer VRAM budget, unpadded Zen 2 panel GEMM, zero-sync async overlap, and union-aware adaptive `V_eff`) to drive verify under 97 ms.
2. **Co-Activation Graph Partitioning & Contiguous Expert Packing**:
   - In 41 MoE layers with top-16 routing, experts frequently co-activate in cliques. Analyze whether placing co-activating cliques together on the same GPU (Radeon VII HBM2 vs 9070 XT) + contiguous packing reduces cross-device activation scatter/gather and improves cache locality.
3. **Fast 32K–128K Prefill Schedule (Hybrid AVX2 + Radeon VII Streaming)**:
   - Cross-reference `docs/research/R1-wave4-prefill-and-hipgraph.md` (Radeon VII streaming crossover ~450–575 tokens) and formulate the optimal chunked prefill schedule (overlap Engram AIO + MLA + GPU hot experts + Radeon VII double-buffered cold experts + CPU AVX2 residual experts) to minimize 32K/128K TTFT on `oak-direct`.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave6-verify97-and-prefill.md`.
