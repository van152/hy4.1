# R2 Wave 5: L4 Bottleneck Dissection, Online Hot-Expert Promotion Math & Expert-Union-Aware Speculative Trees

Continue in your persistent session. `docs/research/R2-wave4-frontier.md` and `L4-e2e-target-engine` (first 42L E2E target decode: **11.27 tok/s K=1**, **26.50 pos/s K=8**, breakdown: CPU MoE 42.33 ms + PCIe/sync 18.95 ms + GPU/other 27.4 ms) are now in `main`.

## Direction for Wave 5 (Zero GPU usage)
1. **Exact Path from L4 (11.27 tok/s) → 30 → 60+ tok/s**:
   - Inspect `control/ledger/L4-e2e-target-engine.json` and decompose every millisecond of L4's 88.7 ms/tok (K=1) and 301.9 ms/8-row (K=8). Give our upcoming Wave 4/5 builders an exact ranked waterfall of lossless millisecond cuts.
2. **Online Topic-Adaptive Hot-Expert Promotion Theory**:
   - Suppose Radeon VII holds ~100–110 hot experts/layer and can asynchronously promote 1 expert (3.48 MiB) in ~245 µs over PCIe Gen3 x16. Formulate a provably low-regret online promotion/eviction policy (EWMA / Count-Min / hysteresis threshold) that adapts within ~10–20 tokens when a user switches from English prose to C++ code or math, without thrashing or competing with DDR4 decode threads.
3. **Novel Algorithmic Breakthrough — Expert-Union-Aware Speculative Tree / Draft Scheduling**:
   - Once L6 drives DFly2.1 down to ~2–3 ms, we can afford richer draft selection (e.g., top-2 branching at low-confidence slots or Suffix + DFly hybrid).
   - For a hybrid VRAM+RAM MoE, verifying token $t$ is almost FREE if its routed experts are already in VRAM or already in the batch's cold-expert union, and EXPENSIVE if it pulls 12 new cold RAM experts!
   - Formulate **exact expert-union-aware tree/prefix verification** (and/or lossless exact rejection sampling with tree proposals) that maximizes `E[accepted_tokens] / T_round(cold_union_bytes)`.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave5-waterfall-and-trees.md`.
