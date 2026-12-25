# R2 Wave 9: Post-Bugfix DFly (`AL=3.0+`) Combined Ceiling, 10-Core Zen 2 Panel Schedule & Next Leap Beyond 40–60 tok/s

Continue in your persistent session. `docs/research/R2-wave8-l7replay-and-allocator.md` is committed to local `main`.
**CRITICAL NEW FACT from R1 Wave 8 (`docs/research/R1-wave8-core911-and-al-audit.md`)**: L7 fed the **PRE-RMSNorm** hidden state to DFly2.1 instead of **POST-RMSNorm** (which SGLang & L0 oracle use) — that bug artificially depressed L7's core `AL` to 1.23–2.29!

## Direction for Wave 9 (Zero GPU / zero SSH)
1. **Re-Model the Combined Stack After Fixing L7's Pre-RMSNorm DFly Bug**:
   - Combine: (a) fixed post-RMSNorm DFly2.1 (`AL` in the realistic 2.85–3.8 range per SGLang), (b) L6's 3.93–4.73 ms DFly, (c) L7's 3.54 ms sync-kill, (d) 5,864 VRAM hot-expert slots (L8's 5,658 + 206 Q8_0 MLA KV slots) with optimal per-layer asymmetric allocation, (e) L8's unpadded AVX2 `m=1..8` panel GEMM, and (f) optional W2/3/4 1.53× cold compression.
   - Give the exact calibrated $V^*$ table and predicted net tok/s across `AL ∈ {2.5, 3.0, 3.5, 4.0, 5.0}`.
2. **10-Core (Excluding 3900X Cores 9 & 11) Zen 2 Panel GEMM Load-Balancing Math**:
   - Because physical cores 9 & 11 (in CCX3) showed intermittent AVX2 errors in L8, we will pin AVX2 MoE to the remaining **10 healthy physical cores** (or 9 cores across CCX0/1/2). Derive the optimal work-stealing / expert-splitting granularity across 3 CCXs (9 cores) vs 4 asymmetric CCXs (10 cores) to minimize tail latency on `m=1..8` cold experts while saturating DDR4.
3. **Next Algorithmic Breakthrough Beyond 40–60 tok/s**:
   - What genuinely new mathematical/algorithmic idea (e.g., **DFly2.1 confidence-weighted Top-2 branching at slot 0–1**, **cross-round expert-aware draft reranking**, or **residual-guided cold-expert early-exit**) gives the biggest additional multiplier once the post-RMSNorm DFly + hot-set + panel-GEMM stack is unified?

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave9-postbugfix-and-10core.md`.
