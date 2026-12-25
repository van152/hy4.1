# R2 Wave 2: Breaking the DDR4 Roofline Mathematically (Adaptive DFly, Hybrid Pipeline Overlap & Cold-Expert Compression)

Continue in your persistent session. Wave 1 (`docs/research/R2-algo-math.md`) is committed to `main` (alongside `docs/research/R1-web-systems.md` — feel free to cross-reference R1's exact DFly2.1 / Engram / INT4-g128 specs).

## Direction for Wave 2 (Zero GPU usage)
Your Wave 1 proof that naive `V=8` DFly verification needs >96.875% conditional acceptance under uniform routing is a massive insight. Now push the math further to **actually break past the naive ~20 tok/s DDR4 wall**:

1. **Optimal Online DFly Stopping & Confidence-Gated Verification**:
   - Formulate an exact closed-form (or microsecond-cheap) per-round decision rule using DFly2.1's built-in confidence head `p_conf[0..6]` and real cold-expert byte count to choose `V_eff ∈ {1..8}` dynamically — maximizing `E[accepted] / E[round_ms]`.
   - Analyze **two-stage / tree / suffix-assisted verification** and whether real-world MoE Zipfian skew (where top-25% hot experts in VRAM absorb 50–75% of routed hits!) shifts the DFly break-even point dramatically.
2. **Heterogeneous 3-Way Compute Overlap (9070 XT + Radeon VII + 3900X CPU)**:
   - Model the exact critical path of a 42-layer decode step when **18 GiB hot experts live in VRAM (HBM2 1024 GB/s + GDDR6 640 GB/s)** and **53 GiB cold experts run in-place on 3900X AVX2**.
   - Can we overlap CPU cold-expert execution with GPU hot-expert + shared-expert + MLA/IndexPool/DFly execution, or use **asymmetric layer-level expert budgeting** (e.g., allocating more VRAM slots to layers with flatter routing entropy and fewer to layers with sharper routing entropy)?
3. **Cold-Expert Bandwidth Breakers (Lossless & Controlled-Loss Tradeoffs)**:
   - Analyze mathematical options to cut cold RAM expert bytes read per token by 1.5–2.5× without destroying Hy4.1 quality: e.g., dynamic top-k / mass-threshold routing (summing top experts until cumulative probability ≥ τ), cold-expert 2–3 bit re-quantization vs exact 4-bit hot experts, or fused latent-space (`1536`) scheduling. Clearly separate **strictly lossless** vs **controlled-approximation** tracks.

Write/update under `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave2-breakthroughs.md`.
