# R2 Wave 17: Exact Statistical A/B Protocol & Auto-Promotion Rules for the First 2 Hours on `oak-direct`

Continue in your persistent session. `docs/research/R2-wave16-layer-adaptive-bits.md` and updated `docs/research/R2-master-synthesis.md` are committed to local `main`.

## Direction for Wave 17 (Zero GPU / zero SSH)
We have built an extraordinary arsenal of opt-in accelerations (`A0` vs `B25`, `global` vs `code` profile, `B=1` vs `B=2/4` LC beam, `64B` device-greedy, `Q8_0` DSA KV, `W4` vs `HYCB 1.534×` vs `A70R 1.70×`, `C=1` vs `C=2`, `FP32` vs `compensated FP16` ViT).

Design a crisp, mathematically rigorous **2-Hour Live A/B Tuning & Auto-Promotion Protocol (`docs/research/R2-wave17-ab-protocol.md`)**:
1. **Paired A/B Experimental Design** (eliminating thermal/background jitter — remember L5's graveyard note that separate multi-second passes reversed the winner!): exact interleaved trial structure, minimum sample sizes, bootstrap confidence intervals, and exact promotion thresholds for each opt-in flag.
2. **Exact Quality Gate Thresholds** (logit max/L2, ordered Top-5, multi-domain perplexity delta $\Delta\text{PPL}$, 32K/128K needle recall) for each lossless vs approximate toggle (`Q8_0 KV`, `HYCB 1.534×`, `A70R 1.70×`, `compensated FP16 ViT`).
3. **Final Expected Speed Ladder**: exact milestone table showing where our measured live tok/s should land after each promoted flag (from L4's 11.27 → L7's 16.72 → post-RMSNorm DFly → coding profile 70.06% → B25+64B → HYCB 1.534×).

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave17-ab-protocol.md`.
