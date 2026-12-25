# R2 Wave 7: Exact `cold_bytes(V)` Curve on L5 Traces, Cold-Only Mixed-Bit AVX2 Format & Async Promotion Slack

Continue in your persistent session. `docs/research/R2-wave6-verify97-and-prefill.md` is committed to `main`.

## Direction for Wave 7 (Zero GPU usage)
1. **Exact `cold_bytes(V)` & Optimal $V^*(p)$ Curve on L5's Real Held-Out Traces**:
   - Using L5's real held-out routing traces (`tracks/hotset/`), compute the exact empirical `cold_bytes(V)` and `U_cold(V)` for every $V \in \{1, 2, 3, 4, 5, 6, 7, 8\}$ under L5's static hot-set!
   - Plot/tabulate the exact optimal verify width $V^*(p)$ and achievable net tok/s for $p \in \{0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95\}$ assuming a 3 ms DFly draft (L6 target) and 46.4 GB/s DDR4.
2. **Cold-Only Mixed-Bit AVX2 Packing (Breaking Past the Lossless DDR Floor)**:
   - Since lossless static hot-set leaves 4.785 GB cold weights at K=8 (~103 ms DDR), design an **AVX2-native cold-only 3-bit / mixed 2-3-4-bit packing layout** (keeping 100% of GPU-resident hot experts untouched lossless INT4-g128!) that has zero branch divergence and preserves L2's ~93% DDR4 bandwidth efficiency. Estimate exact net speedup and propose a 60-second logit/PPL quality check on L0's oracle.
3. **Async DDR-Slack Promotion Gain (58.55% → 65%+ with Zero Stall)**:
   - On L5's real multi-turn/held-out traces, simulate **strictly asynchronous promotion** (only issuing a 257 µs Radeon VII H2D copy during idle/GPU-only windows, bounded to ≤1–2 swaps/round) into 8–16 reserved Radeon VII slots per layer. Quantify realistic steady-state hit-rate gain over 58.55% static.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave7-vstar-and-coldbits.md`.
