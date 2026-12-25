# R2 Wave 8: Calibrating Online $V^*(p)$ on L7's 94 Real Rounds + Breaking Past 35–50 tok/s with Cold-Only Mixed-Bit + Layer-Adaptive Allocation

Continue in your persistent session. `docs/research/R2-wave7-vstar-and-coldbits.md` and `L7-spec-e2e-and-sync-kill` (with 94 real speculative rounds in `control/ledger/L7-spec-e2e-and-sync-kill.json`) are committed to local `main`. (`oak-direct` is currently offline — work purely locally on `E:\dev\projects\hy4\hy4-infra`.)

## Direction for Wave 8 (Zero GPU / zero SSH)
1. **Replay & Optimize Online $V^*(p)$ Directly on L7's 94 Real Rounds**:
   - Load `control/ledger/L7-spec-e2e-and-sync-kill.json` (code, math, zh, en, fib, seq — 94 real rounds with actual `w_conf`, accepted prefix, cold bytes, and timings!).
   - Simulate your Wave 7 `V*(p) = {1,1,2,2,3,5,8}` + L6's `3.93–4.73 ms` DFly + 60ns Suffix + L8's `61.09%` hot-set on those exact 94 rounds!
   - Produce the exact calibrated decision table / formula (`V_eff` as a function of `w_conf` + EMA of recent acceptance + Suffix match) that **never regresses below serial on math/en** while maximizing net tok/s on code/zh/fib/seq!
2. **Exact Per-Layer Asymmetric Expert Allocation Optimizer (Using L5's 2.12M Real Routes + R1-W5's +206 Q8_0 MLA KV Slots)**:
   - Remember L5 already gave 61.09% hit rate in L8 with uniform per-layer slot counts (`13 GPU0 + 103 GPU1`).
   - Run an exact greedy/DP marginal-gain allocator across all 41 MoE layers on L5's real traces (`tracks/hotset/`) where each layer gets a *different* number of VRAM expert slots (allocating MORE VRAM slots to sharp-Zipf layers and FEWER to flat-entropy layers!) plus the +206 extra slots from DSA-only Q8_0 MLA KV. How high does held-out GPU hit rate climb (61% → 65–70%?)?
3. **Exact Specification of Branchless AVX2 Cold-Only 2/3/4-bit Kernel**:
   - Turn your Wave 7 1.50× cold-only mixed-bit format into a crisp C++/AVX2 packing + dequant spec (exact byte layout, scale quantization, sensitivity metric on real weights) so a frontline builder can implement & PPL-screen it cleanly in one lane.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave8-l7replay-and-allocator.md`.
