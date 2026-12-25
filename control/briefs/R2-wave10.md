# R2 Wave 10: Exact Math for Same-Width LC Lookahead Beam, Equal-Budget Leaf Swap & Breaking Past 30→50 tok/s

Continue in your persistent session. `docs/research/R2-wave9-postbugfix-and-10core.md` is committed to local `main`.

## Direction for Wave 10 (Zero GPU / zero SSH)
Your **Same-Width LC Lookahead Single-Chain** idea (reusing DFly2.1's already-computed 5-layer MLA hidden states to run a tiny beam search inside the cheap 0.84 ms LC head so we pick a higher-acceptance chain of the SAME verify width $V^*$ with ZERO extra cold-expert bytes!) is genuinely brilliant.

Push this and the next frontier to implementation-ready precision:
1. **Exact Algorithm & Cost Model for Same-Width LC Lookahead (`B = 2, 4`)**:
   - Because DFly2.1's 5-layer MLA is block-parallel and independent of previous sampled tokens, ONLY the lightweight INT4-g128 Logit Correction (`LC`, 0.84 ms total for 7 slots!) depends on `prev_s`!
   - Formulate a **batched beam-$B$ (`B=2` or `B=4`) LC lookahead** (where `W_gate/W_up/W_down/W_out` are read ONCE per slot for all $B$ beam candidates — almost zero extra memory bandwidth!), scoring joint log-prob + `w_conf`, and selecting the best single chain of length $V^*$ (or equal-budget Top-2 leaf swap).
   - Quantify exact latency delta (ms) vs expected `AL` gain!
2. **Exact GPU0/GPU1 VRAM Split Fix (Preventing the 467.8 MB GPU0 Overflow You Caught!)**:
   - Give the exact corrected per-device slot caps for GPU0 (9070 XT) vs GPU1 (Radeon VII) under: (a) Text-only 4K/32K/128K with BF16 KV vs DSA-only Q8_0 KV, and (b) B25 layer-split topology (where layers 25..41 + all 5 DFly taps live on Radeon VII!).
3. **True 40–60+ tok/s Breakthrough Audit**:
   - Given our exact physics (DDR4 46.4 GB/s, 10/9 healthy cores, 71.35 GiB MoE, 32 GB VRAM), what is the **minimum set of changes** (combining lossless + controlled-approx tracks) that mathematically crosses **40 tok/s** and **50 tok/s** on general coding/chat prompts (not just Fibonacci)?

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave10-lc-beam-and-50tps.md`.
