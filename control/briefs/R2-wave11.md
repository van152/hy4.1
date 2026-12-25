# R2 Wave 11: VRAM-Only Self-Speculative Drafting (Zero-DDR4 Hot-Experts-Only Draft) & Cutting Exposed Residual to 1/4

Continue in your persistent session. `docs/research/R2-wave10-lc-beam-and-50tps.md` is committed to local `main`.

## Direction for Wave 11 (Zero GPU / zero SSH)
Two bold, high-leverage algorithmic breakthroughs to analyze rigorously:

1. **VRAM-Only (Zero-DDR4) Self-Speculative Drafting / Cascade with DFly2.1**:
   - We ALREADY hold in our 32 GB VRAM: 100% of MLA/DSA/SWA + 100% of shared experts + 100% of iHC/Engram-proj/LM-head + **~58–62% of routed expert hits** (5,124+ hot experts).
   - A 42-layer forward pass that **skips cold RAM experts** (renormalizing only over VRAM-hit experts + shared expert) reads **ZERO bytes from DDR4** — running purely at 640–1024 GB/s GPU bandwidth!
   - Analyze mathematically (and test on L0's `oracle/run.py` / existing fixtures if possible!):
     * What is the wall-clock time of 1 VRAM-only draft token (or $K$-token DFly-draft → VRAM-only pre-verify → Full exact target verify **2-stage lossless cascade**)?!
     * Specifically: in a **DFly2.1 (3.9 ms, 7 tokens) → VRAM-Only Pre-Verify (~10 ms, 0 DDR4 bytes, filters out low-acceptance tokens!) → Full Target Exact Verify (only on surviving prefix $V_{\text{surv}}$!)** 3-stage lossless cascade: does filtering rejected DFly tokens BEFORE touching DDR4 RAM eliminate wasted cold-expert reads and push net tok/s past **40–50+ tok/s** with **100% lossless exact target parity**?!
2. **Concrete Schedule to Cut Exposed Non-MoE Residual to 1/4**:
   - In Wave 10 you noted cutting exposed non-MoE residual to 1/4 is needed for 40–50 tok/s. Give the exact overlap schedule across GPU0 + GPU1 + 9/10-core CPU that hides Attention/iHC/Engram/DFly/LM-head behind CPU cold-expert execution.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave11-vram-cascade-and-overlap.md`.
