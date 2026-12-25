# L21: Per-Domain Hot-Expert Profiles (Coding 46.99% → 70.06% GPU Hit, -0.552 GB/tok) + Symmetric-Diff Profile Morphing

Read `CHARTER.md`, `docs/research/R2-wave13-domain-profiles-and-batching.md`, `tracks/hotset/`, `engine/core/expert_plan.hpp`, and `engine/target/` first. Branch: `exp/L21-domain-hotset-profiles`.

## Direction
R2 Wave 13 just proved on L5's 2.12M real routing traces (`tracks/hotset/`) that at the **exact same VRAM slot budget (5,207 slots)**, a **coding-specialized hot-expert profile** jumps held-out coding GPU hit rate from **46.99% → 70.06%** (cutting **0.552 GB/tok** of cold RAM reads on coding, and **0.317 / 0.303 GB/tok** on math / Chinese QA — 100% lossless, zero extra memory, zero runtime overhead!).

Your goal:
1. **Generate & Embed/Load Verified Per-Domain Hot-Expert Profiles (`global`, `code`, `math`, `zh`, `en`, plus `code_zh` coding-assistant blend)** from L5's real traces (`tracks/hotset/`) supporting BOTH `A0` and `B25` topologies under strict per-card VRAM caps (no GPU0 overrun!).
2. **Wire `--profile` / `HY4_EXPERT_PROFILE` into `engine/core/expert_plan.hpp`, `tier_loader`, `engine/target/`, and `engine/server/`**:
   - Include a clean **idle-window symmetric-difference ($\Delta$) profile morpher** that computes the minimal expert swap set between any two profiles (e.g., `code ↔ zh`) and swaps atomically between requests without touching unchanged hot experts or breaking the 57 GiB RAM guard.
3. **Verify thoroughly offline** (and on `oak-direct` if reachable!):
   - Exact held-out GPU hit-rate verification across all 5 domains + `code_zh` blend on L5's traces;
   - Symmetric-diff $\Delta$ swap size, atomicity, and fault-injection tests;
   - Full C++ host + dual-arch (`gfx1201`/`gfx906`) AMD IR compilation check + Python regression tests.

Commit clean code + `control/ledger/L21-domain-hotset-profiles.json` to `exp/L21-domain-hotset-profiles`. Implementation is completely yours.
