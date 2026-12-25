# R2 Wave 14: Build Verified Per-Domain Hot-Set Profile Tables (`code`/`math`/`zh`/`en`/`global`) + Fast Profile Morphing Math

Continue in your persistent session. Your Wave 13 discovery — **coding held-out GPU hit rate jumping from 46.99% → 70.06% (-0.552 GB/tok cold reads, 100% lossless!)** at identical 5,207 VRAM slots — is a massive practical win! `docs/research/R2-wave13-domain-profiles-and-batching.md` is committed to local `main`.

## Direction for Wave 14 (Zero GPU / zero SSH)
1. **Generate & Verify Exact Per-Domain Profile Tables (Compatible with `engine/core/expert_plan.hpp`)**:
   - Inspect `engine/core/expert_plan.hpp` and `tracks/hotset/` on `main`, and analyze the exact cross-domain generalization matrix (train on domain $A$ → held-out hit rate on domain $B$, for all $5 \times 5$ pairs + `code+en` and `code+zh` coding-assistant blends!).
   - Quantify the exact cold-read and decode tok/s lift on **coding** when combining **70.06% coding-profile hit rate + post-RMSNorm DFly2.1 + 1.534× cold-only W2/3/4 compression**!
2. **Fast Session-Boundary Profile Morphing**:
   - When a user switches from `code` to `zh` or `math` between requests, only the symmetric difference $\Delta$ of hot experts needs to swap! Compute the exact size of $\Delta$ (in MiB and ms at 14.18 GB/s Radeon VII H2D/D2H) between every pair of domain profiles, and design a clean idle-window profile morphing protocol.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave14-domain-matrix-and-morph.md`.
