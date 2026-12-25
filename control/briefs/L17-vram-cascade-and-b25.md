# L17: B25 Asymmetric Layer-Split Topology + VRAM-Only (Zero-DDR4) Lossless Speculative Cascade

Read `CHARTER.md`, `docs/research/R2-wave3-topology-and-spec.md`, `docs/research/R2-wave10-lc-beam-and-50tps.md`, `engine/core/tier_loader.hpp`, and `engine/target/` first. Branch: `exp/L17-vram-cascade-and-b25`.

## Direction
Two high-leverage architectural breakthroughs on top of `main` (L13 Grand Unification v1) — implement as clean opt-in runtime modes so we can A/B test them head-to-head on `oak-direct` right after reboot:

1. **B25 Asymmetric Layer-Split Topology (`HY4_TOPOLOGY=B25` vs default `A0`)**:
   - Split layers `[0..24]` on GPU0 (RX 9070 XT) and `[25..41]` + all 5 DFly2.1 KV/IndexPool taps `[25,29,33,37,41]` on GPU1 (Radeon VII HBM2), eliminating duplicate embeddings (saving 0.691 GiB) and cutting per-round DMAs from 164 → 86!
   - Enforce R2 Wave 10's exact per-card physical VRAM slot caps (e.g., 4K BF16: `2,773 GPU0 / 2,351 GPU1` slots — re-selecting per-layer hot experts strictly by layer-to-device ownership, zero GPU0 overrun!).
2. **VRAM-Only (Zero-DDR4) Lossless Speculative Cascade (`HY4_VRAM_CASCADE=1`)**:
   - Add a 100% lossless 3-stage speculative verify option: `DFly2.1 (3.9 ms) → VRAM-Only Hot-Experts-Only Pre-Verify (0 bytes read from DDR4 RAM!) → Exact Full Target Verify (only on surviving prefix)`.
   - The final committed tokens are ALWAYS decided exclusively by the exact full target model (strict greedy parity vs serial!), while pruning low-probability draft tails before paying DDR4 cold-expert bandwidth.
3. **Verify thoroughly offline** (C++ host + dual-arch `gfx1201`/`gfx906` AMD IR compilation + unit tests for B25 capacity/placement/DMA reduction and VRAM-cascade lossless greedy parity & rollback; plus `oak-direct` if reachable).

Commit clean code + `control/ledger/L17-vram-cascade-and-b25.json` to `exp/L17-vram-cascade-and-b25`. Implementation is completely yours.
