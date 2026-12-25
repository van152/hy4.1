# L7: E2E Speculative Decoding (DFly2.1 + Adaptive Width) & Kill 18.95 ms Sync Overhead

Read `CHARTER.md`, `engine/target/target.hpp`, `engine/runtime/`, `control/ledger/L4-e2e-target-engine.json`, and `docs/research/R2-wave3-topology-and-spec.md` first. Branch: `exp/L7-spec-e2e-and-sync-kill`.

## Direction
L4 just gave us a clean, exact 42-layer end-to-end target baseline at **11.27 tok/s (88.7 ms/tok)** with a crystal-clear bottleneck breakdown:
- CPU MoE: **42.33 ms/tok** (L5 is attacking this via hot-expert placement right now)
- **PCIe transfer & sync: 18.95 ms/tok**
- **Remaining GPU / Attention / Launch / Engram / LM head: ~27.4 ms/tok**
- **DFly2.1 Speculative Decoding: not yet wired end-to-end!**

Your goal (two massive levers on `engine/target/`):
1. **Slash the 18.95 ms/tok PCIe/sync + 27.4 ms/tok GPU/launch overhead** in `engine/target/`:
   - Eliminate unnecessary host syncs, overlap GPU0/GPU1/CPU MoE & Engram AIO asynchronously, capture single-GPU fixed-shape HIP Graphs (per R1-W4 findings: keep cross-GPU handoff & AIO outside graphs), and/or test R2's reduced-sync topology — pushing target-only K=1 decode well past **15–20+ tok/s** without losing L0 golden parity!
2. **Wire L3's DFly2.1 drafter end-to-end into L4's 42-layer target engine** with exact greedy acceptance + rollback AND adaptive verify width (`V_eff ∈ {1..8}` based on confidence / cold-expert bytes):
   - Prove **exact greedy token-for-token parity** vs target-only across real multi-token generations (code, math, CN/EN QA).
   - Measure real end-to-end **net speculative decode tok/s**, real **average accepted length (`AL`)**, and per-round breakdown (draft ms, verify ms, cold-expert bytes, sync ms) on `oak-direct`.

Log all measurements to `control/ledger/L7-spec-e2e-and-sync-kill.json`, commit to `exp/L7-spec-e2e-and-sync-kill`, and push. Implementation is completely yours.
