# R1 Wave 9: Deep Bug/Parity Audit of `engine/target/` & `engine/runtime/` + Post-Reboot Recovery & Integration Plan

Continue in your persistent session. Your Wave 8 catch — **L7 feeding pre-RMSNorm hidden state to DFly2.1 instead of post-RMSNorm** — is huge! `docs/research/R1-wave8-core911-and-al-audit.md` is committed to local `main`.

## Direction for Wave 9 (Zero GPU / local codebase audit)
1. **Line-by-Line Parity & Stability Audit of `engine/target/` + `engine/runtime/` + `engine/core/`**:
   - Hunt for ANY OTHER silent mismatches like the DFly pre-norm bug:
     * Check `engine/target/` against `docs/model_spec.md` & `oracle/run.py` for: (a) SWA-512 ring boundary & speculative rollback (remember R1-W3's 7-row overwrite risk!), (b) DSA IndexPool 4-token group boundary & causal prefix during K>1 speculative verify & rollback, (c) Engram last-2-token state across speculative commit/reject, (d) `routed_scaling_factor`, `swiglu_limit`, `learnable_sink`, `gated_mla`, and `host_limit` RAM guard.
   - Produce a crisp bug/fix table with exact file paths & line numbers so our integration lane fixes every single one in one sweep.
2. **Exact Post-Reboot `oak-direct` Bring-Up & Verification Runbook**:
   - Write a minimal, safe, ordered bring-up sequence for when `oak-direct` comes back online: (1) MCE/kernel crash log check (`journalctl -k -b -1`), (2) core 9/11 isolation (`taskset` / `OMP_PLACES`), (3) pushing local `main` + `L7`/`L8`/`L9`/`L10`/`L11` branches, (4) running the unified mega-integration benchmark.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave9-code-audit.md`.
