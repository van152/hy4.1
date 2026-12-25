# L15: Same-Width LC Lookahead Beam (B=2/4) + R1-W9 Audit Bug Fixes + Post-Reboot Recovery Script

Read `CHARTER.md`, `docs/research/R1-wave9-code-audit.md`, `docs/research/R2-wave9-postbugfix-and-10core.md`, `engine/runtime/dfly.hpp`, `engine/runtime/draft_lc.hpp`, and `engine/target/` first. Branch: `exp/L15-lc-beam-and-audit-fixes`.

## Direction
Two high-leverage deliverables (build, cross-compile to dual-arch AMD device IR, and unit-test locally on Windows; if `oak-direct` comes back online, run live verification too!):

1. **Same-Width LC Lookahead Beam (`B = 2, 4`) + Equal-Budget Top-2 Leaf Swap (`engine/runtime/draft_lc.hpp`, `dfly.*`, `hybrid.hpp`)**:
   - Per R2 Wave 9: DFly2.1's 5-layer MLA hidden states are independent of `prev_s`, so running a tiny batched beam search (`B = 2` or `B = 4`) inside the cheap 0.84 ms INT4-g128 Logit Correction (`LC`) head reads `W_gate/W_up/W_down/W_out` ONCE per slot across all `B` beam candidates and picks the highest joint-probability single chain of the **exact same verify width $V^*$** — **zero extra target verify rows, zero extra cold-expert bytes!**
   - Keep `B=1` (original greedy chain) as default/toggle for clean A/B comparison, and verify exact numerical equivalence at `B=1` plus unit tests for `B=2/4` beam selection & rollback.
2. **Fix All 3 Concrete Bugs from R1 Wave 9's Code Audit + One-Command Post-Reboot Recovery (`control/recover_and_verify.ps1`)**:
   - Fix in `engine/target/`: (a) wire explicit 57 GiB `host_limit` hard guard + `cpu_affinity.hpp` safe-core pinning (defaulting to 9/10 healthy cores excluding 3900X cores 9 & 11 / SMT 21 & 23), (b) close partial-NaN bypass in validation checks, (c) enforce strict **ordered** Top-5 parity in the parity checker.
   - Write a clean, idempotent `control/recover_and_verify.ps1` following R1-W9's runbook (collect MCE/kernel logs -> verify safe cores -> push branches -> run staged parity & speed suite).

Commit clean code + `control/ledger/L15-lc-beam-and-audit-fixes.json` to `exp/L15-lc-beam-and-audit-fixes`. Implementation is completely yours.
