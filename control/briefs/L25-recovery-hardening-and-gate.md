# L25: Fail-Closed Recovery Verdict Hardening (`recover_and_verify.ps1`) + Unified Offline Gate (`bench/offline_gate.py`)

Read `CHARTER.md`, `docs/research/R1-wave14-final-merge-plan.md`, `docs/MORNING-QUICKSTART.md`, `control/recover_and_verify.ps1`, and `control/recover_oak.sh` first. Branch: `exp/L25-recovery-hardening-and-gate`.

## Direction
R1 Wave 14 caught real loopholes in `control/recover_and_verify.ps1`'s verdict checker (it accepted synthetic runs with `V<=3`, zero leaf hits, and impossible VRAM peaks; did not enforce the 8-window 900s lock budget; and did not verify drain after completion). Meanwhile, we now have 24+ lanes of verified C++/HIP/Python/PowerShell code that need a single fail-closed offline regression gate AND a rock-solid 1-command morning recovery script.

Your goal:
1. **Harden `control/recover_and_verify.ps1` and `control/recover_oak.sh`**:
   - Close every verdict-checker loophole R1-W14 caught (strict schema, realistic VRAM/RAM physical bounds, non-zero leaf-hit & width checks, strict ordered Top-5, 8-window lock-time budget enforcement, clean post-run GPU/RAM drain check, and never pushing before local gate passes).
   - Add clean opt-in stages covering the full unified stack (L18 64B device-greedy, L19 WMMA ViT & coalesced Engram, L21 `--profile code`, L22 prefix tree & C=2, L24 `HY4_COLD_FORMAT=mixedbit`).
   - Add negative unit tests proving EVERY loophole (V<=3, zero leaf hits, impossible VRAM, partial NaN, swapped Top-5, incomplete drain) is strictly REJECTED!
2. **Build `bench/offline_gate.py`**:
   - A single unified offline CI/verification command runnable on Windows (and Linux) that runs all local Python, C++, PowerShell recovery, domain-profile, and memory-envelope checks and writes a clean summary to `control/ledger/L25-recovery-hardening-and-gate.json`.

Commit clean code + ledger to `exp/L25-recovery-hardening-and-gate`. Implementation is completely yours.
