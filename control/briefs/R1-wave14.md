# R1 Wave 14: Final Grand Unification v3 Merge-Order Audit (`L18` + `L19` + `L20` + `L21`) & Turnkey User Quickstart

Continue in your persistent session. `docs/research/R1-wave13-pre-unification-audit.md` is committed to local `main`.

## Direction for Wave 14 (Zero GPU / zero SSH)
We have ~3.5 hours until our 07:50 morning wrap-up. Once `L19`, `L20`, and `L21` finish, we will run our final **Grand Unification v3** pass combining `L18` + `L19` + `L20` + `L21` into a single, rock-solid `main` with a turnkey `README.md` and `control/recover_and_verify.ps1`.

Audit and deliver:
1. **Cross-Branch Interface & Conflict Map (`L18` + `L19` + `L20` + `L21`)**:
   - Inspect `exp/L18-device-greedy-and-overlap` (already committed!) and the active `L19`/`L20`/`L21` worktrees (read-only) to identify exact file overlaps, shared headers (`tier_loader.hpp`, `target.hpp`, `decode.hpp`, `engram.cpp`, `vit_hip.hip`), and any subtle invariant regressions (57 GiB cap on A0+B25, 9-core affinity, 520-row SWA rollback, atomic tool-call guard, 64B device-greedy tie-breaking).
2. **Exact Turnkey Morning Quickstart (`docs/MORNING-QUICKSTART.md` draft)**:
   - Give the user a 1-page morning runbook: (a) reboot `oak-ubuntu` and check MCE logs, (b) run 1 command to push `main` and execute the staged 900s verification matrix, (c) start `hy4-server` (OpenAI + Anthropic + Vision + `--profile code`), (d) exact A/B commands to benchmark A0 vs B25, B=1 vs B=2/4 LC beam, W4 vs W2/3/4 cold compression, and global vs `code` domain profile!

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave14-final-merge-plan.md`.
