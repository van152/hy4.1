# R1 Wave 15: Verdict-Checker Bug Fixes for `recover_and_verify.ps1`, Final Audit of L21/L22/L23 & Handoff Index

Continue in your persistent session. `docs/research/R1-wave14-final-merge-plan.md` and `docs/MORNING-QUICKSTART.md` are committed to local `main`.

## Direction for Wave 15 (Zero GPU / zero SSH)
We are in the final ~3 hours before 07:50 morning wrap-up. Make our overnight deliverable **airtight**:
1. **Exact Fixes for `control/recover_and_verify.ps1` Verdict Checker**:
   - You caught that the current verdict checker passed synthetic records with `V<=3`, zero leaf hits, and impossible VRAM peaks. Specify the exact predicate checks + negative unit tests needed so `recover_and_verify.ps1` is strictly fail-closed on real `oak-direct` runs.
2. **Audit `L21` (domain profiles) & `L22` (prefix tree + C=2) Integration Surfaces**:
   - Inspect `exp/L21-domain-hotset-profiles` and `exp/L22-prefix-tree-and-c2` worktrees (read-only) to map their exact conflict surfaces against `main` (`L20` + `L19` + upcoming `L23`) so our final pre-07:50 unification lane merges them with zero regressions to Anthropic `/v1/messages`, Vision HTTP, or the 57 GiB RAM cap.
3. **Update `docs/MORNING-QUICKSTART.md`** (if needed) to stay 100% synced with `main` and R2's Wave 14/15 findings.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave15-verdict-and-final-audit.md`.
