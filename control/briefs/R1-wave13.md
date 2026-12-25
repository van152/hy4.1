# R1 Wave 13: Pre-Unification Audit of L17 (B25+Cascade), L15 (`recover_and_verify.ps1`) & Final Release Checklist

Continue in your persistent session. `docs/research/R1-master-synthesis.md` is committed to local `main`.

## Direction for Wave 13 (Zero GPU / zero SSH)
We are preparing our **Final Grand Unification v2** (`main` already has `L0..L7, L10..L13, L17`; `L15` is complete on its branch; `L16`, `L18`, `L19` are actively building).

Audit and verify:
1. **L17 (`main`) Safety & A0 Guard Audit**:
   - Inspect `engine/core/tier_loader.cpp`, `engine/target/layout.hpp`, and `engine/target/target.cpp` on `main` to list the exact line-level fixes needed so BOTH `A0` and `B25` enforce the 57 GiB RAM cap, safe 9/10-core affinity, and strict NaN/ordered-Top5 checks.
2. **Audit `exp/L15-lc-beam-and-audit-fixes` Recovery Scripts (`control/recover_and_verify.ps1`, `control/recover_oak.sh`)**:
   - Cross-check L15's recovery scripts against your 8-window 900s verification matrix (`R1-master-synthesis.md`) and list any missing checks (e.g., testing L17 B25/cascade, L16 Anthropic `/v1/messages`, L18 device-greedy, L19 WMMA ViT & coalesced Engram) so our final unification script covers EVERY lane cleanly.
3. **Final Overnight Release Packaging**:
   - Check `README.md` (currently missing!), quickstart CLI usage (`hy4-server` + `hy4-engine` + `bench`), and systemd service template so the user wakes up to a crystal-clear, turnkey repo.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave13-pre-unification-audit.md`.
