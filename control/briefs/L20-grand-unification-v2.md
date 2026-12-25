# L20: Grand Unification v2 (Unify L15 LC-Beam/Audit/Recovery + L16 Anthropic/Vision/Handoff/Loader onto L17+L13 Main)

Read `CHARTER.md`, `SCOREBOARD.md`, `docs/research/R1-master-synthesis.md`, and inspect `exp/L15-lc-beam-and-audit-fixes` & `exp/L16-anthropic-vision-handoff` first. Branch: `exp/L20-grand-unification-v2`.

## Direction
`main` currently contains `L0..L7, L10..L13, L17` (113 dual-arch kernels, B25 topology + VRAM cascade, Q8_0 MLA KV). Two major verified branches are ready to unify cleanly onto `main`:
- `exp/L15-lc-beam-and-audit-fixes`: LC Beam `B=2/4` + equal-budget Top-2 leaf swap + audit fixes (57 GiB cap, 9/10-core safe affinity, partial NaN rejection, strict ordered Top-5) + `control/recover_and_verify.ps1` / `recover_oak.sh`.
- `exp/L16-anthropic-vision-handoff`: Anthropic `/v1/messages` + OpenAI + Vision HTTP + 849-boundary atomic tool-call guard + L9→L10 520-row SWA state handoff + L12/L13 fused fast cold-load.

Your goal:
1. **Cleanly unify `exp/L15-lc-beam-and-audit-fixes` and `exp/L16-anthropic-vision-handoff` onto `main`** with zero regressions:
   - Ensure BOTH `A0` and `B25` enforce the explicit **57 GiB `host_limit`**, safe **9/10-core affinity**, partial-NaN rejection, and strict ordered Top-5;
   - Ensure `control/recover_and_verify.ps1` / `recover_oak.sh` also covers L16/L17 checks (Anthropic/Vision HTTP, L9→L10 handoff, B25/cascade parity).
2. **Verify everything end-to-end offline** (and on `oak-direct` if reachable!):
   - Full C++ host + dual-arch (`gfx1201`/`gfx906`) AMD IR compilation check across all targets;
   - Full C++ unit tests (LC beam B=1/2/4, Top-2 leaf swap, B25/cascade 64 cases, L9→L10 44 handoff cases, L12/L13 fused loader 25 cases + 7 fault-injection cases);
   - Full Python regression suite (OpenAI, Anthropic, Vision, tool-truncation guard, `bench/`, recovery script tests).

Commit clean unified code + `control/ledger/L20-grand-unification-v2.json` to `exp/L20-grand-unification-v2`. Implementation is completely yours.
