# L28: Final Grand Unification v3 (Unify L24 Cold-Mixedbit 128K + L25 Hardened Recovery & Offline Gate onto Main)

Read `CHARTER.md`, `SCOREBOARD.md`, `HANDOFF.md`, and inspect `exp/L24-cold-mixedbit-e2e` & `exp/L25-recovery-hardening-and-gate` first. Branch: `exp/L28-final-unification-v3`.

## Direction (Final Pre-07:50 Release Unification — Finish Cleanly Within 45 Minutes!)
`main` now has ALL of `L0..L23 + L26 + L27` unified cleanly (155 dual-arch AMD kernels, 64 B device-greedy, 41-layer overlap, 7 domain profiles with 71.93% code hit & `--profile code`, Anthropic/OpenAI/Vision HTTP, WMMA ViT, coalesced Engram AIO, ABBA/BAAB A/B runner, A70R 1.70× packer, `README.md`, `bin/hy4-engine`, `bin/hy4-server`).

Your goal:
1. **Cleanly unify BOTH remaining verified branches onto `main`**:
   - `exp/L24-cold-mixedbit-e2e`: opt-in `HY4_COLD_FORMAT=mixedbit` (1.534× cold compression, 18–19 GiB freed RAM, 12/12 4K/32K/128K A0 & B25 admission under 57 GiB cap, default stays lossless `w4`).
   - `exp/L25-recovery-hardening-and-gate`: hardened fail-closed `control/recover_and_verify.ps1` / `recover_oak.sh` / `verify_recovery.py` (closing all 5 verdict loopholes including 7+1 & zero-qualifying-miss) + unified `bench/offline_gate.py`.
2. **Run the FULL unified offline verification gate (`bench/offline_gate.py`) + dual-arch AMD IR compilation + all C++/Python/PowerShell tests** (including L24 12/12 admission, L25 negative verdict cases, L26 `--profile code` loopback, L27 ABBA/A70R tests) — zero regressions!
3. **Update `HANDOFF.md`, `SCOREBOARD.md`, and `docs/MORNING-QUICKSTART.md`** so everything reflects the single unified `L28` release cleanly.

Commit clean unified code + `control/ledger/L28-final-unification-v3.json` to `exp/L28-final-unification-v3`. Keep it crisp and focused so it finishes cleanly well before 07:50!
