# R1 Wave 8: Ryzen 3900X Core 9/11 Instability Mitigation, Auditing L7's Low Core DFly2.1 AL & Faster Cold-Load

Continue in your persistent session. `docs/research/R1-wave7-dfly2ms-and-agent-ux.md` and `L7-spec-e2e-and-sync-kill` are committed to local `main`. (`oak-direct` is currently offline — work purely locally on `E:\dev\projects\hy4\hy4-infra` + web/codebase research.)

## Direction for Wave 8 (Zero GPU / zero SSH needed)
1. **Ryzen 9 3900X Physical Core 9/11 AVX2 Instability & 10-Core DDR4 Bandwidth**:
   - L8 caught intermittent AVX2 numerical corruption concentrated on physical cores **9 and 11** (CCX3 on Matisse 3900X!) right before `oak-direct` froze.
   - Research exact Linux Zen 2 post-reboot diagnostics (`dmesg`/`journalctl -k -b -1`/EDAC/MCE checks) AND optimal `OMP_PLACES` / `sched_setaffinity` pinning excluding cores `9,11,21,23` (or full CCX3 `9,10,11,21,22,23`). Analyze whether 9–10 healthy physical cores across 3–4 CCXs still saturate 46.4 GB/s dual-channel DDR4 without losing AVX2 MoE throughput!
2. **Root-Cause Audit of L7's Core DFly2.1 AL (1.23–2.29 vs SGLang's 2.85–3.52)**:
   - Inspect `control/ledger/L7-spec-e2e-and-sync-kill.json` and `engine/target/` on `main` (and `git show exp/L7-spec-e2e-and-sync-kill:engine/runtime/dfly.hip`) against official SGLang / AngelSpec DFly2.1 implementations.
   - Determine whether L7's lower core `AL` (code 1.60, math 1.23, zh 2.29, en 1.78) is caused by a real code/capture/template/scaling bug we can fix, OR simply short unformatted prompts vs chat-templated reasoning prompts!
3. **Cold-Load Pipeline Blueprint (`engine/core/tier_loader.cpp`: 22s → ~12–13s)**:
   - Audit `engine/core/tier_loader.cpp` locally and specify the exact code changes to maximize RAID0 + RAM + dual-GPU parallel loading within the 57 GiB RAM guard.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave8-core911-and-al-audit.md`.
