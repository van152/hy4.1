# L23: Merge L18 (64B Device-Greedy + Intra-Layer Overlap + Fast Low-`m` Cold AVX2) + Turnkey Packaging (`README.md`, CLIs, Systemd)

Read `CHARTER.md`, `SCOREBOARD.md`, `docs/research/R1-wave13-pre-unification-audit.md`, and inspect `exp/L18-device-greedy-and-overlap` first. Branch: `exp/L23-l18-merge-and-packaging`.

## Direction
`main` now has ALL of `L0..L7, L10..L13, L15..L17, L19, L20` unified cleanly! Two high-leverage finishing steps remain on this lane:

1. **Cleanly Merge `exp/L18-device-greedy-and-overlap` onto `main`**:
   - Bring in L18's **64 B GPU greedy return packet** (3.87 MB → 64 B V8 D2H!), **intra-layer GPU/CPU/Engram event overlap**, and **7.3–10.4% faster low-`m` AVX2 `cold_mixedbit.cpp` unpack** without breaking ANY of L19's WMMA ViT / coalesced Engram AIO or L20's LC Beam / Anthropic / Vision / recovery stack!
   - Also check the 57 GiB guard & tight 8.33 MiB A0 4K slack flagged by L20 so default CLI presets have clean, verified headroom.
2. **Turnkey User Packaging & Documentation**:
   - Create top-level `README.md` (clear architecture overview, hardware/model summary, 1-command `oak-direct` post-reboot recovery `pwsh -File control/recover_and_verify.ps1 -Cores 9`, `hy4-engine` / `hy4-server` / `bench` quickstart, and A/B tuning flags).
   - Provide clean `bin/hy4-server` and `bin/hy4-engine` wrapper entrypoints + `deploy/hy4-server.service` systemd user unit template (explicitly commented as disabled until live verification passes!).
3. **Verify everything offline** (full C++ host + dual-arch `gfx1201`/`gfx906` AMD IR compilation + full C++/Python/PowerShell test suites).

Commit clean unified code + `control/ledger/L23-l18-merge-and-packaging.json` to `exp/L23-l18-merge-and-packaging`. Implementation is completely yours.
