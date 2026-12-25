# L26: Unify L21 Per-Domain Hot-Expert Profiles (`--profile code`, 70.06% GPU Hit) onto L23 Unified Main

Read `CHARTER.md`, `SCOREBOARD.md`, `docs/research/R1-wave15-verdict-and-final-audit.md`, and inspect `exp/L21-domain-hotset-profiles` first. Branch: `exp/L26-unify-l21-domain-profiles`.

## Direction
`main` now has ALL of `L0..L20 + L23` unified cleanly (155 dual-arch AMD kernels, 64 B GPU greedy return packet, intra-layer overlap, 256.95 MiB A0 4K slack, Anthropic/OpenAI/Vision HTTP, `README.md`, `bin/hy4-engine`, `bin/hy4-server`).

Your goal:
1. **Cleanly unify `exp/L21-domain-hotset-profiles`** onto `main` WITHOUT regressing ANY of L20's Anthropic `/v1/messages`, Vision HTTP, atomic tool-call truncation guard, or L23's 64 B greedy / overlap / 257 MiB A0 slack / 57 GiB cap!
2. **Wire `--profile global|code|math|zh|en|chat|code_zh` cleanly through `bin/hy4-engine`, `bin/hy4-server`, `engine/target/`, and `engine/server/`** (including idle-window symmetric-diff HTTP morphing with strict fail-closed rollback).
3. **Verify everything offline** (all 155+ dual-arch `gfx1201`/`gfx906` AMD IR kernels, all C++ suites, L21's 98 morph + 112 budget tests, all 74+ Python/OpenAI/Anthropic/Vision/HYCB tests, and `bin/hy4-server --profile code` loopback!).

Commit clean unified code + `control/ledger/L26-unify-l21-domain-profiles.json` to `exp/L26-unify-l21-domain-profiles`. Implementation is completely yours.
