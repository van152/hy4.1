# L13: Grand Unification v1 (Merge L8 Hot-Set + Unpadded AVX2 + L9 Fast Chunked Prefill + Q8_0 MLA KV onto Unified Engine)

Read `CHARTER.md`, `SCOREBOARD.md`, `docs/research/R1-wave5-kvquant-and-promotion.md`, and `docs/research/R2-wave8-l7replay-and-allocator.md` first. Branch: `exp/L13-grand-unification-v1`.

## Direction
`main` now has `L0 + L1 + L2 + L3 + L4 + L5 + L6 + L7 + L10` (42L E2E engine + 3.54 ms sync-kill + 3.93 ms DFly2.1 + post-RMSNorm fix + 60ns Suffix + OpenAI/SSE server). Meanwhile, two major verified feature branches sit ready to unify cleanly:
- `exp/L8-hotset-and-panel-gemm`: single-copy asymmetric hot-expert `tier_loader` (61.09% GPU hit) + exact `m=1..8` unpadded AVX2 panel GEMM.
- `exp/L9-fast-prefill-and-longctx`: chunked prefill engine + Radeon VII double-buffered cold-expert streaming + 32K DSA IndexPool & SWA-512 ring cache.

Your goal:
1. **Cleanly unify `exp/L8-hotset-and-panel-gemm` and `exp/L9-fast-prefill-and-longctx` onto `main`** without regressing ANY of L6/L7/L10's fast DFly2.1, post-RMSNorm fix, sync-kill, or OpenAI/SSE server!
2. **Add DSA-only Q8_0 MLA KV (keeping BF16 RoPE, per R1-W5)** + **R2-W8's non-uniform per-layer expert slot allocator** (reclaiming ~720 MiB on GPU0 for +206 extra hot-expert slots while preserving BF16 KV as a parity toggle).
3. **Verify everything offline** (and on `oak-direct` if it comes back online during your run — always excluding unstable 3900X physical cores 9 & 11 / SMT 21 & 23!):
   - Full C++ host + dual-arch (`gfx1201` + `gfx906`) AMD device-IR compilation check;
   - All local C++/Python unit tests (L8 unpadded AVX2 `m=1..8` parity, L9 32K cache & dispatch parity, L10 greedy/rollback/HTTP/SSE tests, Q8_0 MLA KV round-trip & accuracy test).

Commit clean unified code + `control/ledger/L13-grand-unification-v1.json` to `exp/L13-grand-unification-v1` (push if reachable, else clean local commit). Implementation is completely yours.
