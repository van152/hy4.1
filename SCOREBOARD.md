# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| — | — | Baseline pending | — | — | — | — | Wave 1 launched |
| L2-core-kernels | 5c852f2 | Dual HIP + AVX2 W4A8, absorbed MLA, FP8, iHC, indexer | 96 checks, max rel-L2 6.04e-6; exact index IDs | n/a (kernels) | not profiled | not profiled | [Ledger](control/ledger/L2-core-kernels.json) · K1/U16 and K8/U115, µs: CPU 1354/9804, GPU0 125/761, GPU1 153/1143, hybrid 857/5371 |
