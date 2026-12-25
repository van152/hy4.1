# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| `L0-oracle-and-spec` | `d3653fb` | Full 42L + DFly + ViT FP32 oracle | **max err 0** (604K target, 846K DFly, ViT) | — | CPU only | 0.64 GiB | 6/6 golden fixtures; NPZ at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/` |
| `L1-memory-tier-loader` | `1534e20` | 200.6 GiB 3-tier full load (21.71s) | 2213 tensors byte-exact | — | 15.15 / 15.18 GiB | 53.87 GiB | GPU0 26 / GPU1 101 / RAM 385 exp/layer; DDR4 46.4 GB/s; Engram 64-row O_DIRECT AIO p50=611 µs |
| `L2-core-kernels` | `711090e` | Dual-AMD HIP + AVX2 kernels (96/96 pass) | max rel L2 `6.04e-6` | Kernel-level | Dual GPU | — | AVX2 INT4 MoE **43.14 GB/s** (93% DDR4); Hybrid K1=**857 µs**/L, K8/U115=**5.37 ms**/L; SWA 117µs, DSA 143µs, iHC 12.9µs, 1M Indexer 558µs |
| `L3-kv-engram-dfly` | `a44cabe` | 128K KV/IndexPool + Engram + DFly2.1 | 32/32 rollback; Engram bit-exact; DFly 7/7 top-1 | — | 13 / 103 exp | 396 exp | 128K load 21.31s; Engram 4L **1.23 ms** (AIO 488 µs); DFly 7-query **10.59–14.05 ms** |
| `L4-e2e-target-engine` | `389a435` | **First 42L E2E Target Decode** | **max err 2.05e-5**, 5/5 & 8/8 Top-5 exact | **11.27** (K=1) / 26.50 pos/s (K=8) | 15.03 / 15.05 GiB | 52.43 GiB | Uniform placement (72.85% CPU MoE = 42.33 ms, PCIe/sync = **18.95 ms**, rest = 27.4 ms); K8 rollback exact |
| [L7-spec-e2e-and-sync-kill](control/ledger/L7-spec-e2e-and-sync-kill.json) | `4b0de37` | Async 42L + batched MLA + live DFly2.1 | HOT L0 ordered Top-5 5/5 + 8/8, K8 Δ0; adaptive 68/68 + 42/42 | **13.07** default / **16.72** HOT K1; HOT K8 40.57 pos/s | 15.06 / 15.05 GiB | 53.54 GiB | Same jobs: fenced PCIe/sync 18.95 → 3.54 ms/tok. HOT paired code/math/zh/en: AL 1.64, 17.23 net vs 17.71 serial. Peaks include draft. |
