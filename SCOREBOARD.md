# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| `L0-oracle-and-spec` | `d3653fb` | Full 42L + DFly + ViT FP32 oracle | **max err 0** (604K target, 846K DFly, ViT) | — | CPU only | 0.64 GiB | 6/6 golden fixtures; NPZ at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/` |
| `L1-memory-tier-loader` | `1534e20` | 200.6 GiB 3-tier full load (21.71s) | 2213 tensors byte-exact | — | 15.15 / 15.18 GiB | 53.87 GiB | GPU0 26 / GPU1 101 / RAM 385 exp/layer; DDR4 46.4 GB/s; Engram 64-row O_DIRECT AIO p50=611 µs |
| `L2-core-kernels` | `711090e` | Dual-AMD HIP + AVX2 kernels (96/96 pass) | max rel L2 `6.04e-6` | Kernel-level | Dual GPU | — | AVX2 INT4 MoE **43.14 GB/s** (93% DDR4); Hybrid K1=**857 µs**/L, K8/U115=**5.37 ms**/L; SWA 117µs, DSA 143µs, iHC 12.9µs, 1M Indexer 558µs |
| `L5-expert-trace-and-hotset` | `6591180` | 60 requests; asymmetric 1066/4141 GPU slots | 149,057 replay dispatches, max rel L2 `5.38345e-7` | MoE only | Dual GPU | — | [Held out](control/ledger/L5-expert-trace-and-hotset.json): 25.39% → 58.55% hits, 44.45% fewer RAM panels. All 41 layers, K1 mean **1264 → 785 µs** (1.61×). K8 block profile, 6 layers **5.80 → 3.39 ms**. |
