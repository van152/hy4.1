# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| `L0-oracle-and-spec` | `d3653fb` | Full 42L + DFly + ViT FP32 oracle | **max err 0** (604K target, 846K DFly, ViT) | — | CPU only | 0.64 GiB | 6/6 golden fixtures; NPZ at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/` |
| `L1-memory-tier-loader` | `1534e20` | 200.6 GiB 3-tier full load (21.71s) | 2213 tensors byte-exact | — | 15.15 / 15.18 GiB | 53.87 GiB | GPU0 26 / GPU1 101 / RAM 385 exp/layer; DDR4 46.4 GB/s; Engram 64-row O_DIRECT AIO p50=611 µs |
| `L2-core-kernels` | `711090e` | Dual-AMD HIP + AVX2 kernels (96/96 pass) | max rel L2 `6.04e-6` | Kernel-level | Dual GPU | — | AVX2 INT4 MoE **43.14 GB/s** (93% DDR4); Hybrid K1=**857 µs**/L, K8/U115=**5.37 ms**/L; SWA 117µs, DSA 143µs, iHC 12.9µs, 1M Indexer 558µs |
| `L3-kv-engram-dfly` | `a44cabe` | 128K KV/IndexPool + Engram + DFly2.1 | 32/32 rollback; Engram bit-exact; DFly 7/7 top-1 | — | 13 / 103 exp | 396 exp | 128K load 21.31s; Engram 4L **1.23 ms** (AIO 488 µs); DFly 7-query **10.59–14.05 ms** |
| `L4-e2e-target-engine` | `389a435` | **First 42L E2E Target Decode** | **max err 2.05e-5**, 5/5 & 8/8 Top-5 exact | **11.27** (K=1) / 26.50 pos/s (K=8) | 15.03 / 15.05 GiB | 52.43 GiB | Uniform placement (72.85% CPU MoE = 42.33 ms, PCIe/sync = **18.95 ms**, rest = 27.4 ms); K8 rollback exact |
| `L5-expert-trace-and-hotset` | `87581b0` | Real traces (2.12M routes) + Static Hot-Set | 149K dispatches, max rel L2 `5.38e-7` | Kernel-level (**1.61–1.71×**) | Dual GPU | — | Held-out GPU hit **25.39% → 58.55%** (-44.45% RAM); `U(8)=67.97` (vs 114.84 IID); K1 **785 µs**/L, K8 **3.39 ms**/L |
| `L6-dfly-sub3ms` | `f0bcb0d` | Fast DFly2.1 + 60ns Suffix + `V_eff` selector | **7/7 top-1** (all 4 GPU/ctx cases) | Draft **3.93 / 4.73 ms** (2.96×) | GPU0 / GPU1 | — | Zero host sync across 7 LC slots; GPU0 64/2048: 10.61→**3.93 ms**, 14.01→**4.73 ms**; Suffix p95 **0.06 µs** |
| `L7-spec-e2e-and-sync-kill` | `65a130e` | **Sync-Kill (5.35×) + First E2E DFly2.1** | L0 Top-5 exact; **110/110 spec tokens exact** | **16.72** K1 / **40.57** pos/s K8 / **18.6–30.6** spec | Dual GPU | — | PCIe/sync **18.95 → 3.54 ms**; code 18.64, zh 19.53, fib 27.19, seq 30.57 tok/s (6-case net 20.44; core AL 1.23–2.29 needs L6 fast DFly + AL audit) |
