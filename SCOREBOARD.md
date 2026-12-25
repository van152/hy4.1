# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| `L0-oracle-and-spec` | `d3653fb` | Full 42L + DFly + ViT FP32 oracle | **max err 0** (604K target, 846K DFly, ViT) | — | CPU only | 0.64 GiB | 6/6 golden fixtures; NPZ at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/` |
| `L1-memory-tier-loader` | `1534e20` | 200.6 GiB 3-tier full load (21.71s) | 2213 tensors byte-exact | — | 15.15 / 15.18 GiB | 53.87 GiB | GPU0 26 / GPU1 101 / RAM 385 exp/layer; DDR4 46.4 GB/s; Engram 64-row O_DIRECT AIO p50=611 µs |
