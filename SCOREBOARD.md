# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| `L1-memory-tier-loader` | `1534e20` | 200.6 GiB 3-tier full load (21.71s) | 2213 tensors byte-exact | — | 15.15 / 15.18 GiB | 53.87 GiB | GPU0 26 / GPU1 101 / RAM 385 exp/layer; DDR4 46.4 GB/s; Engram 64-row O_DIRECT AIO p50=611 µs (0 page-cache growth) |
| `L3-kv-engram-dfly` | `3dfec50` | 128K cache + full L1 load (21.31s), 32 rollback cases | Engram 4/4 R1, exact wave replay; draft 7/7 top1 vs NumPy at 64 (A8 logits rel L2 0.0706) | — | — | — | 13/103/396 experts per layer; Engram four residuals p50 1.228 ms; real DFly weights, synthetic target, 7-query A8 p50 10.59/14.05 ms at 64/2048 selected rows. Post-load free memory in ledger, not peaks. |
