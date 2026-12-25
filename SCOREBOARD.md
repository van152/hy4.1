# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| L0 | `exp/L0-oracle-and-spec` | [FP32 oracle](docs/model_spec.md), 6 fixtures | 42 layers × 5 tokens: 604,160 logits exact vs independent eager path | n/a | CPU only | 672,328 KiB RSS | 34.418 s full prefill; [ledger](control/ledger/L0-oracle-and-spec.json) |
