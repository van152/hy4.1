# hy4-infra Scoreboard

| Lane | Commit | Milestone | Parity | Decode tok/s | Peak VRAM (GPU0/GPU1) | Peak RAM | Notes |
|---|---|---|---|---:|---:|---:|---|
| — | — | Baseline pending | — | — | — | — | Wave 1 launched |
| L1-memory-tier-loader | e4037c4 | 200.599 GiB placed; 21.706 s load | 6,205 byte windows + 256 Engram rows | — | 15.153 / 15.181 GiB | 53.867 GiB RSS | [ledger](control/ledger/L1-memory-tier-loader.json); SSD 64-row p50 611 µs; 18→18 cached pages. No KV/decode. |
