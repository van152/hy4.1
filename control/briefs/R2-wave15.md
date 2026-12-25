# R2 Wave 15: Exact Memory-Budget Solver — How Cold-Only W2/3/4 (1.534×) Unlocks 32K/128K Context, B25 & C=2 Under 57 GiB RAM

Continue in your persistent session. `docs/research/R2-wave14-domain-matrix-and-morph.md` and your 8 verified domain profile tables (`tracks/hotset/profiles/`) are committed to local `main`.

## Direction for Wave 15 (Zero GPU / zero SSH)
L20 just revealed a critical capacity ceiling: under raw W4 cold experts, **A0 4K FP32 service has only 8.33 MiB of RAM slack**, and **B25 32K / 128K both trigger the 57 GiB RAM hard cap**!
Yet L12/L18's **1.534× cold-only W2/3/4** shrinks ~54 GiB of cold RAM experts down to **~35.2 GiB** — freeing **~19 GiB of system RAM**!

Analyze rigorously:
1. **Exact Full-Stack Memory Budget Matrix (Raw W4 vs Cold-Only W2/3/4)**:
   - Compute exact GPU0 VRAM, GPU1 VRAM, and Host RAM (including L20's padded arenas, page tables, metadata, pinned credits, worker pools, and 57 GiB cap) for:
     * `A0 4K / 32K / 128K` (BF16 KV vs Q8_0 KV, with & without DFly, with & without ViT);
     * `B25 4K / 32K / 128K` (BF16 KV vs Q8_0 KV);
     * `C = 2` concurrent short-context decoding!
   - Show the exact safe operating envelope where **zero configs trigger the 57 GiB cap**!
2. **Final Grand Ranking of Post-Reboot Experiments (First 60 Minutes on `oak-direct`)**:
   - Update `docs/research/R2-master-synthesis.md` (or write `R2-wave15-memory-envelope.md`) with the exact ordered experiment sequence combining: (a) 9-core safe A0 W4 parity baseline, (b) post-RMSNorm DFly + L6 3.93 ms + coding profile (70.06% hit), (c) B25 + device-greedy 64B, (d) cold-only W2/3/4 PPL screen + 128K unlock!

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave15-memory-envelope.md`.
