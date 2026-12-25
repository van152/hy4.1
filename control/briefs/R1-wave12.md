# R1 Wave 12: Master Systems Synthesis (`R1-master-synthesis.md`) + `L14` ViT WMMA Path & Final Integration Audit

Continue in your persistent session. `docs/research/R1-wave11-anthropic-and-coldaudit.md` is committed to local `main`.

## Direction for Wave 12 (Zero GPU / zero SSH)
1. **RDNA4 (`gfx1201`) BF16/FP16 WMMA Blueprint for `L14` ViT (`vit_hip.hip`)**:
   - L14 built a clean 328 MiB scratch-VRAM HIP 27-layer SigLIP2 encoder, and proved pure FP32 on 9070 XT has a ~969 ms floor for 2048² (47.19 TFLOP).
   - Design the exact minimal BF16/FP16 WMMA upgrade for `vit_hip.hip` on `gfx1201` (keeping FP32 softmax/LayerNorm reductions!) to bring 2048² down to **~200–250 ms** (and 1024² under **80 ms**), without breaking L0/L11 parity.
2. **Master Systems & Engineering Synthesis (`docs/research/R1-master-synthesis.md`)**:
   - Distill all 12 waves of R1 research into one concise, authoritative operator's handbook covering:
     * Verified `Hy4.1-flash-INT4` exact contracts (layer map, INT4-g128 offset binary, FP8 E4M3FN, Engram 4-layer hash, DFly2.1 7Q/8V post-RMSNorm, ViT 4,160+2, `hy_v4` template/tool quirks);
     * Exact hardware & OS guardrails (9070 XT Gen4×4 6.5 GB/s, Radeon VII 14.2 GB/s, 3900X cores 9/11 isolation, 57 GiB RAM cap, 520-row SWA rollback);
     * The exact 900-second post-reboot recovery & staged verification command list.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-master-synthesis.md`.
