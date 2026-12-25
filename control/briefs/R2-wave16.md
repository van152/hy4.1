# R2 Wave 16: Layer-Adaptive Sensitivity Bit-Allocation (1.53× → 1.70× Cold Compression) & Final Master Synthesis Update

Continue in your persistent session. `docs/research/R2-wave15-memory-envelope.md` is committed to local `main` (and L24 is actively wiring `HY4_COLD_FORMAT=mixedbit` into `tier_loader` + `target` right now!).

## Direction for Wave 16 (Zero GPU / zero SSH)
1. **Layer-Adaptive Cold Bit-Allocation (Can we beat fixed 1.534× in BOTH speed AND quality?)**:
   - In MoE LLMs, early layers (`1..5`) and final layers (`37..41`) are far more sensitive to quantization than middle layers (`10..32`), and `down_proj` is more sensitive than `gate_up_proj`.
   - Analyze whether **layer- and projection-adaptive cold bit budgets** (e.g., keeping early/late layers + `down_proj` at higher bit-width while pushing middle-layer `gate_up_proj` cold experts to 2/3-bit) achieves **1.65–1.75× cold compression** with **LOWER perplexity error** than uniform 1.534×! Give a crisp sensitivity formula & 1-minute screening recipe for `oak-direct`.
2. **Final Master Synthesis Update (`docs/research/R2-master-synthesis.md`)**:
   - Update `docs/research/R2-master-synthesis.md` cleanly to incorporate Waves 13–16 (domain profiles 46.99%→70.06%, C=2 micro-batching, 64/64 cold-mixedbit 57 GiB memory envelope, and the exact first-60-minutes post-reboot experiment sequence).

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave16-layer-adaptive-bits.md` and update `docs/research/R2-master-synthesis.md`.
