# R1 Wave 6: Serving/ViT Integration Blueprint, Faster Cold-Load (<10s) & Long-Session Stability

Continue in your persistent session. `docs/research/R1-wave5-kvquant-and-promotion.md` is committed to `main`.

## Direction for Wave 6 (Zero GPU usage)
1. **Serving + ViT Integration Blueprint (`engine/server/` + `engine/vision/`)**:
   - Inspect `engine/target/` (L4) and `engine/runtime/` (L3) on `main`, plus `/mnt/z/aiproject/qwen4-infra2/main` server patterns (read-only), and specify a clean, zero-overhead OpenAI-compatible HTTP/SSE server design for `Hy4.1-flash-INT4`:
     * `hy_v4` reasoning (`high` / `no_think`) + tool-call streaming deltas;
     * Prefix cache reuse (KV + IndexPool + Engram last-2-token state) across multi-turn chats;
     * Safe client-disconnect cancellation & resource cleanup;
     * 27-layer SigLIP2 ViT execution plan (CPU vs GPU0 scratch without displacing hot experts).
2. **Cold-Load Acceleration (21.7s → <10s)**:
   - Inspect `engine/core/tier_loader.cpp` and analyze why loading 82.6 GiB takes 21.7s (~3.8 GB/s) on NVMe RAID0 + 3900X + 60 GiB RAM. Identify concrete wins (chunk size, `io_uring`/reader count, parallel `MADV_POPULATE_WRITE`/hugepage touch, overlapping GPU0/GPU1/RAM streams).
3. **24/7 Stability & Peak Memory Guardrails**:
   - Audit peak RAM/VRAM spikes during 128K prefill + ViT 2048² image + DFly2.1 to ensure hard memory guards prevent OOM.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave6-serving-and-load.md`.
