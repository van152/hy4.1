# L9: High-Speed Chunked Prefill (18 tok/s → 300+ tok/s) & Long-Context (>2K–32K+) DSA Verification

Read `CHARTER.md`, `engine/target/`, `engine/kernels/`, `docs/research/R1-wave4-prefill-and-hipgraph.md`, and `docs/research/R2-wave6-verify97-and-prefill.md` first. Branch: `exp/L9-fast-prefill-and-longctx`.

## Direction
L4's baseline prefill is only **18.32 tok/s**, and contexts >2048 tokens (DSA IndexPool top-2048 selection + SWA-512 ring eviction) are not yet verified end-to-end!
Meanwhile, R1 Wave 4 & R2 Wave 6 showed that for chunked prefill (`B = 256 / 512 / 1024`), each MoE expert is hit by many tokens — so **streaming high-reuse cold experts double-buffered to Radeon VII (14.2 GB/s PCIe, 1024 GB/s HBM2) + GPU0/GPU1 hot experts + AVX2 residual split + batched `O_DIRECT` Engram AIO prefetch** can accelerate prefill by an order of magnitude!

Your goal (under `engine/prefill/`):
1. **Build a high-throughput chunked prefill engine** for `Hy4.1-flash-INT4` on `oak-direct`:
   - Batch-group MoE tokens by expert across the chunk, measure the real crossover between **Radeon VII double-buffered cold-expert streaming** vs **CPU AVX2 GEMM** (for `B = 128, 256, 512, 1024`), and overlap Engram AIO prefetch + causal tiled MLA/SWA/DSA!
2. **Verify exact parity & long-context correctness**:
   - Match L0's prefill golden logits;
   - Prove end-to-end **>2048-token (e.g., 4K / 8K / 32K) DSA IndexPool sparse selection + SWA-512 eviction + real needle-in-a-haystack recall**!
3. Log real measured prefill tok/s, TTFT, needle recall, and VRAM/RAM peaks in `control/ledger/L9-fast-prefill-and-longctx.json`, commit to `exp/L9-fast-prefill-and-longctx`, and push.

Implementation is completely yours.
