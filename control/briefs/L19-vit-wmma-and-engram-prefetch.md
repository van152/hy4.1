# L19: RDNA4 BF16/FP16 WMMA Upgrade for HIP ViT (`vit_hip.hip`) + Page-Dedup Batched Engram AIO Prefetch

Read `CHARTER.md`, `engine/vision/`, `engine/core/engram.cpp`, `docs/research/R1-wave5-kvquant-and-promotion.md`, and inspect `git show exp/L14-hip-vit-sub200ms:engine/vision/vit_hip.hip` first. Branch: `exp/L19-vit-wmma-and-engram-prefetch`.

## Direction
Two high-leverage kernel & I/O upgrades on top of `main`:

1. **Port L14's HIP ViT (`engine/vision/vit_hip.*`) onto `main` + Add RDNA4 (`gfx1201`) BF16/FP16 WMMA**:
   - L14 built a clean 328.2 MiB scratch-VRAM 27-layer SigLIP2 HIP encoder, and showed pure FP32 on 9070 XT has a ~969 ms floor for 2048² (47.19 TFLOP).
   - Add native `gfx1201` Wave32 BF16/FP16 WMMA GEMM paths (keeping strict FP32 softmax & LayerNorm reductions and `gfx906` FP32/V_DOT2 fallback!) so 2048² drops toward **~200–250 ms** while preserving L11 parity (verify dual-arch AMDGPU IR + exact C++ replay checks against `engine/vision/tower.py`).
2. **Page-Dedup & Speculative-Batch 4-Layer Engram AIO Prefetch (`engine/core/engram.cpp`)**:
   - Implement R1-W5's **4 KiB page-level deduplication & coalescing across all 64 rows per token (and across $V = 2..8$ speculative batch rows, up to 512 rows in 1 combined `io_submit` batch!)** so Engram SSD reads for layers `[1,11,21,31]` are issued in one coalesced async batch at the start of the round and 100% overlapped behind layer 0's dense FFN!
   - Include thorough local unit tests verifying exact byte-for-byte parity vs uncoalesced reads, cross-page handling, and deduplication ratio on real/synthetic row distributions.

Commit clean code + `control/ledger/L19-vit-wmma-and-engram-prefetch.json` to `exp/L19-vit-wmma-and-engram-prefetch`. Implementation is completely yours.
