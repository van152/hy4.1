# R1 Wave 3: Diagnosing 9070 XT 6.5 GB/s PCIe Bottleneck, Real DFly2.1 Acceptance Rates & Prefix-Cached Serving

Continue in your persistent session. `docs/research/R1-wave2-systems.md` is committed to `main` (alongside `L0`/`L1`/`L2` ledgers and `R2-wave2-breakthroughs.md`).

## Direction for Wave 3 (Zero GPU usage; lightweight read-only `ssh oak-direct` inspection allowed)
1. **Diagnose RX 9070 XT H2D/D2H = 6.51 / 6.56 GB/s vs Radeon VII = 14.18 / 14.28 GB/s**:
   - Read-only inspect `lspci -vv` / `/sys/bus/pci/devices/.../current_link_speed` & `current_link_width`, ReBAR, and `engine/core/measure.cpp` on `oak-direct`, plus search ROCm `gfx1201` (RDNA4) DMA / `hipHostMalloc` / PCIe slot topology issues online.
   - Determine whether 6.5 GB/s is a physical motherboard slot limit (e.g., x4 chipset slot) or a software/pinned-memory/SDMA bug we can fix to unlock 20–25+ GB/s!
2. **Real-World DFly2.1 Acceptance Rates & Chunked Prefill (32K–256K+)**:
   - Hunt down published/community numbers on Hy4.1-flash DFly2.1 acceptance length (`AL`) across coding, chat, and reasoning, plus best practices for fast chunked prefill with MLA + IndexPool + batched Engram AIO prefetch.
3. **Multi-Turn Prefix Caching & `hy_v4` Streaming Server Design**:
   - Specify a crisp, minimal-overhead prefix cache design (KV + IndexPool + Engram last-2-token state) and streaming `hy_v4` reasoning/tool-call SSE contract for our upcoming Wave 4/5 server lane.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave3-pcie-and-serving.md`.
