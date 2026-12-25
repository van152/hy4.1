# hy4-infra Charter

## Mission
Build a fast, numerically faithful inference engine for **`/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4`** (`HYV4FlashForConditionalGeneration` / `hy_v4_flash`) on our heterogeneous dual-AMD workstation (`oak-direct`).

## Verified Hardware (`oak-direct` / `192.168.137.63`)
- **GPU 0**: AMD RX 9070 XT (`gfx1201`, Wave32, **16 GB GDDR6**, 640 GB/s, PCIe 4/5 x16)
- **GPU 1**: AMD Radeon VII (`gfx906:sramecc+:xnack-`, Wave64, **16 GB HBM2**, 1024 GB/s, PCIe 3.0 x16, no native FP8, no direct P2P)
- **CPU / RAM**: AMD Ryzen 9 3900X (12C/24T, AVX2) + **60 GiB DDR4** (~57 GiB usable, no swap)
- **Storage**: `/mnt/z` NVMe RAID0 (664 GB free)
- **ROCm Toolchain (shared)**: `/mnt/z/aiproject/qwen4-infra2/rocm102` (ROCm 10.2 / HIP 7.17; compiles both `gfx1201` and `gfx906`)
- **Reference Codebase (read-only inspiration/reuse)**: `/mnt/z/aiproject/qwen4-infra2/main` (dual-AMD HIP infra, SSD Engram, HC, Compressed Indexer, speculative drafting, HTTP/SSE server)

## Verified Model Footprint (`/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4`, 200.6 GiB, 132 safetensors)
- **Format**: HF `compressed-tensors` mixed precision (MoE: INT4 group=128 packed; select Attn/dfly projections: FP8 block=128x128; rest: BF16)
- **Architecture**: 42 layers (`10` DeepSeek Sparse Attention + `32` Sliding Window Attention w=512; all MLA `q_lora=1024, kv_lora=512`, `gated_mla`, `learnable_sink`, `hc_mult=4` iHC, 1 dense + 41 MoE layers with 512 experts / top-16 active, `engram` at layers 2/12/22/32, built-in `dfly_layers` draft model, ViT)
- **Size Breakdown**:
  - `engram`: **118.20 GiB** (BF16) -> must stay on SSD (on-demand lookup, do not thrash 60 GiB RAM page cache)
  - `moe_experts`: **72.07 GiB** (INT4 packed) -> exceeds 32 GB VRAM and 60 GiB RAM alone; requires 32 GB VRAM + 60 GiB RAM hybrid placement
  - Hot resident (`self_attn` 5.69G + `dense/shared` 1.94G + `embed/lm_head` 1.38G + `dfly_draft` 1.19G + ViT/HC 0.13G): **10.33 GiB** -> fits in VRAM alongside KV cache

## Operating Style
- **Direction-driven, high autonomy**: briefs state the direction and goal; engineers own the architecture and implementation.
- **Physics & evidence first**: measure real numbers, log results to `control/ledger/<lane>.json`, record dead ends in `GRAVEYARD.md`, update `SCOREBOARD.md`.
- **Protect the machine**: always use `/mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py` and keep GPU tests short/surgical.
