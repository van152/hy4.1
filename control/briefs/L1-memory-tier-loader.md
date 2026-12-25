# L1: 3-Tier Memory Architecture & Direct Safetensors Loader

Read `CHARTER.md` first. Branch: `exp/L1-memory-tier-loader`.

## Direction
`Hy4.1-flash-INT4` is 200.6 GiB on disk (`118.2 GiB` Engram + `72.07 GiB` INT4 MoE + `10.33 GiB` hot weights) while `oak-direct` has **32 GB dual-AMD VRAM + 60 GiB RAM + NVMe RAID0 SSD**.

Your goal:
- Design and build the native C++/HIP **safetensors + `compressed-tensors` loader and 3-tier memory manager** (`VRAM + pinned/host RAM + on-demand SSD Engram`) under `engine/core/`.
- Prove on real `oak-direct` hardware that we can load and place the full model cleanly without OOM or Linux page-cache thrashing from the 118 GiB Engram table.
- Measure real physical transfer & lookup numbers on `oak-direct` (NVMe SSD Engram lookup latency, DDR4 RAM bandwidth, PCIe H2D/D2H to GPU0 9070 XT and GPU1 Radeon VII, and actual VRAM/RAM occupancy) and record them in `control/ledger/L1-memory-tier-loader.json`.

Feel free to reuse/adapt useful pieces from `/mnt/z/aiproject/qwen4-infra2/main/engine/core/` (e.g., `engram_ssd_q8`, `vram_planner`, `tp2_comm`), or build cleaner replacements. Architecture is your call.
