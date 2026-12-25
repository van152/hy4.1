# R1 Wave 2: Deep Dive on Zen 2 AVX2 INT4-g128, `qwen4-infra2` Reusable Gems, and ViT/Serving Contract

Continue in your persistent session. Wave 1 (`docs/research/R1-web-systems.md`) is committed to `main`.

## Direction for Wave 2 (Zero GPU usage)
1. **Ryzen 9 3900X (Zen 2, 4-CCX, AVX2+FMA, no AVX-512) maximum-bandwidth INT4-g128 MoE**:
   - Research exact AVX2 SIMD techniques from `ik_llama.cpp`, `KT-Kernel`, `llama.cpp`, and Zen 2 optimization guides for `INT4 offset-binary group=128` × `BF16/FP32` (or `INT8` quantized activation) at $K=1$ and $K=8$: e.g., nibble unpack via `vpshufb`, `vpmaddubsw`, cache-line blocking across 3900X's 4 CCXs (64 MiB L3!), software prefetching, and whether offline weight repacking (keeping 4-bit size, zero extra RAM) unlocks 2–3x higher CPU MoE throughput.
2. **Audit `/mnt/z/aiproject/qwen4-infra2/main` for direct reuse vs pitfalls**:
   - Inspect `qwen4-infra2/main` (via read-only `ssh oak-direct`) to identify which exact files (`tp2_comm.hip`, `engram_ssd_q8.cpp`, `ops_hc.hip`, `index_pages.hpp`, `vram_planner`, HTTP/UTF-8 server) can be ported cleanly to `hy4-infra` and which `qwen4-infra2` patterns are Qwen4-specific traps.
3. **Exact ViT (27-layer SigLIP2) + `hy_v4` Tool/Reasoning Parser Contract**:
   - Extract the exact math/preprocess/RoPE-2D contract for Hy4.1's vision tower and the exact `chat_template.jinja` / `hy_v4` reasoning & tool-call delimiters so later serving & vision lanes are zero-guesswork.

Append or update under `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave2-systems.md`.
