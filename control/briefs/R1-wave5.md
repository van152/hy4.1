# R1 Wave 5: Quantized MLA KV Cache (Q8_0/FP8) + Background Async Expert Promotion on Radeon VII

Continue in your persistent session. `docs/research/R1-wave4-prefill-and-hipgraph.md` is committed to `main`.

## Direction for Wave 5 (Zero GPU usage)
1. **Quantized MLA Latent KV Cache (`c_512 + k_rot_64`)**:
   - In Hy4.1, BF16 MLA KV takes 1.70 GiB at 128K and 13.52 GiB at 1M. Research exact Q8_0 / FP8-E4M3FN MLA KV quantization practices (DeepSeek-V3 / SGLang / vLLM / llama.cpp MLA KV quant: keeping `k_rot` BF16/FP16 while quantizing `c_512` to Q8/FP8, group size, absorbed MLA dequant-on-the-fly) — how much VRAM it frees for extra hot MoE experts and what accuracy/needle-recall risks exist.
2. **Zero-Stall Background Expert Promotion into Radeon VII (14.2 GB/s H2D)**:
   - Promoting 1 cold expert (3.48 MiB) from RAM to Radeon VII takes only ~245 µs over PCIe Gen3 x16. Research practical **double-buffered / epoch-based async expert swapping** (avoiding synchronization stalls, handling DDR4 bandwidth contention with AVX2 decode threads, and avoiding thrashing during short topic switches).
3. **Zero-Overhead Engram Offline Q8_0 / Re-packed Table Analysis**:
   - Evaluate whether an optional offline Q8_0 or 4 KiB-page-aligned repacking of the 118 GiB Engram table on `/mnt/z` (cutting 192 B/row -> 104 B/row and eliminating cross-page reads) is worth building vs keeping raw BF16 safetensors directly.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave5-kvquant-and-promotion.md`.
