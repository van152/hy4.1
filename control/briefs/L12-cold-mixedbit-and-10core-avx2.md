# L12: Branchless AVX2 Cold-Only W2/3/4 Compression (1.53×), 10-Core Safe Affinity Guard & Fast Cold-Load Pipeline

Read `CHARTER.md`, `docs/research/R2-wave8-l7replay-and-allocator.md`, `docs/research/R1-wave8-core911-and-al-audit.md`, `engine/kernels/`, and `engine/core/tier_loader.cpp` first. Branch: `exp/L12-cold-mixedbit-and-10core-avx2`.

## Direction
NOTE: `oak-direct` (`192.168.137.63`) is currently offline — build, compile, and thoroughly unit-test everything locally on Windows (and cross-compile/check Linux headers); if `oak-direct` comes back online during your run, verify on `oak-direct` (pinning CPU work away from unstable 3900X physical cores 9 & 11 / SMT 21 & 23!).

Three concrete, high-leverage modules (keep changes self-contained under `engine/kernels/cold_mixedbit.*`, `engine/core/cpu_affinity.*`, and `engine/core/tier_loader.*`):
1. **Branchless AVX2 Cold-Only W2/3/4 Mixed-Bit MoE Kernel (`engine/kernels/cold_mixedbit.*`)**:
   - Implement R2 Wave 8's exact **1.53×** cold-only mixed-bit packing & branchless AVX2 dequant/GEMV/panel-GEMM (`m = 1..8`, 2,379,008 B/expert vs 3,649,536 B raw INT4, leaving 100% of GPU hot experts untouched lossless INT4-g128!).
   - Include an offline packer/sensitivity analyzer + R2's 60-second PPL/logit screening harness (ready to run on real weights on `oak-direct`) and exhaustive local unit tests (bit-exact round-trip, dequant parity vs scalar FP32 reference for `m=1..8`).
2. **Ryzen 9 3900X Safe Core-Affinity Guard (`engine/core/cpu_affinity.*`)**:
   - Provide a reusable Linux/OpenMP affinity helper (supporting `HY4_SAFE_CORES` default excluding unstable physical cores 9 & 11 / SMT 21 & 23, with a 9-core 3-CCX option) + a fast deterministic AVX2 self-check probe to detect silent core corruption immediately on startup.
3. **Decoupled Fast Cold-Load + Explicit 57 GiB Hard RAM Guard (`engine/core/tier_loader.*`)**:
   - Per R1 Wave 8: enforce an explicit `host_limit` guard so startup never OOMs, and decouple NVMe reader threads from RAM scatter + dual-GPU H2D staging to push cold-load from 22s toward the ~12–13s RAID0 floor.

Commit clean code + `control/ledger/L12-cold-mixedbit-and-10core-avx2.json` to `exp/L12-cold-mixedbit-and-10core-avx2` (push if reachable, else clean local commit). Implementation is completely yours.
