# L11: 27-Layer SigLIP2 Vision Engine (`engine/vision/`) + Locked Eval Suite (`bench/`)

Read `CHARTER.md`, `docs/model_spec.md`, `docs/research/R1-wave2-systems.md`, `docs/research/R1-wave4-prefill-and-hipgraph.md`, and `docs/research/R1-wave6-serving-and-load.md` first. Branch: `exp/L11-vit-and-bench-suite`.

## Direction
NOTE: `oak-direct` (`192.168.137.63`) is currently offline (suspected Ryzen 3900X physical core 9/11 AVX2 instability / MCE freeze discovered by L8). Focus on clean implementation + thorough local unit tests on Windows; if `oak-direct` comes back online during your run, verify on `oak-direct` (pinning CPU work away from physical cores 9 & 11 / SMT 21 & 23!).

Two high-leverage deliverables:
1. **Vision Tower (`engine/vision/`)**:
   - Implement the exact 27-layer SigLIP2 vision encoder + `rmsnorm_mlp_adapter` projector + image preprocessing (no 2D RoPE, 16×16 patch, 2×2 spatial merge, per-row newline embedding, 2048² → 4,160 visual vectors + 2 boundary positions) matching L0's `oracle/` ViT reference (`max err 0` on the 64×96 fixture!).
   - Keep VRAM footprint strictly staged/bounded so it never evicts hot MoE experts (CPU or scratch-VRAM HIP path).
2. **Locked Automated Evaluation & Guard Suite (`bench/`)**:
   - Implement R1 Wave 4's acceptance suite:
     * L0 golden parity checker;
     * Multi-domain decode + DFly2.1 `AL` + cold-bytes benchmark runner;
     * Exact-length 4K / 32K / 128K needle-in-a-haystack prompt generator & recall scorer;
     * `hy_v4` OpenAI SSE & tool-call parser/stream test client;
     * Single-image ViT QA test harness;
     * A lightweight **CPU core-affinity / stability check** helper (avoiding unstable 3900X cores 9 & 11 / SMT 21 & 23).

Commit clean code + `control/ledger/L11-vit-and-bench-suite.json` to `exp/L11-vit-and-bench-suite` (push to `origin` if reachable, else clean local commit). Implementation is completely yours.
