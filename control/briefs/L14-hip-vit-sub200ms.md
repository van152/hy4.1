# L14: Layer-Streamed C++/HIP 27-Layer SigLIP2 Vision Encoder (<200 ms @ 2048², Bounded Scratch VRAM)

Read `CHARTER.md`, `engine/vision/tower.py`, `docs/model_spec.md`, `docs/research/R1-wave2-systems.md`, and `docs/research/R1-wave6-serving-and-load.md` first. Branch: `exp/L14-hip-vit-sub200ms`.

## Direction
L11 delivered a bit-exact CPU 27-layer SigLIP2 Vision Tower (`max err 0` on 64×96), but a full 2048² image (4,160 visual vectors) takes **>900 seconds on CPU**! Meanwhile, the entire ViT is only **0.869 GiB** (~32 MiB/layer) — on RX 9070 XT (`gfx1201`) or Radeon VII (`gfx906`), streaming 1 layer at a time into a **strictly bounded transient scratch buffer (≤350 MiB VRAM so it NEVER evicts a single hot MoE expert!)** with double-buffered layer H2D + tiled FlashAttention/MLP can encode 2048² in **<200 ms** (~5,000× faster!).

Your goal (under `engine/vision/`):
1. **Build a native C++/HIP layer-streamed 27-layer SigLIP2 Vision Encoder (`engine/vision/vit_hip.*`)** targeting both `gfx1201` (Wave32) and `gfx906` (Wave64) via `/mnt/z/aiproject/qwen4-infra2/rocm102`:
   - Strictly bounded VRAM workspace (≤350 MiB, zero permanent VRAM occupancy when idle);
   - Exact `hy_v4_flash` ViT math (no 2D RoPE, 16×16 patch embed with bias, 27 transformer blocks with GELU & tiled SDPA, 2×2 spatial merge + `rmsnorm_mlp_adapter` projector + per-row newline embedding + 2 boundary tokens);
   - Wire cleanly into `engine/vision/` and `engine/server/` (`image_url` support).
2. **Verify thoroughly offline** (and on `oak-direct` if it comes back online during your run!):
   - Full C++ host + dual-arch (`gfx1201` + `gfx906`) AMD device-IR compilation check;
   - Exact parity tests against L11's `engine/vision/tower.py` (64×96, 256×288, and 2048² geometry/memory-budget checks).

Commit clean code + `control/ledger/L14-hip-vit-sub200ms.json` to `exp/L14-hip-vit-sub200ms` (push if reachable, else clean local commit). Implementation is completely yours.
