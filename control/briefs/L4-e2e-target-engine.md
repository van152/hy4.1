# L4: First End-to-End 42-Layer Target Engine (Golden Parity + Real Decode tok/s)

Read `CHARTER.md`, `docs/model_spec.md`, `docs/research/R1-web-systems.md`, `engine/core/tier_loader.hpp`, and `oracle/golden.json` first. Branch: `exp/L4-e2e-target-engine`.

## Direction
We now have both **L0** (exact 42-layer + DFly + ViT golden oracle, max err 0, full NPZ tensors on `oak-direct` at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/`) and **L1** (200.6 GiB 3-tier loader in 21.7s, 0 page-cache growth).

Your goal:
- Build the **first working end-to-end 42-layer C++/HIP + AVX2 target inference engine** (`engine/target/` or `engine/runtime/`) on top of L1's 3-tier loader that runs prefill + autoregressive decode on real `Hy4.1-flash-INT4` weights on `oak-direct`.
- Support all 42 layers (1 dense + 41 Latent MoE with GPU0+GPU1 hot experts & CPU AVX2 RAM experts, 12 DSA with IndexPool + 30 SWA-512 Gated MLA with learnable sink, 4-stream iHC, 4-layer O_DIRECT Engram, final `hc_head` + LM head).
- Verify numerical parity directly against L0's golden fixtures / NPZ intermediate & final logits (report exact max/mean abs diff and top-1/top-5 token match!).
- Measure our **first real end-to-end decode tok/s**, per-component breakdown (Attention/MLA, GPU MoE, CPU RAM MoE, Engram, iHC, LM head, PCIe sync), and peak VRAM/RAM on `oak-direct`, logging everything to `control/ledger/L4-e2e-target-engine.json`.

Keep the architecture clean and modular so L2's fastest micro-kernels and L3's DFly2.1 drafter can be plugged in right after. Implementation is completely yours.
