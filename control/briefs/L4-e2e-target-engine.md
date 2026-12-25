# L4: First End-to-End 42-Layer Target Engine (Golden Parity + Real Decode tok/s)

Read `CHARTER.md`, `docs/model_spec.md`, `docs/research/R1-web-systems.md`, `engine/core/tier_loader.hpp`, `engine/kernels/`, and `oracle/golden.json` first. Branch: `exp/L4-e2e-target-engine`.

## Direction
`main` now has ALL three Wave 1 foundations merged:
- **L0**: exact 42-layer + DFly + ViT golden oracle (max err 0; NPZ tensors on `oak-direct` at `/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/`).
- **L1**: 200.6 GiB 3-tier loader (21.7s load, O_DIRECT AIO Engram 611 µs, 0 page-cache growth).
- **L2**: verified dual-AMD HIP + 43.14 GB/s Ryzen AVX2 INT4-g128 MoE (`857 µs/layer` hybrid K=1!), SWA/DSA/MLA, FP8-block128, iHC, and 1M Compressed Indexer kernels.

Your goal:
- Assemble the **first complete, verified 42-layer end-to-end C++/HIP + AVX2 target inference engine** (`engine/target/`) that runs real prefill + autoregressive decode on `/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4` on `oak-direct`.
- Verify numerical parity directly against L0's golden logits / NPZ intermediates (report max/mean abs diff and top-1/top-5 token match).
- Measure our **first real end-to-end decode tok/s** (both K=1 and batched K=8 verify readiness), exact per-component time breakdown (MLA/SWA/DSA, GPU MoE, CPU RAM MoE, Engram, iHC, LM head, PCIe sync), and peak VRAM/RAM, logging everything to `control/ledger/L4-e2e-target-engine.json`.

Design it cleanly so L3's DFly2.1 drafter and L5's hot-expert placement plug right in. Implementation is completely yours.
