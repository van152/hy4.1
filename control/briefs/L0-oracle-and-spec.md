# L0: Ground-Truth Oracle & Exact Hy4.1 Math Spec

Read `CHARTER.md` first. Branch: `exp/L0-oracle-and-spec`.

## Direction
Before our C++/HIP engine runs a single layer at speed, we need **100% unambiguous numerical ground truth** for `/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4`.

Your goal:
- Inspect the model files, tokenizer, `config.json`, `model.safetensors.index.json`, and exact tensor shapes/dtypes/scales (including `compressed-tensors` INT4-g128 packing, FP8-block128 scaling, `dfly_layers`, Engram, iHC, MLA/DSA/SWA, and ViT).
- Produce a clean, verified reference spec + lightweight `oracle/` script that can compute exact golden intermediate tensors and logits (even for 1–2 layers or a short token sequence, keeping RAM/VRAM safe on `oak-direct`) so every downstream kernel and end-to-end lane has an unquestionable parity target.
- Document exact tensor naming, packing bit-layout, and math equations concisely in `docs/model_spec.md` and log `control/ledger/L0-oracle-and-spec.json`.

How you structure and verify the oracle is entirely up to you.
