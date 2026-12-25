# hy4-infra Graveyard

Record disproven hypotheses and dead ends here with exact measurements so nobody repeats them.

### L0 — Hy4.1-flash-INT4, 2026-12-25

- Do not plan for 10 DSA / 32 SWA or individual expert keys. All 132 headers match the index: 12 compressed indexers, 30 wide SWA blocks and 41 fused expert sets (76,611,059,712 bytes including scales). Engram config 2/12/22/32 maps to keys 1/11/21/31.
- Mathematical equivalence is not bit parity. For the 64×96 vision fixture, reshaping a transpose changed the singleton batch stride and CPU convolution path (max abs 1.13249e-6 vs HF); reshape NHWC then permute gives 0. In the draft cross-check, dividing positions by powers rather than multiplying a rounded inverse changed D0 Q by 1.00136e-5.
- Dynamic A8 and widened-weight FP32 are separate targets: max abs 0.09295058 across the three-layer `Hello, world!` probe logits despite identical last top-5. See [spec](docs/model_spec.md).
