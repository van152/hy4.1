# hy4-infra Graveyard

Record disproven hypotheses and dead ends here with exact measurements so nobody repeats them.

## L0 — Hy4.1-flash-INT4, 2026-12-25

- Do not plan for 10 DSA / 32 SWA or individual expert keys. All 132 headers match the index: 12 compressed indexers, 30 wide SWA blocks and 41 fused expert sets (76,611,059,712 bytes including scales). Engram config 2/12/22/32 maps to keys 1/11/21/31.
- Mathematical equivalence is not bit parity. For the 64×96 vision fixture, reshaping a transpose changed the singleton batch stride and CPU convolution path (max abs 1.13249e-6 vs HF); reshape NHWC then permute gives 0. In the draft cross-check, dividing positions by powers rather than multiplying a rounded inverse changed D0 Q by 1.00136e-5.
- Dynamic A8 and widened-weight FP32 are separate targets: max abs 0.09295058 across the three-layer `Hello, world!` probe logits despite identical last top-5. See [spec](docs/model_spec.md).

## L1 — 2026-12-25 (oak-direct)

- Repeated whole-table `mincore` scans are too expensive inside the 30 s GPU lock. The first run loaded in 23.20 s and finished resident checks at 24.05 s but timed out in the lookup phase. Two idle-cache scans plus the lookup benchmark alone used 3.357 s of system time. Kernel `cachestat` over all four files took ~1 ms in a standalone probe; the full instrumented run now completes in 24.71 s.
- Do not size arenas from `hipMemGetInfo` alone. With weights loaded, Radeon VII reported 1,769,996,288 B free vs 862,728,192 B physical free (sysfs). Use the tighter budget, account for HIP overhead and recheck physical free after loading.

## L2-core-kernels · 5c852f2 · oak-direct

- **Streaming every miss instead of AVX2:** for W4A8 K1/U16, pinned H2D + compute took 9209.487/5280.637 µs (GPU0/1) vs 1353.569 µs CPU. At K8/U115: 67694.061/36671.497 vs 9804.300 µs. Even K8/U16 was 9469.728/6592.476 vs 2837.877 µs. These are all-miss single-stream measurements, not a rejection of asynchronous promotion.
- **Single-block full-history top-k:** score + select at 1,048,576 tokens cost 2121.561/3733.280 µs. With two-stage exact radix selection and reuse of each key across heads: 557.961/649.440 µs, same selected IDs as stable FP64 reference.
- **FP8 exponent rebias alone:** real-weight relative L2 below 2e-6 hid a factor-of-two subnormal error. E4M3FN code 0x01 is 2^-9, not 2^-10. Keep the exhaustive code and midpoint checks in the attention benchmark.

## L5-expert-trace-and-hotset · 6591180 · oak-direct

- **Maximizing GPU hits alone loses.** On 1,103 held-out rows, 8 RAM-backed replica slots/layer on GPU1 gave LRU 66.28%, decayed LFU 64.63%, and 4-of-8 probation 63.97% hits vs static 58.55%. But the fills cost 803.92 / 98.37 / 31.36 GB of H2D payload. Matched K1 means on layers 21–22: LRU 3625, LFU 1261, probation 926, static 871, prefix 1264 µs. Across all 41 layers synchronous probation cost 839 vs static 785 µs and worsened p95. Not a verdict on asynchronous admission.
- **Do not relax merge parity to save a capture.** In a discarded run, L25 expert 395 was common to all 15 bad rows (coordinates 17–18). L0 recomputation and L2 AVX2 reproduced the GPU discrepancy. A fresh pass, not patched outputs, passed all rows. Cause unresolved; 130/45,223 held-out top-16 sets changed between passes. Use the [ledger](control/ledger/L5-expert-trace-and-hotset.json) fingerprints. Rotate policies every eight rows; separate multi-second timing passes even reversed the apparent winner in a pilot.
