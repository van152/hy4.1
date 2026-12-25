# hy4-infra Graveyard

Record disproven hypotheses and dead ends here with exact measurements so nobody repeats them.

## L2-core-kernels · 5c852f2 · oak-direct

- **Streaming every miss instead of AVX2:** for W4A8 K1/U16, pinned H2D + compute took 9209.487/5280.637 µs (GPU0/1) vs 1353.569 µs CPU. At K8/U115: 67694.061/36671.497 vs 9804.300 µs. Even K8/U16 was 9469.728/6592.476 vs 2837.877 µs. These are all-miss single-stream measurements, not a rejection of asynchronous promotion.
- **Single-block full-history top-k:** score + select at 1,048,576 tokens cost 2121.561/3733.280 µs. With two-stage exact radix selection and reuse of each key across heads: 557.961/649.440 µs, same selected IDs as stable FP64 reference.
- **FP8 exponent rebias alone:** real-weight relative L2 below 2e-6 hid a factor-of-two subnormal error. E4M3FN code 0x01 is 2^-9, not 2^-10. Keep the exhaustive code and midpoint checks in the attention benchmark.
