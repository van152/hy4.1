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

## L3 — 2026-12-25 (oak-direct)

- Approximate `rsqrtf` was not interchangeable with explicit FP32 sqrt/divide at Engram BF16 rounding boundaries. Even after reproducing the wave32 reduction order on CPU, 187 and 71 live outputs differed at layers 21 and 31 (max abs 0.0078125). With `__fdiv_rn(1.f,__fsqrt_rn(mean))` all 245,760 live outputs matched on this fixture; ordinary BLAS reduction still differs in four values. This is a local replay check, not upstream bit parity.

## L4-e2e-target-engine · oak-direct

- The default full L1 residency failed the RAM check (56,319 MiB available vs 54,828 + 2,048 required). Text-only inference omits ViT and draft (2,210,968,560 bytes) before partitioning. A 256 MiB planning allowance also failed the Radeon VII physical reserve check. Use 512 MiB overhead here, keeping the 768 MiB/device and 2 GiB host guards.
- libgomp with OMP_PLACES=cores and OMP_PROC_BIND=close set both the initial thread and a new thread to CPUs {0,12}, a single physical core, before the parallel MoE. Let the load readers use the union of places and restore the initial binding before decode.
- The 30 s lock includes cold load and release. Under concurrent CPU work, even 26.258 s load plus 425 ms prefill left insufficient time for a 24-token + replay run. Do not count partial runs, or treat K=8 verified positions/s as accepted generation speed.

## L7-spec-e2e-and-sync-kill · 4b0de37 · oak-direct

- HIP graphs did not move short-context K1 here. With the same HOT placement, 690 GPU0 SWA graph launches and 9.327 ms of capture/instantiation gave 16.711 vs 16.713 tok/s over 24 steps. Leave `HY4_GRAPH=1` opt-in. Disabling SDMA gave 16.43 K1 and **22.31** K8 positions/s vs 16.71 and 39.02 before batched MLA.
- High confidence is not a guarantee. The pilot math check verified 38 rows for 10 commits (2.57× serial cold bytes). Backoff reduced that to 14 rows (1.24×), but in the final longer math check still achieved only 15.55 vs 17.73 tok/s serial. Across code/math/zh/en the final 64 commits required 92 verified rows, 79.96 vs 68.09 GB cold, and **17.23 vs 17.71** tok/s. Do not extrapolate from Fibonacci or counting (27.19 and 30.57 net).
- AL alone misses rejected work. On Fibonacci both adaptive and fixed-full committed 16 in four rounds, but verified 17 vs 25 rows (14.81 vs 19.98 GB cold), yielding 27.19 vs 21.51 tok/s. See the [round ledger](control/ledger/L7-spec-e2e-and-sync-kill.json). Four early 30 s timeouts with 23.48–24.88 s loads are excluded even where output was printed.
