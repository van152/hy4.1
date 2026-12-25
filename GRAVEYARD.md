# hy4-infra Graveyard

Record disproven hypotheses and dead ends here with exact measurements so nobody repeats them.

## L1 — 2026-12-25 (oak-direct)

- Repeated whole-table `mincore` scans are too expensive inside the 30 s GPU lock. The first run loaded in 23.20 s and finished resident checks at 24.05 s but timed out in the lookup phase. Two idle-cache scans plus the lookup benchmark alone used 3.357 s of system time. Kernel `cachestat` over all four files took ~1 ms in a standalone probe; the full instrumented run now completes in 24.71 s.
- Do not size arenas from `hipMemGetInfo` alone. With weights loaded, Radeon VII reported 1,769,996,288 B free vs 862,728,192 B physical free (sysfs). Use the tighter budget, account for HIP overhead and recheck physical free after loading.

## L3 — 2026-12-25 (oak-direct)

- Approximate `rsqrtf` was not interchangeable with explicit FP32 sqrt/divide at Engram BF16 rounding boundaries. Even after reproducing the wave32 reduction order on CPU, 187 and 71 live outputs differed at layers 21 and 31 (max abs 0.0078125). With `__fdiv_rn(1.f,__fsqrt_rn(mean))` all 245,760 live outputs matched on this fixture; ordinary BLAS reduction still differs in four values. This is a local replay check, not upstream bit parity.
