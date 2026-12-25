# L24: End-to-End `HY4_COLD_FORMAT=mixedbit` Integration (Unlocking 32K/128K & B25 with ~19 GiB Freed RAM)

Read `CHARTER.md`, `engine/kernels/cold_mixedbit.hpp`, `engine/core/tier_loader.hpp`, `engine/target/`, and `control/ledger/L20-grand-unification-v2.json` first. Branch: `exp/L24-cold-mixedbit-e2e`.

## Direction
L20 and L21 both hit the same physical wall under raw W4 cold experts: **A0 4K FP32 has only 8.33 MiB RAM slack**, and **32K / 128K on A0 & B25 exceed the 57 GiB RAM hard cap**!
Yet `engine/kernels/cold_mixedbit.*` (already in `main` from L12) compresses cold RAM experts by **1.534×** (3,649,536 → 2,379,008 B/expert) while keeping **100% of GPU hot experts untouched lossless INT4-g128** — freeing **~19 GiB of host RAM**!

Your goal:
1. **Wire opt-in `HY4_COLD_FORMAT=mixedbit` (default stays lossless `w4`) end-to-end into `engine/core/tier_loader.*` and `engine/target/`**:
   - Load/pack cold RAM experts into the 2,379,008 B/expert `mixedbit` host arena (either from a pre-packed sidecar cache file or on-the-fly streaming pack during load without ever exceeding the 57 GiB RAM guard!) while keeping GPU0/GPU1 hot experts raw INT4-g128;
   - Dispatch CPU cold-expert calls in `engine/target/` to `cold_mixedbit` for `m = 1..8` when `HY4_COLD_FORMAT=mixedbit` is active.
2. **Prove Memory Envelope Unlock & Correctness Offline** (and on `oak-direct` if reachable!):
   - Verify exact planner admission for **A0 4K / 32K / 128K** and **B25 4K / 32K / 128K** (BF16 & Q8_0 KV, with DFly & Vision!) strictly under the **57 GiB RAM hard cap** — showing ~18–19 GiB RAM headroom unlocked;
   - Verify exact numerical parity of the wired `target` cold dispatch vs standalone `cold_mixedbit` reference (`m=1..8`, 9/10 healthy cores);
   - Full C++ host + dual-arch (`gfx1201`/`gfx906`) AMD IR compilation check + Python regression tests.

Commit clean code + `control/ledger/L24-cold-mixedbit-e2e.json` to `exp/L24-cold-mixedbit-e2e`. Implementation is completely yours.
