# L18: Device-Side Greedy Return Packet, Intra-Layer Event Overlap & Low-`m` Cold-Mixedbit AVX2 Speedup

Read `CHARTER.md`, `docs/research/R2-wave11-vram-cascade-and-overlap.md`, `docs/research/R1-wave11-anthropic-and-coldaudit.md`, `engine/target/`, and `engine/kernels/cold_mixedbit.cpp` first. Branch: `exp/L18-device-greedy-and-overlap`.

## Direction
Three concrete, high-leverage latency cuts on top of `main` (L13 Grand Unification v1 + L12 cold_mixedbit):

1. **Device-Side Greedy Argmax + Compact Return Packet (`engine/target/`)**:
   - On greedy decode / speculative verify, stop copying `[V, 120832]` logits across GPU0's 6.5 GB/s PCIe link every round (~0.6–1.0 ms wasted per round!).
   - Compute greedy `argmax` (plus optional top-2 / margin) directly on GPU (`gfx1201` Wave32 & `gfx906` Wave64) and return only a tiny pinned packet (`<256 B`), keeping full-logit D2H as an explicit parity/sampling toggle. Verify bit-exact `argmax` match vs host argmax (including tie-breaking!).
2. **Intra-Layer Event-Driven GPU/CPU Overlap (`engine/target/`)**:
   - Per R2 Wave 11: keep full `m=1..8` cold panel reuse (do NOT split V8 into 4+4), and overlap GPU hot-experts + shared-expert + next-layer Engram AIO with CPU cold-expert execution within the same layer using clean event-driven handoffs.
3. **Eliminate Low-`m` Unpack Overhead in `engine/kernels/cold_mixedbit.cpp`**:
   - R1 Wave 11 noted that L12's `cold_mixedbit.cpp` was 17.8–19.8% slower than W4 on large `U115/U128` low-`m` synthetic benchmarks on Windows due to low-`m` unpack overhead. Optimize the `m=1..2` inner AVX2 loop (register-resident nibble/bitplane unpack + FMA) while keeping bit-exact FP32 parity and benchmark before/after locally!

Verify C++ host + dual-arch (`gfx1201`/`gfx906`) AMD IR compilation and all unit tests locally (and on `oak-direct` if reachable). Commit clean code + `control/ledger/L18-device-greedy-and-overlap.json` to `exp/L18-device-greedy-and-overlap`. Implementation is completely yours.
