# L6: Crush DFly2.1 Draft Latency (<3 ms) + Zero-Cost Suffix-Hybrid Drafter

Read `CHARTER.md`, `engine/runtime/`, `control/ledger/L3-kv-engram-dfly.json`, and `docs/research/R2-wave3-topology-and-spec.md` first. Branch: `exp/L6-dfly-sub3ms`.

## Direction
L3 got standalone DFly2.1 working with 7/7 top-1 parity, at **10.59 ms** (64 history) / **14.05 ms** (2048 history). Yet DFly2.1 is only **1.19 GiB** — its bandwidth floor on RX 9070 XT (640 GB/s) is **~1.9 ms** and on Radeon VII (1024 GB/s HBM2) is **~1.2 ms**! Burning 14 ms on drafting every speculative round destroys our net tok/s budget.

Your goal:
- Profile and crush standalone DFly2.1 7-query draft latency on `oak-direct` from **10.6–14.0 ms down to <3 ms** (or as close to the physical bandwidth floor as possible!) while preserving **7/7 top-1 parity** (and checking both GPU0 `gfx1201` and GPU1 `gfx906` HBM2!).
  * Obvious leverage points to investigate: fused FP8-block128 & BF16 MLA/FFN kernels, fused INT4-g128 Logit Correction (`LC`) + device-side argmax/embedding lookup with **zero host syncs** across the 7 sequential slots, HIP Graph capture, and eliminating redundant dequant/alloc overhead.
- Also implement a lightweight, zero-overhead **Suffix/N-gram drafter + R2's adaptive verify-width selector** (`V_eff ∈ {1..8}` from DFly confidence head `w_conf` + suffix match + expected cold-expert bytes) ready to plug directly into the end-to-end speculative engine.
- Log exact before/after latencies (64 & 2048 history, GPU0 & GPU1) and parity in `control/ledger/L6-dfly-sub3ms.json`, commit to `exp/L6-dfly-sub3ms`, and push.

Implementation is completely yours.
