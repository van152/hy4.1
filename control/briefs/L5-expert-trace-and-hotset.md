# L5: Real Routing Traces, Asymmetric Hot-Expert Placement & Dynamic Cache

Read `CHARTER.md`, `docs/research/R2-algo-math.md`, `engine/core/tier_loader.hpp`, and `engine/kernels/` first. Branch: `exp/L5-expert-trace-and-hotset`.

## Direction
L2 proved that per-layer hybrid MoE latency is dominated by the **CPU cold-expert tail** (VRAM expert = ~8 µs, AVX2 RAM expert = ~85 µs). Under uniform placement, ~75% of routed experts hit RAM (~857 µs/layer -> ~35 ms/tok). If real routing is skewed and we place the right experts on GPU0/GPU1 (plus smart dynamic promotion/caching), we can slash cold RAM misses dramatically — directly multiplying end-to-end tok/s AND making DFly2.1 batch verification far more profitable!

Your goal:
- Measure **real routing distributions, Zipfian skew, layer-by-layer entropy, and cross-token expert co-activation** on `Hy4.1-flash-INT4` across diverse workloads (code, Chinese/English prose, reasoning/math, multi-turn chat) — including `U(K)` unique-expert growth for $K=1..8$!
- Design, build, and benchmark an **asymmetric per-layer hot-expert placement + dynamic cache/promotion module** (`engine/runtime/expert_policy.*` or `tracks/hotset/`) that exploits real routing skew across Radeon VII (1024 GB/s HBM2), RX 9070 XT (640 GB/s GDDR6), and 60 GiB DDR4 RAM.
- Prove exact hit-rate gains (uniform vs static profiled hot-set vs dynamic LRU/LFU/probation) and real latency reduction on `oak-direct` (using L2's hybrid MoE kernel!), logging results to `control/ledger/L5-expert-trace-and-hotset.json`.

How you collect traces and optimize the policy is entirely up to you.
