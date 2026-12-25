# R2 Wave 13: Domain-Specialized Hot-Set Profiles on L5 Traces & Concurrency C=2..4 Throughput Multiplier

Continue in your persistent session. `docs/research/R2-wave12-overlap-and-pruning.md` and `docs/research/R2-master-synthesis.md` are committed to local `main`.

## Direction for Wave 13 (Zero GPU / zero SSH)
Two high-leverage mathematical analyses directly on L5's 2.12M real routing traces (`tracks/hotset/`):

1. **Domain-Specialized Hot-Set Profiles vs Global Static Hot-Set**:
   - L5's 60 requests span 5 distinct domains (code, math, zh, en, etc.). Using L5's actual per-domain held-out traces, compute:
     * How much higher is held-out GPU hit rate if we use **per-domain hot-set profiles** (or 80% global core + 20% domain-specific tail swapped in ~200 ms on session start) vs the single global hot-set?
     * How many cold RAM bytes/token does domain specialization save on coding vs math vs Chinese QA?
2. **Continuous Micro-Batching (`C = 2, 4` Concurrent Requests) Roofline on Our Hardware**:
   - Our user runs multi-agent coding workflows (`mcode` / 2–4 concurrent agents!). When `C = 2` or `C = 4` requests decode simultaneously, they share cold RAM expert reads (just like `K = 2..4` speculative verify, except **100% of tokens are real commits with ZERO rejection waste!**).
   - Using L5's real traces and L2's measured AVX2/GPU kernels, compute exact aggregate tok/s and per-user tok/s at `C = 1, 2, 4` (with and without DFly2.1), plus KV/RAM memory bounds.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave13-domain-profiles-and-batching.md`.
