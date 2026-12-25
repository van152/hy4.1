# L22: Multi-Session Radix Prefix Tree + Opt-in Short-Context `C=2` Concurrent Decode Scheduler

Read `CHARTER.md`, `docs/research/R2-wave13-domain-profiles-and-batching.md`, `engine/runtime/`, `engine/target/`, and `engine/server/` first. Branch: `exp/L22-prefix-tree-and-c2`.

## Direction
R2 Wave 13 showed that for multi-agent coding workflows (`mcode` / 2 concurrent agents), short-context **`C = 2` concurrent micro-batching (no draft)** lifts aggregate throughput from **19.99 → 26.90 tok/s (+34.6%)** with zero speculative rejection waste! Meanwhile, multi-turn & multi-agent chats share huge system/repo prefixes where exact prefix reuse eliminates redundant prefill TTFT.

Your goal (under `engine/runtime/prefix_tree.*` and `engine/server/`):
1. **Multi-Session Radix Prefix Tree (`engine/runtime/prefix_tree.*`)**:
   - Reference-counted shared prefix blocks covering KV cache, DSA IndexPool 4-token groups, SWA-512 ring tail (with 520-row rollback protection), and Engram last-2-token state;
   - Bounded LRU eviction strictly within VRAM cap, zero stale rollback corruption, exact prefix-hit accounting.
2. **Opt-in `C = 2` Short-Context Concurrent Decode Scheduler (`HY4_MAX_BATCH=2`)**:
   - Safely co-schedule up to 2 concurrent active requests (defaulting to `C=1` when memory/context headroom is tight or DFly is active, strictly enforcing the 57 GiB RAM + per-card VRAM guard);
   - Share cold-expert panel reads across the 2 active sequences via the existing unpadded `m=1..8` AVX2 panel path.
3. **Verify thoroughly offline** (C++ unit tests for radix prefix hit/split/evict/rollback, C=2 vs C=1 exact parity, memory-guard negative tests, and Python server concurrency tests).

Commit clean code + `control/ledger/L22-prefix-tree-and-c2.json` to `exp/L22-prefix-tree-and-c2`. Implementation is completely yours.
