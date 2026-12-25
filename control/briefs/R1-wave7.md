# R1 Wave 7: Sub-2.5ms DFly2.1 RDNA4 Tricks, `qwen4-infra2` Server UTF-8/SSE Lessons & Coding-Agent Tool-Call Edge Cases

Continue in your persistent session. `docs/research/R1-wave6-serving-and-load.md` is committed to `main`.

## Direction for Wave 7 (Zero GPU usage)
1. **Breaking DFly2.1 Below 2.5 ms on `gfx1201` (RDNA4 Wave32)**:
   - L6 got DFly2.1 to **3.93 / 4.73 ms** (64 / 2048 history, 7/7 top-1) and identified the two remaining bottlenecks: GPU0 long-history MLA (`1.417 ms`) and sequential 7-slot INT4 LC (`0.84 ms`).
   - Research concrete RDNA4 (`gfx1201`) FlashDecoding split-K / absorbed MLA + INT4-g128 `v_dot4`/`v_fma` Wave32 tricks (and whether target-side LM head / final layer can overlap with DFly slot-0) while preserving strict FP32 attention reductions (per L6 graveyard).
2. **Audit `qwen4-infra2/main` Server/UTF-8/SSE Lessons (Read-Only)**:
   - Inspect `qwen4-infra2/main`'s HTTP/SSE/UTF-8 server & `L35`/`L45` ledgers on `oak-direct` (read-only) to extract concrete pitfalls (partial multi-byte UTF-8 splits across tokens, zero-spike streaming, client cancel, OpenAI/Anthropic agent protocol compatibility).
3. **`Hy4.1-flash` Coding-Agent (`chat_template.jinja`) Edge Cases**:
   - Audit `/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4/chat_template.jinja` for multi-turn tool calls, parallel tool calls, tool-response formatting, and `high` vs `no_think` switching so our upcoming `hy4-server` works out of the box with coding agents.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave7-dfly2ms-and-agent-ux.md`.
