# R1 Wave 11: Anthropic `/v1/messages` + Vision HTTP Contract, L12 Cold-Mixedbit Systems Audit & Final Pre-Flight Checklist

Continue in your persistent session. `docs/research/R1-wave10-client-handoff-ops.md` is committed to local `main`.

## Direction for Wave 11 (Zero GPU / zero SSH)
1. **Anthropic `/v1/messages` + Multimodal Vision HTTP Contract (`engine/server/`)**:
   - Design the exact minimal adapter so `engine/server/` natively serves BOTH OpenAI `/v1/chat/completions` AND Anthropic `/v1/messages` (including thinking blocks, tool_use/tool_result streaming, `stop` truncation guard so partial tool calls are NEVER emitted, and base64/URL `image` blocks routed into `engine/vision/`).
2. **Systems Audit of L12 (`engine/kernels/cold_mixedbit.cpp` + `engine/core/tier_loader.cpp`)**:
   - L12 noted a synthetic regression on Windows for some large expert unions in `cold_mixedbit.cpp`. Audit `cold_mixedbit.cpp` locally to identify why (L1/L2 cache thrashing, thread-splitting granularity, or inner-loop instruction overhead on Zen 2) and give concrete micro-optimization fixes.
3. **Master Pre-Flight & Smoke-Test Matrix for `oak-direct` Recovery**:
   - Consolidate all pending real-hardware checks (L8/L9/L10/L11/L12/L13/L14/L15) into a single ordered 15-minute verification matrix so the moment `oak-direct` reboots we validate the entire unified stack with zero wasted steps.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave11-anthropic-and-coldaudit.md`.
