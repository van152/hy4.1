# L16: Anthropic `/v1/messages` + Multimodal Vision HTTP + `stop`-Truncation Guard + L9→L10 Prefill-to-Decode Handoff

Read `CHARTER.md`, `docs/research/R1-wave10-client-handoff-ops.md`, `engine/server/`, `engine/prefill/`, `engine/target/`, and `engine/core/tier_loader.cpp` first. Branch: `exp/L16-anthropic-vision-handoff`.

## Direction
`main` now has `L13-grand-unification-v1` (L8 + L9 + L10 + Q8_0 MLA KV, 109 dual-arch kernels) + `L11` (Vision + `bench/`) + `L12` (`cold_mixedbit.*` + `cpu_affinity.*`). R1 Wave 10 identified the exact remaining gaps to make the unified engine + server truly production-ready for real coding agents (`mcode`, Claude Code, OpenAI SDK, Pi):

1. **Anthropic `/v1/messages` + Multimodal Vision HTTP + Tool-Stream Safety (`engine/server/`)**:
   - Add `/v1/messages` (streaming SSE + non-streaming, thinking blocks, `tool_use`/`tool_result`, usage reporting) alongside `/v1/chat/completions`.
   - Fix the **`stop`-truncation partial tool-call bug** caught by R1-W10 (never emit an incomplete tool call on `stop` truncation, and enforce 1:1 tool-call/result ID validation before rendering `chat_template.jinja`).
   - Wire `image_url` / base64 `image` blocks cleanly to `engine/vision/`.
2. **Complete L9 Chunked Prefill → L10 Decode/DFly State Handoff (`engine/prefill/` + `engine/target/`)**:
   - Bridge L9's chunked prefill KV, IndexPool compressed keys, 520-row SWA ring, and Engram last-2-token state cleanly into L10's decode/DFly loop (and fix the 4,608 B `[0,4)` tiered-load undercount R1-W10 caught!).
   - Re-integrate L12's decoupled fast cold-load improvements cleanly into `engine/core/tier_loader.cpp` without losing L13's asymmetric hot-expert mapping or 57 GiB guard.
3. **Verify thoroughly offline** (C++ host + dual-arch AMD IR + full Python OpenAI/Anthropic/Vision/stop-guard/handoff unit tests; plus `oak-direct` if reachable).

Commit clean code + `control/ledger/L16-anthropic-vision-handoff.json` to `exp/L16-anthropic-vision-handoff`. Implementation is completely yours.
