# R1 Wave 10: Client/Agent Integration UX (mcode/OpenAI/Pi), Post-Reboot Automated Recovery Spec & Integration Interface Audit

Continue in your persistent session. `docs/research/R1-wave9-code-audit.md` is committed to local `main`.

## Direction for Wave 10 (Zero GPU / zero SSH)
1. **End-to-End Client & Coding-Agent Integration Spec (`engine/server/`)**:
   - Audit `engine/server/` on `main` against real coding-agent clients (`mcode`, OpenAI Python SDK, `curl` SSE, Anthropic/Pi adapters):
     * Streaming `reasoning_content` + `tool_calls` delta schemas, `usage` reporting (TTFT, decode tok/s, DFly AL, prefix-cache hit tokens), `max_tokens` / `stop` sequences, `chat_template_kwargs.reasoning_effort` (`high` vs `no_think`), and multipart `image_url` (base64 + file path) routing into `engine/vision/`.
   - Catch any remaining protocol mismatches before we ship the unified server.
2. **Audit `L10` + `L11` + `L8` + `L9` Cross-Module Handoffs**:
   - Specifically verify the missing **L9 chunked prefill → L10 decode/DFly KV+IndexPool+Engram state handoff** contract (including how SWA-512 ring avoids overwriting the 7 rollback rows during K=8 verify!).
3. **Production Operations & Hardening**:
   - Design clean systemd user service / watchdog / auto-restart + memory/thermal/MCE safety guardrails for `hy4-server` on `oak-ubuntu` so it can run 24/7 reliably after reboot.

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R1-wave10-client-handoff-ops.md`.
