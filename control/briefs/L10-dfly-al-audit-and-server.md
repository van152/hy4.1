# L10: Integrate L6 Fast DFly2.1 + Suffix into E2E Engine, Audit Low Core AL & Build OpenAI/SSE Server

Read `CHARTER.md`, `engine/target/`, `engine/runtime/dfly.hpp`, `engine/runtime/hybrid.hpp`, `control/ledger/L7-spec-e2e-and-sync-kill.json`, and `docs/research/R1-wave6-serving-and-load.md` first. Branch: `exp/L10-dfly-al-audit-and-server`.

## Direction
NOTE: `oak-direct` (`192.168.137.63`) is currently temporarily offline/unreachable — do full code audit, implementation, and local Windows unit tests first; if `oak-direct` comes back online during your run, compile & benchmark on `oak-direct` as well!

Two high-leverage goals:
1. **Unify L6's 3.93 ms DFly2.1 + 60ns Suffix (`engine/runtime/dfly.*`, `hybrid.hpp`) with L7's E2E engine (`engine/target/`) AND audit why L7's real DFly2.1 `AL` was only 1.23–2.29 on core prompts (code/math/zh/en) vs SGLang's 2.85–3.52**:
   - Check `git show exp/L7-spec-e2e-and-sync-kill:engine/runtime/dfly.hpp` vs `main`'s L6 `dfly.hpp` so L7's `engine/target/` compiles cleanly against L6's 2.96× faster DFly2.1 + 60ns Suffix + joint `(w_conf, cold_bytes)` adaptive `V_eff` selector!
   - Deep-audit L7's target→DFly handoff (`fuse012` pre-norm vs post-norm hidden capture, `IndexPool` tap layers `[25,29,33,37,41]`, KV positions, `slot_scale`, dynamic FP8 scaling) against `docs/model_spec.md` & `oracle/run.py` — fixing ANY subtle mismatch that depressed `AL` could double speculative speedup immediately!
2. **Build the clean OpenAI-compatible HTTP/SSE Streaming Server (`engine/server/`)**:
   - Implement `/v1/models` and `/v1/chat/completions` (streaming SSE + non-streaming), `hy_v4` reasoning (`high`/`no_think`) + tool-call delta parser, UTF-8 safe chunking, multi-turn prefix reuse hooks, and clean client-disconnect cancellation — backed by comprehensive local unit tests (runnable on Windows/Linux without GPU).

Commit clean code + `control/ledger/L10-dfly-al-audit-and-server.json` to `exp/L10-dfly-al-audit-and-server` (push to `origin` if `oak-direct` is reachable; otherwise leave clean local commit). Implementation is completely yours.
