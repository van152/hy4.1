# Research and maintenance notes (2026-12-30)

These notes are internal engineering reports kept with the repository. They describe the
L80/L80b research state, audits and candidate directions; performance numbers quoted from
briefs are self-reported until a raw per-round log receipt is attached.

| Document | Contents |
| --- | --- |
| [AUDIT-2026-12-30.md](AUDIT-2026-12-30.md) | Repository audit, current bottleneck analysis and the GSQ-RCO Q3_K_S route |
| [COMMUNITY-2026-12-30.md](COMMUNITY-2026-12-30.md) | Community framework mechanisms mapped to this engine (llama.cpp moe-cache, Strata, ik_llama, KTransformers) |
| [DEEP-DIRECTIONS-2026-12-30.md](DEEP-DIRECTIONS-2026-12-30.md) | Ranked deep-dive directions for this specific dual-AMD machine |
| [ORIGINALITY-2026-12-30.md](ORIGINALITY-2026-12-30.md) | Originality/breakthrough comparison against community frameworks |
| [PLAN-COMMUNITY-FIRST-2026-12-30.md](PLAN-COMMUNITY-FIRST-2026-12-30.md) | Execution plan: community mechanisms first, then critical-path deep dives |
| [REPO-HEALTH-2026-12-30.md](REPO-HEALTH-2026-12-30.md) | Repository cleanliness/maintainability assessment and cleanup record |
| [WHY-NO-BREAKTHROUGH-2026-12-30.md](WHY-NO-BREAKTHROUGH-2026-12-30.md) | Retrospective: why the previous round plateaued (concurrency too wide, depth too shallow) |

## Follow-up: 2026-12-31

- [Native GGUF Agent reports, L82–L102](../agent/README.md) — preparation, launch, replay and validation.
- [Why Agent throughput broke through after L80](AGENT-BREAKTHROUGH-2026-12-31.md) — historical context, matched-work timing, and regression criteria ([60 native request records](agent-timing-L82-L101.csv)).

Historical research documents and briefs remain in the local-only archive outside Git.
