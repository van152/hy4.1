# HANDOFF — Hy4.1-flash-INT4 · L28 Grand Unification v3

> **Historical L0–L28 handoff.** `main` is now L80b; see [README.md](README.md) and [docs/research/](docs/research/README.md) for the current state, audit and roadmap. The L28 gates below remain the recovery/verification contract.

**26 Dec 2026 CST · one offline candidate, no production or main promotion.** Use
`exp/L28-final-unification-v3` (local baseline `531c295`, L24 `4542b21`, L25 `12034ff`).
[Unified evidence](control/ledger/L28-final-unification-v3.json) · [Scoreboard](SCOREBOARD.md) ·
[Morning runbook](docs/MORNING-QUICKSTART.md) · [Known pitfalls](GRAVEYARD.md).
No new hardware speed or peak claims. Do not squeeze a 900 s run between
the 07:50 handoff and planned 08:00 shutdown. Do not enable the service.

- Lossless W4 remains the default. Static `--profile code` works with either format;
  in-place changes require W4. Fixed HYCB is opt-in, lossy and CPU-cold only.
  The GPU path retains original INT4. A70R is a different experiment, not this cache.
- Recovery requires a single main DFly K8 append, not 7+1. Leaf swap needs a reachable
  hit **and** an eligible miss. Old logs without per-call inputs, argmax, position,
  lease epoch, tail BDF, head bytes or complete memory evidence cannot pass.
- **Next decision:** authorized console/RAS review, then a pre-staged native ROCm 10.2
  bundle on the same verified OID. Offline tests and cross-IR cannot sign site health,
  real two-card operation, 128K quality, throughput, RAM or VRAM peaks.

## Real `gpu-host` Hardware Results [L0–L8]

Historical pre-outage measurements only. L0 ran on the site's CPU; L5/L8 hit ratios are held-out replays of captured routes, not hardware cache counters, serving rates or interchangeable slot budgets.

| Lane | Recorded result and its scope |
|---|---|
| [L0](control/ledger/L0-oracle-and-spec.json) | CPU FP32 oracle, six fixtures: **max abs error 0** on 604,160 target logits, 845,824 draft logits given target context and the small ViT fixture. Not GPU parity. |
| [L1](control/ledger/L1-memory-tier-loader.json) | **200.6 GiB** checkpoint footprint; its **88,670,319,684 B** resident tier payload placed in **21.7059 s**, with four Engram tables left on SSD. DDR4 read-sum **46.4443 GB/s** (12 threads), 64-row O_DIRECT AIO Engram p50 **611.153 µs**. No KV or decode in that load run. |
| [L2](control/ledger/L2-core-kernels.json) | **43.14 GB/s** logical payload at AVX2 W4A8 K1/U16; **96/96** prototype kernel checks across CPU/hybrid/two GPU paths, max relative L2 **6.04e-6**. Not a whole-model or raw DDR throughput measurement. |
| [L3](control/ledger/L3-kv-engram-dfly.json) | Real **128K (131,072)** KV/IndexPool allocation (**1,930,979,328 B** cache; model load **21.3078 s**) and **32/32** CPU rollback cases. Four-site Engram hash/I/O/residual p50 **1.22757 ms** (64-row ready p50 **488.487 µs**). Not 128K end-to-end generation. |
| [L4](control/ledger/L4-e2e-target-engine.json) | First 42-layer short-text E2E: **11.26598 tok/s** K1, prompt-logit max abs **2.0503998e-5**, ordered Top-5 **5/5** prompt and **8/8** K8 vs serial. K8 **26.50 verified positions/s**, not committed tokens/s. |
| [L5](control/ledger/L5-expert-trace-and-hotset.json) | **2,122,816** real captured routes; held-out static hot set **25.39% → 58.55%** GPU share (183,680 → 423,646 hits / 723,568 routes) at 1,066/4,141 resident expert slots, not E2E. Shipped capture excludes the first run with unresolved reference discrepancies. |
| [L6](control/ledger/L6-dfly-sub3ms.json) | Resident DFly2.1 A8 seven-slot proposal p50 on G0: **3.9307 ms** at history 64, **4.72571 ms** at 2,048; **7/7** top-1 per tested GPU/history case. CPU SuffixIndex hit p50/p95 **60 ns** in its lookup microbenchmark, not draft/target wall time. |
| [L7](control/ledger/L7-spec-e2e-and-sync-kill.json) | Hot ranked 24-step K1 **16.72478 tok/s**; fenced PCIe/sync **18.95059 → 3.535918 ms/step** at equal default expert job counts. Selected speculative cases **18.64203–30.57039 tok/s**; six-case net **20.44264 tok/s**, **110/110** matched outputs (104 decode commits), but math and English regressed. K8 **40.57 positions/s** is not generated tok/s. |
| [L8](control/ledger/L8-hotset-and-panel-gemm.json) | **442,055/723,568 = 61.09%** held-out hits (prefix **27.63%**), at 1,558/4,100 slots. Separate hot-only live pilot **12.99487 tok/s** used the **old padded** CPU path; it did not validate merged panel GEMM. Fixed-input AVX2 repeats exposed the 9/11 anomaly below. |

## 00:49 loss of access and recovery

**Root cause undetermined.** The handoff brief records 00:49. L7 records a successful run started at **00:48:08 CST**, and a later optional run that never launched (SSH exit 255). L8 logged **12/240** mismatches on the new kernel, **25/240** on the old one, and **28/240** on the new one with reversed OpenMP placement; first differences followed physical cores **9/11**, not worker IDs. Separate invocations exited **245** and SSH dropped during a reversed old-kernel run. Post-outage ledgers record connection timeouts, not a diagnosed kernel panic. The workspace has no contemporaneous previous-boot MCE/SMCA record tying the outage to those cores. Isolate them; do not report an MCE, failed silicon or even a boot failure as established. See [RAS evidence procedure](docs/research/R1-wave8-core911-and-al-audit.md) and [operator handoff](docs/research/R1-wave10-client-handoff-ops.md).

1. **Authorized console only.** Stop admission and preserve logs, owner/lock state and artifacts. Reboot `gpu-host` only with approval and the old owner known safe to stop. The recovery scripts target `gpu-host`; establish whether those names resolve to the same site by boot ID, device BDFs, NVMe/model mounts, shared GPU lock and destination repo. Do not assume equivalence.
2. **Read RAS before running compute.** Use `journalctl --list-boots`, `journalctl -k -b -1` and `journalctl -k -b 0`. Save timestamps, CPU/APIC and Bank/STATUS/IPID/ADDR/SYND where available; check EDAC, AER, NVMe, GPU resets and temperatures. Missing prior logs, unexplained hard errors or new failures are stop conditions, not clean results.
3. **Isolate, then verify, not just pin.** Historical SMT partners of 9/11 are **21/23**. Revalidate the boot's CPU/core/APIC/SMT/L3 map, then start with the 9-physical-core mask `0-8,12-20` (also leaves out 10/22); run deterministic AVX2 canaries on approved cores. Verify effective cpuset for all TIDs, whole-tree memory ≤**57 GiB** with swap off and stricter ancestors honored, and approved per-card READY headroom ≥**768 MiB**. A 10-core test requires separate approval; any recurrence on nine cores stops bring-up.
4. **Prepare, do not publish first.** On the clean L28 branch use `python -B bench/offline_gate.py --no-write` and `pwsh -NoProfile -File control/recover_and_verify.ps1 -PlanOnly`. Neither grants site clearance. The [morning card](docs/MORNING-QUICKSTART.md) describes the separately authorized manifest, exact artifact set, immutable T0 and recovery command. No build, fetch, reboot, retries or promotion during recovery.

## Source inventory and limits [L9–L28]

The early rows describe historical results, not reruns on the candidate. “main” below identifies inherited work. L28 combines the L23/L26/L27 baseline with L24 and L25 on the **experiment** branch only.

| Lane | Inventory and acceptance ceiling |
|---|---|
| [L9](control/ledger/L9-fast-prefill-and-longctx.json) · main | Chunked/bulk prefill, owner-local handoff, long-context schedules. 81 synthetic schedules and 35 kernels/arch IR; no live prefill rate or recall. |
| [L10](control/ledger/L10-dfly-al-audit-and-server.json) · main | Fast L6 drafter + post-`model.norm` capture correction; OpenAI Chat/SSE single-sequence service. No repaired DFly acceptance/throughput measured on oak. |
| [L11](control/ledger/L11-vit-and-bench-suite.json) · main | CPU SigLIP2 vision and locked bench/needle harness; same-host small oracle and 28 offline bench checks. Large-image geometry is not a timing result. |
| [L12](control/ledger/L12-cold-mixedbit-and-10core-avx2.json) · main | HYCB W2/W3/W4 AVX2 library, 9/10-core guard and bounded loading. Synthetic arithmetic/fault tests; **not** a stock full-model HYCB resident loader. |
| [L13](control/ledger/L13-grand-unification-v1.json) · main | v1 hot placement + unpadded paired panel GEMM + bulk/DFly handoffs, Q8_0 KV and **520-row** long SWA rollback. Mock/IR; no deployed 32K service. |
| L14 · branch `f7d34e6` | Candidate HIP ViT path and staged geometry/workspace/precision work; offline only. Target latency is not an achieved SLA. Distinct from the later L19 merge. |
| [L15](control/ledger/L15-lc-beam-and-audit-fixes.json) · main via L20 | B1/B2/B4 LC beam/equal-budget leaf swap, ordered Top-5 and non-finite negatives. A switch saying swap=1 is not coverage. |
| [L16](control/ledger/L16-anthropic-vision-handoff.json) · main via L20 | Anthropic Messages + OpenAI JSON/SSE, whole-batch tool fencing and inline PNG/JPEG CPU tower via private FP32 pipe. Real-model/SDK acceptance still open; no multi-tenant exposure. |
| [L17](control/ledger/L17-vram-cascade-and-b25.json) · main | B25 layer ownership plus prior-to-exact 4 B cascade mask. Mock/cross-IR; not measured dual-card DMA savings or an exact head packet. |
| L18 · via L23 | 8 B/row exact greedy (**64 B** for one K8 head), intra-layer overlap, low-`m` CPU improvements. CPU/mixed-fixture checks + 111 kernels/arch IR, not a live device or bandwidth result. |
| [L19](control/ledger/L19-vit-wmma-and-engram-prefetch.json) · main | RDNA4 WMMA HIP ViT candidate and coalesced 512-row Engram AIO integration; offline parity/IR. The merged HTTP backend still uses the CPU tower. |
| [L20](control/ledger/L20-grand-unification-v2.json) · main | A0/B25 guarded loaders, 57 GiB plan, L15–L17 protocols and legacy L20 smoke; 68 Python cases and 125 kernels/arch IR. Empty-card A0 4K FP32 HTTP plan had **8,738,592 B (8.33 MiB)** slack; not usable site reserve. |
| L21/L26 · inherited | Seven static L5 profiles, idle W4 morph, rebind and rollback. A0 1,265/4,339 slots: 112,306/156,128 held-out code hits (71.93%), not a live speedup. |
| L22 · separate protocol | Not a C=2 release. Do not infer C=2 support from the optional recovery probe; retain single-sequence HTTP and native completion fencing. |
| L23 · inherited | 8-byte greedy keys, 64 B K8 head return, full-row finite checks, 41-layer overlap, partial stripes and guarded CLI wrappers. HTTP remains trusted loopback only. |
| [L24](control/ledger/L24-cold-mixedbit-e2e.json) · merged | `HY4_COLD_FORMAT=mixedbit` + `HY4_COLD_CACHE` loads one no-shadow HYCB cold arena. Panel bytes 3,649,536 → 2,379,008 (1.534×). The 12 audited BF16/Q8_0 plans at 4K/32K/128K on A0/B25 save **18.19–19.38 GiB of payload**; minimum planning slack 15.78 GiB. Not RSS. |
| [L25](control/ledger/L25-recovery-hardening-and-gate.json) · merged | PowerShell → shell start → bounded supervisor → strict checker. No automatic publication. Ordered Top-5, physical headroom, append evidence, exit status, drain and latch are mandatory. |
| L27 · inherited | Paired ABBA/BAAB runner and independent A70R adaptive packer. Offline tests only. |
| [L28](control/ledger/L28-final-unification-v3.json) · candidate | Code `0c1cfe7`: **32/32** offline checks, 13 C++ programs, two libraries, **127 Python passes** (13 suites; only live HIP ViT skipped), **26/26** PowerShell paths. Static and morph-enabled `--profile code`: Chat + Messages HTTP 200 with real tokenizer and test worker. Separate IR: 155 definitions / 153 distinct symbols per arch, matching by TU. No final device link. |

## Release gates for the next owner

- **Keep the baseline.** Start with A0/W4/B1, leaf/cascade off, host greedy and overlap off (flags only on builds supporting them). Prove per-card/BDF identity, real charge/peak, effective total host limit, 9-core scope, AIO/HIP drain and precision on one immutable candidate. Verify host→check→device before enabling overlap. Preserve **520** persistent SWA rows (bulk **512+chunk** is staging), DSA carry, raw Engram last-two, post-norm taps and rollback.
- **Verifier and protocol before promotion.** Enforce strict bound telemetry, same run/boot/binary/model/gold and actual successful process exit. Prove a single main K8 append (not 7+1 or summed rows), reachable leaf hit and eligible miss, whole ordered Top-5/finite checks, RAM and each card's physical peak. Preserve Chat and Messages tool batches only after natural EOS, validated native `done` and whole schema/ID validation; prove inline image cold `done 0` with first language token. L24 additionally needs full-model residency and per-format quality/PPL/long-context tests; L22 needs independent C1/C2 and exact retirement.
- **Time and release:** use only prebuilt, same-OID artifacts; **G 0–120 / A 120–230 / B 230–330 / C 330–455 / D 455–580 / E 580–695 / F 695–840 / H 840–900 s** from one monotonic T0, no borrowing or nested locks. H proves native ACK, AIO/HIP and process-tree retirement, per-card idle and shared lock return even after failure/transport loss. If not proved, latch; no next owner. Real dual-arch ROCm 10.2 link/ISA, real weights and A0/B25/SDK/Vision, live telemetry and shutdown/reboot lifecycle remain required. Separate approval and exact fast-forward/readback outside the window; no unit enablement.
