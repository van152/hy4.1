# hy4-infra

> 公开文档中的 gpu-host、<gpu-host>、/home/user 是脱敏占位符，请替换成你的 SSH 别名和本机路径；可执行脚本中的本机路径需按实际环境调整。
> 迁移提示：旧的 wt/... 实验工作树、构建产物和缓存已清理，下方命令中的 wt/... 路径不再存在，需要时请按历史提交自行重建。当前 main 顶部为 L80/L80b 研究代码，L28 内容属于历史验证说明。


Single-sequence Hy4.1-flash-INT4 inference for **gpu-host**. The engine runs
the target and a DFly draft on two different AMD GPUs, computes cold experts
on the CPU, and reads Engram rows from NVMe. The HTTP front end speaks
OpenAI Chat Completions and Anthropic Messages, including streaming, tools
and one inline image.

**Commissioning only.** The wrappers below run a locked, **30-second smoke
including model load**, not a daemon. The systemd user template is disabled.
Offline checks do not certify ROCm execution, live memory peaks or throughput.

## Verify the L28 candidate

From a clean Windows checkout of `exp/L28-final-unification-v3`:

```powershell
python -B bench/offline_gate.py --no-write
pwsh -NoProfile -File control/recover_and_verify.ps1 -PlanOnly
```

These commands are offline. See the [morning card](docs/MORNING-QUICKSTART.md)
for dependencies and the separately authorized, pre-staged recovery procedure.
The real run requires a reviewed OID and site manifest, a matching clean NVMe
checkout, previous-boot RAS review and nine-core isolation. It never rebuilds,
reboots or changes main. No publication by default; only an explicit
`-Publish` after GABCDEFH can push the experiment ref. Stop on failure.

Prerequisites on oak: mounted NVMe, Linux cgroup v2 with delegated CPU and
memory controllers, a user systemd manager, readable journals, both render
devices, the shared ROCm 10.2 tree, C++17/OpenMP, Make, libjansson.so.4,
the pinned checkpoint and L0 reference files. Recovery expects
`/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/full.npz` and
the L0 `.small/bin/python` environment (override with `-Python /absolute/path`).
Use Python 3.11+ with NumPy, Jinja2, tokenizers, h11, jsonschema, CPU PyTorch,
Pillow and safetensors; the recovery suite also exercises the openai and
anthropic SDKs against local fixtures.

## Quickstart on gpu-host

Run only after site clearance, from the **verified**, same-OID checkout.
Do not build on the home filesystem. The wrappers require prebuilt
`safe` and `target` and never install dependencies or compile on startup.

```bash
base=/mnt/z/aiproject/hy4-infra
cd "$base/wt/L28-final-unification-v3"
export MODEL=/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4
export PYTHON="$base/wt/L0-oracle-and-spec/.small/bin/python"
export HY4_SAFE_CORES=9
bin/hy4-engine --help
bin/hy4-server --help
# If rebuilding in a separate reviewed NVMe checkout:
# make -j4 -C engine/target

# Native token IDs: compare serial with adaptive greedy, cap 12 new tokens.
bin/hy4-engine "$MODEL" check 12 802 8778 299 12749 341
# One serial K1 vs K8 replay block; JSONL on stdout, diagnostics on stderr.
HY4_GREEDY=check HY4_OVERLAP=1 bin/hy4-engine "$MODEL" speed 1

# Separate run, not concurrent with an engine command.
bin/hy4-server --model "$MODEL" --port 8080 --capacity 4096
```

Wait for `hy_v4 ready`, then in a second terminal during the watchdog window:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":8}'
```

The server is loopback only, **unauthenticated**, for one trusted sequence.
Do not expose it publicly. `/v1/messages` is the Anthropic endpoint. Reuse a
prefix only within the same trusted `X-Hy-Session`, API, reasoning mode and
profile epoch.
The 1 MiB JSON body limit includes the inline PNG/JPEG. Capacity includes
prompt, image positions and output. Native `serve` is a private pipe protocol,
not the HTTP entry point.

### Expert profiles (L26)

Use the reviewed L28 build. In-place swaps require lossless W4.
`make -C engine/target` copies the checked-in L5 bank next to the binary.
Without a profile the normal placement policy is unchanged; `global` is a
trained order, **not** the default prefix. Choose one of `global`, `code`,
`math`, `zh`, `en`, `chat`, `code_zh` (70:30 code/Chinese). CLI overrides
`HY4_EXPERT_PROFILE`; do not combine with `HY4_EXPERT_MAP`, `HY4_EXPERT_ORDER`
or `HY4_RANKS`. `HY4_PROFILE_FILE` can relocate the same checksum-checked bank.

```bash
# Separate guarded smokes, one at a time:
bin/hy4-engine --profile code "$MODEL" check 12 802 8778 299 12749 341
bin/hy4-server --profile code                         # static; POST disabled
bin/hy4-server --profile code --allow-profile-morph   # trusted loopback only

# From another terminal while the last server is idle:
curl -sS http://127.0.0.1:8080/v1/expert-profile \
  -H 'Content-Type: application/json' -d '{"profile":"zh","expected_epoch":0}'
```

The first epoch is 0. A successful POST returns `profile`, `epoch` and
`swaps` (exchange pairs per GPU). The optional `expected_epoch` rejects stale
writers (409). Same-profile requests keep the epoch and prefix. A change
excludes both generation APIs (429 while busy), clears KV and swaps only
the residency difference. It keeps shared owners, fixed card quotas and
B25 locality. On A0 the resulting GPU split need not match a fresh load.
Before publication the worker checks owner counts, reads back the device
view tables byte for byte and fences both cards. A confirmed rollback keeps
the old profile but retires the prefix; an uncertain commit or rollback
takes the worker out of service. This endpoint
has **no authentication**. The wrapper's 30-second watchdog still applies.

Offline reproduction, from this tree:
```bash
make -C engine/core cpu-check && make -C engine/target cpu-check
python tracks/hotset/profiles.py --check engine/target/build/test_profiles
```
On 156,128 held-out L5 code routes, `global` → `code` gives 46.99% → 70.06%
at the historical A0 1,066 / 4,141 slots and 49.56% → 71.93% at the synthetic
4K 1,265 / 4,339 slots below. These are **route hits**, not speed or a promise
of admission. Named profiles use seven rather than eight loader ring slots
to cover fragmented slice metadata. The ring retires before the two-panel
exchange scratch is allocated; neither the 57 GiB cap nor reserves change.

### Bench

From the same root and environment, with an idle worker for live HTTP only:

```bash
"$PYTHON" -m bench wire                     # offline wire fixture
"$PYTHON" -m bench replay                   # historical L7 ledger, not new speed
"$PYTHON" -m bench needle --model "$MODEL" --length 4096 --depth 50
"$PYTHON" -m bench wire --endpoint http://127.0.0.1:8080
```

Results go to a fresh `bench/out/<UTC>/`. Without an endpoint, needle and QA
check fixture construction, **not** recall or answer correctness. See
`python -m bench --help` for reference parity and paired decode options.

## Architecture and budgets

- **Checkpoint:** 200.6 GiB across 132 safetensors. 42 layers: 10 sparse
  attention, 32 sliding-window (512), gated MLA and four-stream iHC.
  One dense layer then 41 MoE layers, 16 of 512 experts per token. The
  72.07 GiB of group-128 INT4 experts span VRAM and DDR4. Selected projections
  use block FP8; other weights include BF16.
- **Execution:** RX 9070 XT (`gfx1201`, Wave32) and Radeon VII
  (`gfx906:sramecc+:xnack-`, Wave64), 16 GiB each, no direct P2P. A0 keeps
  the backbone on GPU0 and joins GPU0, staged GPU1 and CPU expert outputs.
  B25 moves layers 25–41, embeddings/head and draft to GPU1 and limits each
  layer to owner-local GPU experts plus CPU. The CPU is a Ryzen 9 3900X
  with AVX2/FMA and 60 GiB RAM, no swap.
- **Engram:** 118.20 GiB stays on SSD. Text decode coalesces the four sites
  (zero-based layers 1/11/21/31) in one round submission. Overlap uses one
  collector, separate site buffers and owner-local event joins. Inline images
  keep the masked fallback. HTTP uses CPU ViT; the separate HIP ViT retains
  RDNA4 WMMA and Radeon VII fallback kernels.
- **Decode:** DFly proposals are speculative. Only the exact target accepts a
  prefix. A cascade mask can prune work but cannot authorize a token.
  The compact path reduces each 120,832-float row to an 8-byte key on the
  tail GPU. Ties select the lowest ID and nonfinite rows fail. K8 head D2H
  requests are **3,866,624 B host / 64 B device / 3,866,688 B check**,
  not total PCIe volume or measured speedups. Full-logit callers, traces,
  parity and fenced profiling retain logits.

### Admission and headroom

Both CLIs check two cards below 3,072 MiB used and at most 30% busy before
and inside the shared GPU lock. They require a verified scope (or request a
transient user scope) with a restricted CPU mask, memory high/max and no
swap. Nine cores use `0-8,12-20`; ten add `10,22` only after validation.
The safe launcher verifies topology and probes AVX2 before starting the
worker. The planner caps **charge including reserves** at 57 GiB
(61,203,283,968 B) or a lower caller limit. READY rechecks at least 2 GiB
available RAM and 768 MiB free on **each** GPU.

A0 now uses the spare fraction of each 41-layer expert stripe instead of
dropping both partial stripes. Synthetic production-planner results for two
empty 16 GiB cards, FP32 KV, eight loader ring slots, 192 MiB runtime
allowance and the unchanged 4 GiB combined A0 envelope:

| Preset | GPU0 / VII expert slots | 9-core slack | 10-core slack |
|---|---:|---:|---:|
| Short speculative, 512 | 1,368 / 4,339 | 616.15 MiB | 608.15 MiB |
| Server, 4,096 | 1,265 / 4,339 | 256.95 MiB | 248.95 MiB |

The old uniform 4K ten-core estimate was **8.33 MiB**. With 64 MiB less
room on each card the new 4K plan retains 127.92 / 119.92 MiB (9 / 10
cores); 160 MiB less per card trips the RAM cap at both counts. These are dry
charges, not measured peaks. An idle GPU can still have too little free
memory. Check `host_charge`, `host_slack`, `expert_slots` and actual peak
telemetry; on refusal reduce capacity or stop, never weaken reserves.

## A/B controls

Keep model, placement, prompt, capacity and core count fixed. Change one
setting per run. Compare ordered parity before trusting performance.

| Setting | Default and alternatives |
|---|---|
| `HY4_GREEDY` | `host` (full), `check` (same-head host vs packet), `device` (compact greedy). Device-only `speed` checks IDs, not logit error. |
| `HY4_OVERLAP` | `0`; `1` overlaps shared projection, routing, GPU/CPU work and Engram preparation. `bench` fences for profiling; use `speed` for overlap. |
| `HY4_TOPOLOGY` | `A0` or experimental `B25`. Use actual files for `HY4_EXPERT_ORDER` or `HY4_EXPERT_MAP`; friendly `k1`/`k8` aliases belong to `engine/target/run.sh` only. |
| `HY4_LC_BEAM`, `HY4_LC_LEAF_SWAP` | Width `1` (default), `2` or `4`; swap defaults to `0`, `1` requires width 2 or 4. |
| `HY4_VRAM_CASCADE`, `HY4_GRAPH` | Both off; set individually to `1` for screening or graph experiments. |
| `HY4_KV`, `HY4_CHUNK` | `fp32` and `0` through 4,096 positions, `bf16` and `128` above. `q8_0` is experimental. A legal size does not guarantee admission. |
| `HY4_SAFE_CORES`, `HY4_LOAD_SYNC` | Wrappers default to `9` and asynchronous load. Use `10` only after CPU checks; `1` selects synchronous loading for comparison. |

Lossless W4 remains the default. Opt-in `HY4_COLD_FORMAT=mixedbit` requires
an audited `HY4_COLD_CACHE` sidecar and CPU cold execution. Only CPU-resident
experts use lossy fixed HYCB; GPU experts retain the original INT4 bytes.
Static profiles work; morphing requires a new W4 load. This is not the A70R
packer, a quality result or a measured speedup.

## Service and evidence

[deploy/hy4-server.service](deploy/hy4-server.service) is a **disabled user
template** with no install target, no restart and an operator-controlled
per-boot verification condition. Recovery neither installs it nor creates
the marker. Leave it disabled until live verification passes. Before any
manual commissioning, point both paths at the reviewed, built SHA and check
the user manager's effective controllers and environment. The 30-second
watchdog still applies; persistent use requires a separate safety review.

See [CHARTER.md](CHARTER.md), [SCOREBOARD.md](SCOREBOARD.md) and the
[L28 evidence ledger](control/ledger/L28-final-unification-v3.json).
