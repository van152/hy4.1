# hy4-infra

Single-sequence inference engine for **Hy4.1-flash-INT4** on a heterogeneous dual-AMD workstation: an RX 9070 XT (`gfx1201`) plus a Radeon VII (`gfx906`), with CPU-resident cold MoE experts and NVMe-backed Engram reads. It exposes OpenAI Chat Completions and Anthropic Messages APIs, including SSE streaming, tools and inline images.

> **Native GGUF Agent (L82–L102).** On this branch, start with the [experiment index](docs/agent/README.md), [model preparation](docs/agent/L82-native-gguf.md), [DSH setup](docs/agent/L83-agent.md) and [validation results](docs/agent/L102-agent-closeout.md). The native path reads the original GGUF expert blocks without converting them to W4.

> **Baseline: L80b.** `main` is actively evolving research code, not a packaged release. `SCOREBOARD.md`, `HANDOFF.md` and `docs/MORNING-QUICKSTART.md` describe the earlier L0–L28 campaign and are historical references, not the current runtime description.

## INT4 baseline runtime

- **Model:** 200.6 GiB checkpoint across 132 safetensors: 42 layers (10 sparse-attention, 32 sliding-window), gated MLA, four-stream iHC, one dense layer plus 41 MoE layers with 512 experts and top-16 routing, built-in DFly draft model and ViT.
- **Placement:** A0 and B25 topologies; lossless W4 cold experts are the default, with optional mixed-bit HYCB caches for CPU-cold execution. Engram tables stay on NVMe.
- **Long context:** text workers support up to **204,800 tokens** with `Q8_0` KV, automatic prefix reuse, chunked/turbo prefill and SWA graph capture.
- **Agent path:** `HY4_AGENT=1` enables matrix attention and the routed-expert fast path for long thinking turns. `HY4_DRAFT=auto|always|off|check` selects ordinary draft bypass, forced drafting, serial execution or K1 verification.
- **Profiles:** `global`, `code`, `math`, `zh`, `en`, `chat` and `code_zh` choose expert residency. Idle in-place profile changes are opt-in and require W4.
- **L80b focus:** balanced dual-pack routing, on-demand Z0 lane expansion/reuse, Agent cost accounting and protection of speculative decoding under FP6 research paths.

## Build

Requirements: Linux, ROCm/HIP supporting both `gfx1201` and `gfx906`, C++17/OpenMP, `libjansson.so.4`, and Python 3 with the packages in [engine/server/requirements.txt](engine/server/requirements.txt). Image requests additionally need NumPy, Pillow, CPU PyTorch and safetensors.

```bash
make -C engine/target ROCM=/path/to/rocm -j4
python3 -m pip install -r engine/server/requirements.txt
export MODEL=/path/to/Hy4.1-flash-INT4
```

The Makefile and launch scripts still contain site-specific defaults for ROCm, the GPU lock and CPU affinity. Override `ROCM` for the build and adapt `control/launch.sh` and `engine/server/launch.sh` for another host. The wrappers expect prebuilt binaries and never compile or install on startup.

## Run

```bash
# Text worker on 12 CPU cores; wait for "hy_v4 ready:"
HY4_SAFE_CORES=12 bin/hy4-server --model "$MODEL" --max-ctx 32768 --forever

# Image-capable worker (CPU ViT)
HY4_SAFE_CORES=12 bin/hy4-server --model "$MODEL" --vision --max-ctx 32768 --forever

curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":8}'
```

The server is loopback-only by default, serves one sequence and has **no authentication** — do not expose it publicly. Supported routes include `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health/live` and `/health/ready`. The wrapper's default timeout is 120 seconds; `--forever` disables it for an operator-supervised server.

Direct CLI smoke (9-or-10-core legacy launcher, 30-second limit including load):

```bash
bin/hy4-engine --profile code "$MODEL" check 12 802 8778 299 12749 341
bin/hy4-engine --help
```

## Key switches

| Switch | Effect |
|---|---|
| `HY4_SAFE_CORES=12` | Server default: CPU 0–11, text fast path. `9` or `10` selects the legacy guarded CLI launcher. |
| `--profile NAME` | Expert residency profile. `--allow-profile-morph` enables the unauthenticated idle POST `/v1/expert-profile` only for trusted loopback use. |
| `HY4_AGENT=1` | Enables the Q8 long-turn agent policy for text workers. |
| `HY4_DRAFT=auto\|always\|off\|check` | Draft acceptance/bypass policy; `check` verifies emitted IDs against serial K1. |
| `HY4_GRAPH=0` | Disables HIP graph capture on the text fast path. |
| `HY4_TOPOLOGY=A0\|B25` | Selects the GPU/CPU expert placement. A0 is the default. |
| `HY4_KV=q8_0\|bf16\|fp32` | KV cache format; server default is `q8_0`. |
| `HY4_COLD_FORMAT=mixedbit` | Opt-in lossy CPU-cold cache; also requires `HY4_COLD_CACHE` pointing at an audited sidecar. |

## Repository map

| Path | Purpose |
|---|---|
| `engine/server/` | Python HTTP front end for OpenAI Chat Completions and Anthropic Messages. |
| `engine/target/` | C++/HIP target runtime, model loader, decoding and CLI entry point. |
| `engine/kernels/`, `engine/runtime/`, `engine/prefill/`, `engine/core/`, `engine/vision/` | HIP/CPU kernels, templates, prefill paths, loader/tier code and vision. |
| `tracks/hotset/` | Expert profile data and tooling. |
| `scripts/` | Fast and agent benchmarks, telemetry reporting. |
| `control/`, `deploy/` | GPU guards, launch/recovery helpers and the disabled systemd template. |
| `docs/` | [Model specification](docs/model_spec.md) and the historical [L28 runbook](docs/MORNING-QUICKSTART.md). |
| [docs/agent/](docs/agent/README.md) | Native GGUF Agent reports, setup, replay and regression checks (L82–L102). |
| [docs/research/](docs/research/README.md) | Audits, research notes, the Agent retrospective and matched request timings. |
| `SCOREBOARD.md`, `HANDOFF.md`, `GRAVEYARD.md` | Historical measurements, handoff notes and known pitfalls. Verify claims against the current branch and hardware. |
| `Makefile`, `scripts/check_python.py` | Offline repository checks; no GPU or model required for `make check`. |

## Repository checks

```bash
make check          # Python syntax + shell syntax, no GPU/model
make check-native   # native CPU loader/decode/KV/profile checks (Linux toolchain)
```

On Windows/NTFS checkouts the executable bit may be lost; run wrappers with `bash` or
`chmod +x bin/hy4-engine bin/hy4-server scripts/*.sh`. If Git reports only mode changes,
`git config core.filemode false` is appropriate for such a checkout.

## Branch archive

Experimental branches are kept as tags `archive/exp/<name>` once they are no longer active.
Only `main` and the currently active experiment branch should remain as branches.
See [docs/research/README.md](docs/research/README.md) for the research log index.

## Scope and limits

Live performance depends on the exact machine, model assets, kernel build, launch profile and context length. Offline checks and cross-architecture IR do not certify ROCm execution, throughput or peak memory. The systemd unit is a disabled template; persistent service operation needs a separate safety review.

## License

[MIT](LICENSE).
