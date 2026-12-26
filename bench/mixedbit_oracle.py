"""CPU-only live audit. From repo root under the safe taskset:
g++ -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -fPIC -shared \
  bench/mixedbit_cpu.cc engine/core/safetensors.cpp engine/kernels/{cold_mixedbit,moe_avx2}.cpp \
  -l:libjansson.so.4 -o build-l30/audit.so
HY4_SAFE_CORES=9 engine/target/build/safe "$PY" bench/mixedbit_oracle.py --profile global --out build-l30/global

Not target throughput: the two logical GPU shards also run W4 on the CPU.
Uses L0 FP32 attention/dense/Engram and production AVX2 MoE at all 41 routed layers.
"""
import argparse
from contextlib import closing, contextmanager
import ctypes as ct
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from mixedbit_gate import CACHE, MODEL, cases, summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))
import text
from checkpoint import Checkpoint
from run import memory_guard
from weights import Weights


def checked(error):
    if error:
        raise RuntimeError(error.decode())


class Native:
    def __init__(self, args):
        lib = self.lib = ct.CDLL(str(args.lib.resolve()))
        lib.audit_init.argtypes = [ct.c_char_p]*4 + [ct.c_int]*2
        lib.audit_stage.argtypes = [ct.c_int]
        lib.audit_run.argtypes = [ct.c_int]*5 + [ct.c_void_p]*5
        lib.audit_init.restype = lib.audit_stage.restype = lib.audit_run.restype = ct.c_char_p
        paths = (args.model, args.cache, ROOT / "tracks/hotset/profiles.bin", args.profile)
        checked(lib.audit_init(*map(os.fsencode, paths), *args.slots))
        lib.audit_release.argtypes = []
        lib.audit_release.restype = None
        self.jobs = [0, 0]
        self.trace = getattr(args, "trace", None)
        self.lock = args.lock.open("rb") if args.lock else None

    @contextmanager
    def window(self):
        # Yield between short bursts with neither version of our 3 GB
        # dual-format staging area still resident.
        if self.lock:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            memory_guard()
            yield
        finally:
            if self.lock:
                self.lib.audit_release()
                fcntl.flock(self.lock, fcntl.LOCK_UN)
                # An immediate relock can repeatedly starve queued jobs.
                time.sleep(.02)

    def layers(self):
        layer = 0
        while layer < 42:
            with self.window():
                start = time.monotonic()
                while layer < 42:
                    if layer:
                        checked(self.lib.audit_stage(layer))
                        self.layer = layer
                    yield layer
                    layer += 1
                    if time.monotonic() - start >= 12:
                        break

    def run(self, ids, x, gains, mixed, k=8, cold_only=False):
        if (ids.shape != (len(x), 16) or gains.shape != ids.shape or x.shape[1:] != (1536,)
                or ids.dtype != torch.int32 or x.dtype != torch.float32 or gains.dtype != x.dtype
                or not all(t.is_contiguous() and t.device.type == "cpu" for t in (ids, x, gains))):
            raise ValueError("invalid AVX2 input layout")
        result = torch.empty_like(x)
        stats = (ct.c_double * 2)()
        checked(self.lib.audit_run(self.layer, len(x), k, mixed, cold_only, ids.data_ptr(),
                                   x.data_ptr(), gains.data_ptr(), result.data_ptr(), stats))
        if not cold_only:
            self.jobs[mixed] += int(stats[1])
        return result, list(stats)

    def moe(self, w, name, x, trace):
        # Match target::choose: stable bias-corrected top 16, then ascending ID.
        prob = w.linear(name + "gate", x).sigmoid()
        choice = prob + w(name + "gate.e_score_correction_bias")
        ids = choice.argsort(dim=1, descending=True, stable=True)[:, :16].sort(1).values
        gains = prob.gather(1, ids)
        gains = gains / (gains.sum(1, True) + 1e-20) * 3.998
        latent = w.linear(name + "routed_expert_down_proj", x)
        trace["inputs"] = ids.int().contiguous(), latent.contiguous(), gains.contiguous()
        merged, _ = self.run(*trace["inputs"], self.mixed)
        routed = w.linear(name + "routed_expert_up_proj", merged)
        shared = text.dense(w, name + "shared_experts.", x)
        return w.norm(name + "combine_output_norm", routed + shared)


def compare(native, inputs, repeats):
    # Interleave paired sweeps over identical W4 routes. Check K1 against K8
    # for BOTH formats, not W4 against the intentionally lossy candidate.
    if native.trace:
        ids, x, gains = inputs
        np.savez(native.trace / f"routes-{native.layer}.npz", ids=ids.numpy(),
                 x=x.numpy(), gains=gains.numpy())
    times = np.empty((repeats, 2, 2))
    jobs = []
    for width, k in enumerate((1, 8)):
        for r in range(repeats):
            for m in (0, 1) if (r + native.layer) % 2 else (1, 0):
                y, (us, count) = native.run(*inputs, m, k, True)
                if r == 0 and k == 1:
                    if not m:
                        ref_w4 = y
                    else:
                        ref_hycb = y
                elif not torch.equal(y, ref_hycb if m else ref_w4):
                    diff = (y - (ref_hycb if m else ref_w4)).abs()
                    raise ValueError(f"K1/K8 cold output mismatch layer={native.layer} "
                                     f"k={k} mixed={m} repeat={r} max={diff.max()} "
                                     f"count={diff.count_nonzero()} index={diff.argmax()}")
                if len(jobs) == width:
                    jobs.append(int(count))
                if count != jobs[width]:
                    raise ValueError("cold plan changed")
                times[r, width, m] = us
    return times, jobs


def forward(w, native, prompts, repeats=0):
    ids = {key: torch.tensor(row) for key, row in prompts.items()}
    streams = {key: w.embed(row)[:, None].expand(-1, 4, -1).contiguous()
               for key, row in prompts.items()}
    contexts = {key: {} for key in prompts}
    sums = np.zeros((repeats, 2, 2))
    jobs = np.zeros(2, dtype=np.int64)
    start = time.monotonic()
    with patch.object(text, "moe", native.moe), closing(native.layers()) as layers:
        for layer in layers:
            teacher = []
            for key in ids:
                native.mixed = key[1]
                trace = {}
                streams[key] = text.layer(w, layer, streams[key], ids[key], trace)
                if layer in w.ckpt.config["dfly_target_kv_layers"]:
                    contexts[key][layer] = trace["kv_cache"]
                if repeats and layer and not native.mixed:
                    teacher.append(trace["inputs"])
            if teacher:
                inputs = tuple(torch.cat(parts) for parts in zip(*teacher))
                times, counts = compare(native, inputs, repeats)
                sums += times
                jobs += counts
            if layer % 5 == 1:
                print(f"L{layer} wall_s={time.monotonic()-start:.2f}", file=sys.stderr, flush=True)
    results = {}
    with native.window():
        for key, x in streams.items():
            collapsed = text.hyper(w, "model.hc_head.hc_head_", x, {}, "head", head=True)
            hidden = w.norm("model.norm", collapsed)
            logits = w.logits("lm_head", hidden).numpy()
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            results[key] = logits, hidden, contexts[key]
    return results, dict(jobs=jobs.tolist(), sweep_us_k1_k8_w4_mixed=sums.tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=Path("build-l30/audit.so"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--profile", choices=("global", "code"), required=True)
    parser.add_argument("--slots", type=int, nargs=2, default=[1312, 4305])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", type=Path, help="shared memory-pressure lock, released between layer groups")
    parser.add_argument("--trace", type=Path, help="new directory for W4 route replay inputs")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one paired sweep required")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.trace:
        args.trace.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    data = cases(args.model)
    native = Native(args)
    w = Weights(Checkpoint(args.model))
    start = time.monotonic()
    results, speed = forward(w, native, {(d, m): row[:-1] for d, row in data.items()
                                          for m in (False, True)}, args.repeats)
    if min(native.jobs) <= 0:
        raise ValueError("no cold jobs")
    for (d, m), (logits, hidden, contexts) in results.items():
        np.savez(args.out / f"{d}-{int(m)}.npz", ids=data[d], logits=logits,
                 hidden=hidden.numpy(), **{f"kv{i}": kv.numpy() for i, kv in contexts.items()})
    report = dict(backend="CPU L0 f32 + native AVX2 MoE", profile=args.profile,
                  slots=args.slots, jobs=native.jobs, cold_only=speed,
                  seconds=time.monotonic()-start, maxrss_KiB=resource.getrusage(0).ru_maxrss,
                  **summarize(data, {k: v[0] for k, v in results.items()}))
    line = json.dumps(report, allow_nan=False)
    (args.out / "quality.json").write_text(line + "\n")
    print(line)
    return int(report["total"]["reject"])


if __name__ == "__main__":
    sys.exit(main())
