"""Offline HYCB tools. From repo root (Linux, after verifying CPU topology):
  mkdir -p build
  c++ -shared -fPIC -std=c++17 -O3 -ffp-contract=off -mavx2 -mfma \
      engine/kernels/cold_mixedbit.{cpp,pack.cc} -o build/hycb.so
  # Use a frozen rank.py table and the original FULL L0 NPZ, not just top-5.
  taskset -c 0-8,10 python3 oracle/run.py --ids 802 8778 299 12749 341 \
      --layers 42 --check full --out build/full.npz
  tool=engine/kernels/cold_mixedbit.py
  taskset -c 0-8,10 python3 "$tool" pack build/cold --ranks build/ranks --gpu 30 100 --mode example
  taskset -c 0-3 python3 "$tool" identity build/cold --teacher build/full.npz
  taskset -c 0-3 python3 "$tool" screen build/cold --teacher build/full.npz

For a calibrated alternative supply --mode calibrated --train TRAIN.npz --price
and --max-relative. TRAIN is an independent oracle/run.py F32 trace (use
--trace-layers 1 ... 41); unobserved rows/experts are not forced to a quota.
Example is a fixed-size weight-only experiment, not a quality recommendation.
All outputs are separate from the read-only checkpoint, including on failure.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

ORACLE = Path(__file__).resolve().parents[2] / "oracle"
sys.path.insert(0, str(ORACLE))
from checkpoint import Checkpoint, DEFAULT_MODEL, digest

GOLD = json.loads((ORACLE / "golden.json").read_bytes())["full"]
IDS = GOLD["ids"]
DIM = 1536
MODES = ("identity", "w3", "example", "calibrated")
MAX = 3655936


class Codec:
    def __init__(self, path):
        self.dll = ct.CDLL(str(path.resolve()))
        ptr, integer = ct.c_void_p, ct.c_int
        self.dll.hycb_pack.argtypes = [ptr, integer, integer, integer, ptr, ct.c_double, ptr, ptr, ptr]
        self.dll.hycb_pack.restype = ct.c_char_p
        self.dll.hycb_expand.argtypes = [ptr, ct.c_size_t, integer, integer, integer, ptr]
        self.dll.hycb_expand.restype = integer

    def pack(self, raw, layer, expert, mode, importance=None, price=0.):
        if len(raw) != 3649536:
            raise ValueError("bad expert length")
        if importance is not None:
            importance = np.require(importance, dtype=np.float64, requirements=["C", "A"])
            if importance.shape != (3*DIM, DIM):
                raise ValueError("bad calibration shape")
        buf = ct.create_string_buffer(MAX)
        n = ct.c_size_t()
        proxy = (ct.c_double * 2)()
        err = self.dll.hycb_pack(raw, layer, expert, MODES.index(mode),
                                 None if importance is None else importance.ctypes.data,
                                 price, buf, ct.byref(n), proxy)
        if err:
            raise ValueError(err.decode())
        return buf.raw[:n.value], list(proxy)

    def expand(self, data, layer, expert, down):
        arr = np.empty((DIM if down else 2*DIM, DIM), dtype=np.float32)
        if self.dll.hycb_expand(data, len(data), layer, expert, down, arr.ctypes.data):
            raise ValueError(f"invalid HYCB: {layer}/{expert}")
        return arr


def raw_expert(ckpt, layer, expert):
    parts = []
    for name, rows in (("gate_up", 3072), ("down", 1536)):
        for kind, dtype, cols, width in (("packed", "I32", 192, 4), ("scale", "BF16", 12, 2)):
            item = ckpt.entries[f"model.layers.{layer}.mlp.experts.{name}_proj_{kind}"]
            if item["shape"] != [512, rows, cols] or item["dtype"] != dtype:
                raise ValueError("expert axes")
            n = rows*cols*width
            with (ckpt.root / item["file"]).open("rb") as f:
                f.seek(item["offset"] + expert*n)
                b = f.read(n)
                if len(b) != n:
                    raise EOFError(item["file"])
                parts.append(b)
    return b"".join(parts)


def samples(trace, layer):
    prefix = f"L{layer}."
    if trace is None or prefix+"route_ids" not in trace:
        return {}
    ids, gains, x, gu, y = (trace[prefix+k] for k in
                            ("route_ids", "route_weights", "latent", "expert_gate_up", "expert_out"))
    if not all(np.isfinite(a).all() for a in (x, gains, gu, y)):
        raise ValueError("nonfinite training trace")
    result = {}
    for e in np.unique(ids):
        t, r = np.where(ids == e)
        result[int(e)] = tuple(a.astype(np.float64) for a in
                               (gains[t, r, None], x[t], gu[t, r], y[t, r]))
    return result


def activation(gu):
    gate, up = np.split(gu, 2, axis=1)
    g = np.minimum(gate, 10)
    u = np.clip(up, -10, 10)
    sigmoid = 1/(1+np.exp(np.minimum(-g, 700)))
    silu = g*sigmoid
    return (silu*u, sigmoid*(1+g*(1-sigmoid))*u*(gate <= 10),
            silu*(np.abs(up) <= 10))


def sensitivity(sample, down):
    gains, x, gu, _ = sample
    mid, dg, du = activation(gu)
    # Each paired row has distinct gate and up Jacobians. Down output rows
    # share the same activation statistic; weight it by squared combine gain.
    norm2 = np.square(down, dtype=np.float64).sum(axis=0)
    result = np.empty((3*DIM, DIM))
    for block, deriv in zip((result[:DIM], result[DIM:2*DIM]), (dg, du)):
        block[:] = ((gains*deriv)**2).T @ (x*x)
        block *= norm2[:, None]
    result[2*DIM:] = ((gains*mid)**2).sum(axis=0)
    return result


def fit(codec, raw, layer, expert, args, sample):
    d = None
    if sample is not None:
        identity, _ = codec.pack(raw, layer, expert, "identity")
        d = sensitivity(sample, codec.expand(identity, layer, expert, True))
    panel, proxy = codec.pack(raw, layer, expert, args.mode, d, args.price)
    report = dict(proxy=proxy, calibrated=sample is not None)
    if sample is not None:
        gains, x, _, y = sample
        gu = x @ codec.expand(panel, layer, expert, False).T
        candidate = activation(gu)[0] @ codec.expand(panel, layer, expert, True).T
        rel = np.linalg.norm(gains*(candidate-y)) / max(np.linalg.norm(gains*y), 1e-30)
        if not np.isfinite(rel):
            raise ValueError("bad replay")
        report["candidate_relative"] = float(rel)
        if args.mode == "calibrated" and rel > args.max_relative:
            panel = identity
            report["fallback"] = "expert replay"
    if args.mode == "example" and len(panel) != 2379008:
        raise ValueError("unexpected example footprint")
    report.update(counts=[struct.unpack_from("<H", panel, 64+i*32)[0] for i in range(6)],
                  bytes=len(panel), sha256=digest(panel))
    return panel, report


def placement(rank, gpu):
    if (rank.shape != (41, 512) or not np.all(np.sort(rank) == np.arange(512))
            or len(gpu) != 2 or min(gpu) < 0 or sum(gpu) >= 512):
        raise ValueError("expected frozen [41,512] permutations and two GPU quotas")
    return np.where(rank < gpu[0], 0, np.where(rank < sum(gpu), 1, -1))


def key(l, e):
    return f"{l:02d}-{e:03d}"


def pack(args):
    ckpt = Checkpoint(args.model)
    ranks = np.loadtxt(args.ranks, dtype=int)
    owner = placement(ranks, args.gpu)
    codec = Codec(args.lib)
    train = np.load(args.train, allow_pickle=False) if args.train else None
    if train is not None and (np.array_equal(train["ids"], IDS) or
                              json.loads(str(train["metadata"]))["profile"] != "f32"):
        raise ValueError("need independent F32 train trace")
    args.directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(mode=args.mode, ranks=ranks.tolist(), gpu=args.gpu,
                    checkpoint=ckpt.summary["manifest_sha256"], panels={})
    total = 0
    for l in range(1, 42):
        layer = samples(train, l)
        hot = hashlib.sha256()
        for e in range(512):
            raw = raw_expert(ckpt, l, e)
            if owner[l-1, e] >= 0:
                hot.update(raw)
                continue
            panel, report = fit(codec, raw, l, e, args, layer.get(e))
            path = args.directory / (key(l, e)+".hycb")
            path.write_bytes(panel)
            manifest["panels"][key(l, e)] = report
            total += len(panel)
        manifest.setdefault("hot_sha256", []).append(hot.hexdigest())
        print(json.dumps(dict(layer=l, bytes_so_far=total)), flush=True)
    # Publish only a complete pack. Never silently substitute W4 on a new route.
    (args.directory / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
    print(json.dumps(dict(bytes=total, ratio=len(manifest["panels"])*3649536/total)))


def metrics(a, b):
    if a.shape != (5, 120832) or b.shape != a.shape or not all(np.isfinite(x).all() for x in (a, b)):
        raise ValueError("bad full logit array")
    a, b = a.astype(np.float64), b.astype(np.float64)

    def nll(x):
        x = x[:-1]-x[:-1].max(1, keepdims=True)
        return np.log(np.exp(x).sum(1))-x[np.arange(4), IDS[1:]]

    changes = nll(b)-nll(a)
    delta = float(changes.mean())
    flips = int(np.count_nonzero(a.argmax(1) != b.argmax(1)))
    return dict(delta_nll_by_token=changes.tolist(), mean_delta_nll=delta,
                ppl_ratio=math.exp(delta) if delta < 709 else None,
                max_abs=float(np.max(np.abs(a-b))),
                relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-30)),
                top1_flips=flips, reject=bool(flips or delta > math.log(1.01)))


def evaluate(args):
    import torch
    import run
    from weights import Weights

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    run.memory_guard()
    with np.load(args.teacher, allow_pickle=False) as ref:
        run.verify("full", ref, json.loads(str(ref["metadata"])))
        teacher = ref["logits"]
    codec = Codec(args.lib)
    ckpt = Checkpoint(args.model)
    manifest_path = args.directory / "manifest.json"
    data = manifest_path.read_bytes()
    cfg = json.loads(data)
    owner = placement(np.asarray(cfg["ranks"]), cfg["gpu"])
    panels = cfg["panels"]
    if (cfg["checkpoint"] != ckpt.summary["manifest_sha256"] or
            set(panels) != {key(int(l)+1, int(e)) for l, e in zip(*np.where(owner == -1))}):
        raise ValueError("wrong checkpoint or incomplete cold map")
    stamp = args.directory / "identity.sha256"
    signature = digest(data + args.lib.read_bytes() + Path(__file__).read_bytes())
    identity = args.action == "identity"
    if identity:
        for name, info in panels.items():
            path = args.directory / (name+".hycb")
            if not (256 <= info["bytes"] <= MAX and path.stat().st_size == info["bytes"]):
                raise ValueError("missing or truncated cold panel: "+name)
    elif stamp.read_text() != signature:
        raise ValueError("run identity first")

    class Candidate(Weights):
        cached = None
        touches = 0

        def expert(self, name, e, x):
            l = int(name.split(".")[2])
            if owner[l-1, e] >= 0:
                return super().expert(name, e, x)
            k = key(l, e)
            if self.cached != k:
                if identity:
                    self.panel, _ = codec.pack(raw_expert(ckpt, l, e), l, e, "identity")
                else:
                    info = panels[k]
                    path = args.directory / (k+".hycb")
                    if path.stat().st_size != info["bytes"] or info["bytes"] > MAX:
                        raise ValueError(k)
                    self.panel = path.read_bytes()
                    if digest(self.panel) != info["sha256"]:
                        raise ValueError(k)
                self.cached = k
                self.touches += 1
            w = codec.expand(self.panel, l, e, name.endswith(".down_proj"))
            return torch.nn.functional.linear(x, torch.from_numpy(w))

    candidate = Candidate(ckpt)
    prompt = argparse.Namespace(text=None, ids=IDS, layers=42, trace_layers=[], draft_prev=None)
    out = {}
    with torch.inference_mode():
        run.run_text(prompt, candidate, out)
    b = out["logits"].contiguous().numpy()
    if not candidate.touches:
        raise ValueError("cold path not exercised")
    if identity:
        if digest(b.tobytes()) != GOLD["sha256"]["logits"]:
            raise ValueError("W4 identity logits mismatch")
        stamp.write_text(signature)
    result = metrics(teacher, b)
    print(json.dumps(dict(result, cold_experts=candidate.touches, identity=identity,
                          scope="reject-only", mode=cfg["mode"]), allow_nan=False))
    return int(result["reject"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("pack", "identity", "screen", "_candidate"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lib", type=Path, default=Path("build/hycb.so"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--ranks", type=Path)
    parser.add_argument("--gpu", nargs=2, type=int)
    parser.add_argument("--mode", choices=MODES, default="identity")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--price", type=float, default=0.)
    parser.add_argument("--max-relative", type=float, default=0.)
    args = parser.parse_args()
    if args.action == "pack":
        if not args.ranks or not args.gpu:
            parser.error("pack requires --ranks and --gpu")
        if args.mode == "calibrated" and not (args.train and 0 < args.price < math.inf
                                               and 0 < args.max_relative < math.inf):
            parser.error("calibrated requires --train, positive --price and --max-relative")
        pack(args)
    elif not args.teacher:
        parser.error("need --teacher full.npz")
    elif args.action == "screen":
        # The single child pays for imports, all I/O, the 42L pass and scoring.
        start = time.monotonic()
        command = [sys.executable, __file__, "_candidate", str(args.directory),
                   "--model", str(args.model), "--lib", str(args.lib), "--teacher", str(args.teacher)]
        try:
            result = subprocess.run(command, timeout=60)
            wall = time.monotonic()-start
            print(json.dumps(dict(screen_wall_s=wall, exit_code=result.returncode)), file=sys.stderr)
            return 124 if wall > 60 else result.returncode
        except subprocess.TimeoutExpired:
            print('{"status":"unverified","timeout_s":60}', file=sys.stderr)
            return 124
    else:
        return evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
