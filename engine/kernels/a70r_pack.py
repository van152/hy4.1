"""Offline Wave 16 HYCB v1. No loader/production changes.

  python -m engine.kernels.a70r_pack plan
  python -m engine.kernels.a70r_pack banks CACHE --owner screen.i8 --topology A0
  python -m engine.kernels.a70r_pack pack OUT --owner OWNER.npy --topology B25 \
      --mode A70R --train TRACE1.npz TRACE2.npz ...
  python -m engine.kernels.a70r_pack identity OUT --owner OWNER.npy --topology B25 \
      --teacher full.npz --lib build/hycb.so
  taskset -c 0-3 python -m engine.kernels.a70r_pack screen OUT --owner OWNER.npy \
      --topology B25 --teacher full.npz --lib build/hycb.so --baseline fixed.json

OWNER is the actual int[41,512] map (-1 CPU; 0/1 GPU). Use independent
oracle/run.py F32 captures with --trace-layers 1 ... 41. 'plan' only
prices frozen L5 routing coverage, never uses it as activation importance.
Prepare the fixed control separately (pack --mode example without --train,
identity, screen without --baseline; save its stdout as fixed.json).
Run only in the approved idle no-swap scope on four verified physical cores
(example affinity only). See cold_mixedbit.py for the CPU-only library build.
"""

import argparse
import hashlib
import heapq
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from . import cold_mixedbit as cm
else:
    import cold_mixedbit as cm

N = cm.DIM
W4_BYTES = 3649536
IDENTITY = (0, 0, N, 0, 0, N)
EXAMPLE = (922, 461, 153, 921, 460, 155)
# E, S, M; within projection the banks are W2, W3, W4.
QUOTAS = {
    "A65": ((960, 384, 192, 0, 1152, 384), (1408, 128, 0, 512, 1024, 0), (1472, 64, 0, 1088, 448, 0)),
    "A70R": ((1152, 288, 96, 0, 1344, 192), (1440, 96, 0, 768, 768, 0), (1472, 64, 0, 1376, 160, 0)),
}


def quota(mode, layer, seen):
    if not 1 <= layer <= 41:
        raise ValueError("MoE layers are 1..41")
    if mode == "example":
        return EXAMPLE
    tier = 0 if layer <= 5 or layer >= 37 else 2 if 10 <= layer <= 32 else 1
    return QUOTAS[mode][tier] if seen else IDENTITY


def align(n, a=256):
    return (n + a - 1) // a * a


def panel_size(counts):
    if len(counts) != 6 or min(counts) < 0 or not sum(counts[:3]) == sum(counts[3:]) == N:
        raise ValueError("bad bank counts")
    size = 256
    for i, n in enumerate(counts):
        g, bits = 12 * n * (2 - i // 3), 2 + i % 3
        size += sum(align(s, 64) for s in (2 * n, 16 * bits * g, 2 * g, g if bits < 4 else 0))
    return size


def calibrated_banks(path, owner):
    """Header audit after native --check-cal (not a substitute for its CRCs)."""
    size = panel_size(EXAMPLE)
    stride = align(size, 4096)
    totals = np.zeros((41, 6), dtype=np.int64)
    histogram = {}
    with path.open("rb", buffering=0) as f:
        if f.seek(0, 2) != 41 * 512 * stride:
            raise ValueError("wrong calibrated extent")
        for l, e in zip(*np.where(owner == -1)):
            f.seek((int(l) * 512 + int(e)) * stride)
            data = f.read(256)
            if len(data) != 256 or struct.unpack_from("<4s4HI4HI", data) != (
                b"HYCB", 1, 64, l + 1, e, size, N, 128, 6, 0, 64
            ):
                raise ValueError("invalid HYCB header")
            counts = tuple(struct.unpack_from("<H", data, 64 + 32 * i)[0] for i in range(6))
            if panel_size(counts) != size:
                raise ValueError("wrong serialized quota")
            totals[l] += counts
            histogram[counts] = histogram.get(counts, 0) + 1
    n = int((owner == -1).sum())
    return dict(cold=n, owner_sha256=cm.digest(owner.tobytes()), panel_bytes=size,
                payload=n * size, w4_payload=n * W4_BYTES, by_layer=totals.tolist(),
                counts_and_frequency=[[*k, v] for k, v in sorted(histogram.items())])


def check_owner(owner, topology):
    if (
        owner.shape != (41, 512)
        or owner.dtype.kind != "i"
        or not np.isin(owner, (-1, 0, 1)).all()
        or not (owner == -1).any()
        or topology not in ("A0", "B25")
        or topology == "B25"
        and ((owner[:24] == 1).any() or (owner[24:] == 0).any())
    ):
        raise ValueError("invalid owner or topology")
    return owner.astype(np.int8)


def budget(owner, visits, mode="A70R"):
    if (
        visits.shape != (41, 512)
        or visits.dtype.kind not in "iu"
        or visits.min() < 0
        or owner.shape != visits.shape
        or not np.isin(owner, (-1, 0, 1)).all()
    ):
        raise ValueError("invalid training counts/placement")
    cold = owner == -1
    n = int(cold.sum())
    if not n:
        raise ValueError("no cold experts")
    encoded = arena = 0
    for i in range(41):
        for seen in (False, True):
            count = int((cold[i] & ((visits[i] > 0) == seen)).sum())
            size = panel_size(quota(mode, i + 1, seen))
            encoded += count * size
            arena += count * align(size)
    return {
        "cold": n,
        "unseen": int((cold & (visits == 0)).sum()),
        "encoded_bytes": encoded,
        "arena_bytes": arena,
        "w4_bytes": n * W4_BYTES,
        "ratio": n * W4_BYTES / arena,
        "meets_170": n * W4_BYTES * 10 >= 17 * arena,
    }


def l5_plans():
    sys.path.insert(0, str(cm.ORACLE.parent / "tracks" / "hotset"))
    import domain_profiles as dp

    train, _ = dp.dataset()
    scores, _ = dp.train_profiles(train)
    orders = {p: dp.independent_order(scores[p]) for p in ("global", "code")}
    for name, order in orders.items():
        raw = (dp.OUT / (name + ".order")).read_bytes()
        if raw.replace(b"\r\n", b"\n") != dp.render(order):
            raise ValueError("frozen order mismatch: " + name)
    for name, place, slots in (
        ("A0-L5", dp.owner_a0, (1066, 4141)),
        ("A0-4K", dp.owner_a0, (1225, 4090)),
        ("B25-128K", dp.owner_b25, (2597, 2226)),
    ):
        for profile in ("global", "code"):
            owner = place(orders[profile], slots)
            yield dict(
                layout=name + "-" + profile,
                slots=slots,
                **{mode: budget(owner, scores["global"], mode) for mode in QUOTAS},
            )


def _prefix_min(cost, k):
    """Minimum cost of k rows in every prefix, unselected rows are W4."""
    heap, total = [], 0.0
    result = np.full(len(cost) + 1, np.inf)
    if not k:
        return np.zeros_like(result)
    for i, x in enumerate(cost, 1):
        heapq.heappush(heap, -x)
        total += x
        if i > k:
            total += heapq.heappop(heap)
        if i >= k:
            result[i] = total
    return result


def allocate(error2, error3, counts, pairs):
    """Exact capacitated min-cost assignment, not two greedy top-k's.

    2->3 costs 16 B/group, 3->4 costs 15 (zero point disappears).
    For fixed quotas, aligned size is independent of IDs. By exchange,
    every W2 row precedes every W3 row in increasing upgrade benefit/byte
    order; W4 exceptions may lie on either side. Scan all cuts in O(n log n).
    """
    a, b = (np.asarray(x, dtype=np.float64) for x in (error2, error3))
    n2, n3, n4 = counts
    if (
        a.shape != (sum(counts),)
        or b.shape != a.shape
        or min(counts) < 0
        or not np.isfinite([a, b]).all()
        or min(a.min(), b.min()) < 0
    ):
        raise ValueError("invalid sensitivity")
    groups = 12 * (2 if pairs else 1)
    order = np.argsort((a - b) / (16 * groups), kind="stable")
    cut = n2
    if n4:
        left = _prefix_min(a[order], n2)
        right = _prefix_min(b[order[::-1]], n3)[::-1]
        cut = int(np.argmin(left + right))
    low, mid = order[:cut], order[cut:]
    widths = np.full(len(a), 4, dtype=np.uint8)
    widths[low[np.argsort(a[low], kind="stable")[:n2]]] = 2
    widths[mid[np.argsort(b[mid], kind="stable")[:n3]]] = 3
    return widths


def _float(scales):
    return (scales.astype("<u4") << 16).view("<f4")


def _raw(raw):
    if len(raw) != W4_BYTES:
        raise ValueError("wrong W4 length")
    code, scale = [], []
    pos = 0
    for rows in (2 * N, N):
        code.append(np.frombuffer(raw, "u1", rows * 768, pos).reshape(-1, 64))
        pos += rows * 768
        scale.append(np.frombuffer(raw, "<u2", rows * 12, pos))
        pos += rows * 24
    scale = np.concatenate(scale)
    if not np.isfinite(_float(scale)).all():
        raise ValueError("nonfinite W4")
    return np.concatenate(code), scale


def _nibbles(code):
    return np.stack((code & 15, code >> 4), axis=-1).reshape(-1, 128)


def _fit_tile(code, scale, importance, bits):
    """Vectorized cold_mixedbit.pack.cc grid, RN-even before adding z."""
    x = _nibbles(code)
    n = len(x)
    s4 = _float(scale).astype(np.float64)
    zero = (s4 == 0) | (x == 8).all(axis=1)
    bins = x + 16 * np.arange(n, dtype=np.int32)[:, None]
    hist = np.bincount(bins.ravel(), weights=importance.ravel(), minlength=n * 16).reshape(n, 16)
    w = s4[:, None] * (np.arange(16) - 8)
    best = np.full(n, np.inf)
    sc = np.zeros(n, "<u2")
    zp = np.zeros(n, "u1")
    # Ascending scale, then z: keep the first tie.
    for ratio in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0):
        u = (abs(s4) * ratio).astype("<f4").view("<u4")
        candidate = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
        ok = (candidate >= 0x80) & (candidate < 0x7F80)
        s = np.where(ok, _float(candidate), 1.0).astype(np.float64)[:, None]
        q = np.rint(w / s)
        for z in range(1 << bits):
            diff = (np.clip(q + z, 0, (1 << bits) - 1) - z) * s - w
            cost = np.einsum("ij,ij->i", hist, diff * diff)
            take = ok & (cost < best)
            best[take], sc[take], zp[take] = cost[take], candidate[take], z
    best[zero], sc[zero], zp[zero] = 0.0, 0, 1 << (bits - 1)
    if not np.isfinite(best).all():
        raise ValueError("unrepresentable group")
    q = np.rint(w / np.where(zero, 1.0, _float(sc))[:, None])
    table = np.clip(q + zp[:, None], 0, (1 << bits) - 1).astype("u1")
    codes = np.take_along_axis(table, x, axis=1).reshape(n, 16, 8)
    words = np.sum(codes.astype("<u4") << (bits * np.arange(8, dtype="<u4")), axis=2, dtype="<u4")
    packed = words.view("u1").reshape(n, 16, 4)[:, :, :bits].copy()
    return packed, sc, zp, best


def _fit(code, scale, importance, bits):
    # Repeated sweeps over 55,296 groups would stream the full histogram
    # through memory 132 times. Keep a tile hot and retain only its winners.
    weights = importance.reshape(-1, 128)
    tiles = []
    for start in range(0, len(code), 2048):
        sl = slice(start, start + 2048)
        tiles.append(_fit_tile(code[sl], scale[sl], weights[sl], bits))
    packed, sc, zp, error = (np.concatenate(items) for items in zip(*tiles))
    return packed, sc, zp, error.reshape(3, N, 12).sum(axis=2)


def _encode(layer, expert, widths, streams, counts):
    buf = bytearray(256)
    for i, count in enumerate(counts):
        d, bits = i // 3, 2 + i % 3
        ids = np.flatnonzero(widths[d] == bits).astype("<u2")
        if len(ids) != count:
            raise ValueError("quota mismatch")
        rows = ids + 2 * N if d else np.stack((ids, ids + N), axis=1).ravel()
        fields = [ids] + [s.reshape(3 * N, -1)[rows] for s in streams.get(bits, ())]
        offsets = []
        for field in fields:
            offsets.append(len(buf) if count else 0)
            buf.extend(field.tobytes())
            buf.extend(bytes(-len(buf) % 64))
        struct.pack_into("<HBB" + "I" * len(offsets), buf, 64 + 32 * i, count, bits, d, *offsets)
    if len(buf) != panel_size(counts):
        raise ValueError("incorrect HYCB length")
    struct.pack_into("<4s4HI4HI", buf, 0, b"HYCB", 1, 64, layer, expert, len(buf), N, 128, 6, 0, 64)
    return bytes(buf)


def pack_panel(raw, layer, expert, mode, sample=None):
    """A missing calibration always emits an original-nibble W4 identity."""
    if mode not in QUOTAS or not 0 <= expert < 512:
        raise ValueError("bad adaptive mode or expert")
    counts = quota(mode, layer, sample is not None)
    code, scale = _raw(raw)
    streams = {4: (code, scale)}
    widths = np.full((2, N), 4, dtype=np.uint8)
    proxy = [0.0, 0.0]
    if sample is not None:
        down = (_nibbles(code[24 * N :]).astype(np.float32) - 8) * _float(scale[24 * N :])[:, None]
        importance = cm.sensitivity(sample, down.reshape(N, N))
        if not np.isfinite(importance).all() or not np.any(importance):
            raise ValueError("degenerate calibration")
        errors = []
        for bits in (2, 3):
            packed, sc, zp, err = _fit(code, scale, importance, bits)
            streams[bits] = packed, sc, zp
            errors.append((err[0] + err[1], err[2]))
        for d in (0, 1):
            a, b = errors[0][d], errors[1][d]
            widths[d] = allocate(a, b, counts[3 * d : 3 * d + 3], pairs=not d)
            proxy[d] = float(a[widths[d] == 2].sum() + b[widths[d] == 3].sum())
    return _encode(layer, expert, widths, streams, counts), proxy


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _load(raw):
    data = json.loads(raw, object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    return data


def training(paths, layer, checkpoint):
    samples = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as trace:
            meta = _load(str(trace["metadata"]))
            ids = trace["ids"]
            if (
                ids.ndim != 1
                or not len(ids)
                or np.array_equal(ids, cm.IDS)
                or meta["profile"] != "f32"
                or meta["layers"] != 42
                or meta["ids"] != ids.tolist()
                or meta["manifest_sha256"] != checkpoint
            ):
                raise ValueError("need independent 42L F32 trace")
            prefix = f"L{layer}."
            routes = trace[prefix + "route_ids"]
            if (
                routes.shape != (len(ids), 16)
                or routes.dtype.kind not in "iu"
                or routes.min() < 0
                or routes.max() >= 512
                or (np.diff(np.sort(routes, axis=1), axis=1) == 0).any()
            ):
                raise ValueError("invalid training routes")
            for e, sample in cm.samples(trace, layer).items():
                if [a.shape[1:] for a in sample] != [(1,), (N,), (2 * N,), (N,)]:
                    raise ValueError("bad activation trace")
                samples.setdefault(e, []).append(sample)
    return {e: tuple(np.concatenate(arrays) for arrays in zip(*rows)) for e, rows in samples.items()}


def pack(args, ckpt, owner):
    checkpoint = ckpt.summary["manifest_sha256"]
    codec = cm.Codec(args.lib) if args.mode == "example" else None
    cfg = {
        "abi": "HYCB-v1",
        "mode": args.mode,
        "checkpoint": checkpoint,
        "topology": args.topology,
        "owner": owner.tolist(),
        "owner_sha256": cm.digest(owner.tobytes()),
        "training": [_sha(p) for p in args.train],
        "panels": {},
        "hot_sha256": [],
    }
    if len(set(cfg["training"])) != len(args.train):
        raise ValueError("duplicate calibration")
    args.directory.mkdir(parents=True, exist_ok=False)
    visits = np.zeros(owner.shape, dtype=np.int64)
    with (args.directory / "cold.bin").open("xb") as slab:
        for layer in range(1, 42):
            samples = training(args.train, layer, checkpoint)
            hot = hashlib.sha256()
            for e in range(512):
                raw = cm.raw_expert(ckpt, layer, e)
                if owner[layer - 1, e] >= 0:
                    hot.update(raw)
                    continue
                sample = samples.get(e)
                count = len(sample[0]) if sample is not None else 0
                visits[layer - 1, e] = count
                if codec:
                    panel, proxy = codec.pack(raw, layer, e, "example")
                else:
                    panel, proxy = pack_panel(raw, layer, e, args.mode, sample)
                size = len(panel)
                if size != panel_size(quota(args.mode, layer, count)):
                    raise ValueError("bad footprint")
                cfg["panels"][cm.key(layer, e)] = {
                    "offset": slab.tell(),
                    "length": size,
                    "sha256": cm.digest(panel),
                    "train_count": count,
                    "proxy": proxy,
                }
                slab.write(panel)
                slab.write(bytes(-size % 256))
            cfg["hot_sha256"].append(hot.hexdigest())
            print(f"layer {layer} packed: {slab.tell()} B", file=sys.stderr, flush=True)
        cfg["budget"] = budget(owner, visits, args.mode)
        if slab.tell() != cfg["budget"]["arena_bytes"]:
            raise ValueError("slab size mismatch")
    # Only publish a complete pack. No full W4 shadow slab.
    (args.directory / "manifest.json").write_text(json.dumps(cfg, allow_nan=False), encoding="utf-8")
    return cfg["budget"]


def read_panel(file, info, layer, expert, counts):
    file.seek(info["offset"])
    data = file.read(info["length"])
    if (
        len(data) != panel_size(counts)
        or cm.digest(data) != info["sha256"]
        or struct.unpack_from("<4s4HI4HI", data)
        != (b"HYCB", 1, 64, layer, expert, len(data), N, 128, 6, 0, 64)
        or tuple(struct.unpack_from("<H", data, 64 + 32 * i)[0] for i in range(6)) != counts
    ):
        raise ValueError(f"bad panel: {layer}/{expert}")
    return data


def preflight(cfg, owner, slab, checkpoint, topology, *, audit=None):
    """Audit all streams once at identity; recheck exact ranges before each screen."""
    mode = cfg["mode"]
    if (
        cfg["abi"] != "HYCB-v1"
        or cfg["checkpoint"] != checkpoint
        or cfg["topology"] != topology
        or cfg["owner"] != owner.tolist()
        or cfg["owner_sha256"] != cm.digest(owner.tobytes())
        or mode not in (*QUOTAS, "example")
        or len(cfg["hot_sha256"]) != 41
        or bool(cfg["training"]) != (mode != "example")
    ):
        raise ValueError("invalid manifest binding")
    visits = np.zeros(owner.shape, dtype=np.int64)
    pos = n = 0
    for layer in range(1, 42):
        hot = hashlib.sha256()
        for e in range(512):
            if owner[layer - 1, e] >= 0:
                if audit:
                    hot.update(cm.raw_expert(audit[0], layer, e))
                continue
            info = cfg["panels"][cm.key(layer, e)]
            count = info["train_count"]
            counts = quota(mode, layer, count)
            size = panel_size(counts)
            if (
                type(count) is not int
                or count < 0
                or type(info["offset"]) is not int
                or type(info["length"]) is not int
                or info["offset"] != pos
                or info["length"] != size
            ):
                raise ValueError("invalid cold directory")
            visits[layer - 1, e] = count
            if audit:
                ckpt, codec = audit
                data = read_panel(slab, info, layer, e, counts)
                # Native decoder validates both banks, all IDs and padding.
                codec.expand(data, layer, e, True)
                if counts == IDENTITY:
                    raw = cm.raw_expert(ckpt, layer, e)
                    if data != codec.pack(raw, layer, e, "identity")[0]:
                        raise ValueError("unseen expert is not original W4")
            pos += align(size)
            n += 1
        if audit and hot.hexdigest() != cfg["hot_sha256"][layer - 1]:
            raise ValueError("hot payload changed")
    if len(cfg["panels"]) != n or slab.seek(0, 2) != pos or cfg["budget"] != budget(owner, visits, mode):
        raise ValueError("cold map, extent or budget mismatch")


def forward(ckpt, codec, owner, cfg, slab, identity):
    import run
    import torch
    from weights import Weights

    class Candidate(Weights):
        cached = None
        touches = 0
        adaptive = 0

        def expert(self, name, e, x):
            layer = int(name.split(".")[2])
            if owner[layer - 1, e] >= 0:
                return super().expert(name, e, x)
            k = cm.key(layer, e)
            if self.cached != k:
                if identity:
                    raw = cm.raw_expert(ckpt, layer, e)
                    self.panel = codec.pack(raw, layer, e, "identity")[0]
                else:
                    info = cfg["panels"][k]
                    counts = quota(cfg["mode"], layer, info["train_count"])
                    self.panel = read_panel(slab, info, layer, e, counts)
                    self.adaptive += int(counts != IDENTITY)
                self.cached = k
                self.touches += 1
            w = codec.expand(self.panel, layer, e, name.endswith(".down_proj"))
            return torch.nn.functional.linear(x, torch.from_numpy(w))

    candidate = Candidate(ckpt)
    prompt = argparse.Namespace(text=None, ids=cm.IDS, layers=42, trace_layers=[], draft_prev=None)
    out = {}
    with torch.inference_mode():
        run.run_text(prompt, candidate, out)
    if not candidate.touches or not identity and not candidate.adaptive:
        raise ValueError("cold candidate not exercised")
    return out["logits"].contiguous().numpy(), candidate.touches, candidate.adaptive


def evaluate(args, ckpt, owner):
    import run
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    run.memory_guard()
    with np.load(args.teacher, allow_pickle=False) as ref:
        run.verify("full", ref, _load(str(ref["metadata"])))
        teacher = ref["logits"]
        if not np.array_equal(ref["ids"], cm.IDS) or teacher.dtype != np.float32:
            raise ValueError("wrong L0 teacher")
    codec = cm.Codec(args.lib)
    manifest = (args.directory / "manifest.json").read_bytes()
    cfg = _load(manifest)
    identity = args.action == "identity"
    stamp = args.directory / "identity.sha256"
    binding = {
        "checkpoint": ckpt.summary["manifest_sha256"],
        "topology": args.topology,
        "hot_sha256": cm.digest(json.dumps(cfg["hot_sha256"]).encode()),
        "owner_sha256": cm.digest(owner.tobytes()),
        "lib_sha256": _sha(args.lib),
        "teacher_sha256": cm.digest(teacher.tobytes()),
        "ids": cm.IDS,
    }
    with (args.directory / "cold.bin").open("rb") as slab:
        stat = os.fstat(slab.fileno())
        signature = cm.digest(
            manifest
            + json.dumps(binding, sort_keys=True).encode()
            + str((stat.st_size, stat.st_mtime_ns, stat.st_ino)).encode()
            + Path(__file__).read_bytes()
            + Path(cm.__file__).read_bytes()
        )
        if not identity:
            if stamp.read_text() != signature:
                raise ValueError("missing or stale W4 identity")
            if cfg["mode"] != "example":
                if not args.baseline:
                    raise ValueError("need same-owner fixed control")
                fixed = _load(args.baseline.read_bytes())
                verify_result(fixed, 0)
                if (
                    any(fixed[k] != v for k, v in binding.items())
                    or fixed["mode"] != "example"
                    or fixed["status"] != "NOT_REJECTED"
                    or not 0 < fixed["wall_s"] <= 60
                ):
                    raise ValueError("invalid fixed control")
        preflight(
            cfg, owner, slab, binding["checkpoint"], args.topology, audit=(ckpt, codec) if identity else None
        )
        logits, touches, mixed = forward(ckpt, codec, owner, cfg, slab, identity)
    result = cm.metrics(teacher, logits)
    if identity:
        if cm.digest(logits.tobytes()) != cm.GOLD["sha256"]["logits"]:
            raise ValueError("identity mismatch")
        stamp.write_text(signature)
    return dict(
        binding,
        **result,
        scope="reject-only",
        mode=cfg["mode"],
        identity=identity,
        identity_sha256=signature,
        cold_touches=touches,
        mixed_touches=mixed,
        logits=int(logits.size),
        budget=cfg["budget"],
    )


def verify_result(result, code):
    delta = result["delta_nll_by_token"]
    if (
        len(delta) != 4
        or not all(math.isfinite(x) for x in delta)
        or not math.isclose(sum(delta) / 4, result["mean_delta_nll"], abs_tol=1e-12)
    ):
        raise ValueError("invalid per-token loss")
    reject = result["top1_flips"] != 0 or result["mean_delta_nll"] > math.log(1.01)
    if (
        result["identity"] is not False
        or result["reject"] is not reject
        or code != int(reject)
        or not 0 < result["mixed_touches"] <= result["cold_touches"]
        or result["logits"] != 604160
        or result["ids"] != cm.IDS
        or result["scope"] != "reject-only"
        or len(result["identity_sha256"]) != 64
    ):
        raise ValueError("incomplete screen")
    return reject


def screen(argv):
    """One child pays for imports, checks, I/O and forward. Never leak early PASS."""
    if os.name != "posix" or len(os.sched_getaffinity(0)) != 4:
        raise ValueError("run on four verified physical CPU cores with taskset")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="4",
        OMP_DYNAMIC="FALSE",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        ROCR_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
    )
    start = time.monotonic()
    p = subprocess.Popen(
        [sys.executable, "-B", __file__, "_candidate", *argv],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    try:
        output, _ = p.communicate(timeout=max(0.0, 58 - (time.monotonic() - start)))
    except subprocess.TimeoutExpired:
        for sig, deadline in ((signal.SIGTERM, 59.8), (signal.SIGKILL, 60.0)):
            try:
                os.killpg(p.pid, sig)
                p.communicate(timeout=max(0.0, deadline - (time.monotonic() - start)))
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        return 124, {"status": "UNVERIFIED", "reason": "deadline", "exit_code": p.poll()}
    try:
        os.killpg(p.pid, 0)
    except ProcessLookupError:
        pass
    else:
        os.killpg(p.pid, signal.SIGKILL)
        return 124, {"status": "UNVERIFIED", "reason": "not drained"}
    if p.returncode not in (0, 1):
        return 2, {"status": "BLOCKED", "exit_code": p.returncode}
    result = _load(output)
    wall = time.monotonic() - start
    if wall > 58:
        return 124, {"status": "UNVERIFIED", "reason": "deadline"}
    reject = verify_result(result, p.returncode)
    return p.returncode, dict(result, status="REJECT" if reject else "NOT_REJECTED", wall_s=wall)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("plan", "banks", "pack", "identity", "screen", "_candidate"))
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--owner", type=Path)
    parser.add_argument("--topology", choices=("A0", "B25"))
    parser.add_argument("--mode", choices=(*QUOTAS, "example"), default="A70R")
    parser.add_argument("--train", type=Path, nargs="+", default=[])
    parser.add_argument("--model", type=Path, default=cm.DEFAULT_MODEL)
    parser.add_argument("--lib", type=Path, default=Path("build/hycb.so"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--baseline", type=Path)
    a = parser.parse_args(argv)
    rc = 0
    try:
        if a.action == "plan":
            result = {"scope": "L5 train exposure only", "layouts": list(l5_plans())}
        elif not (a.directory and a.owner and a.topology):
            raise ValueError("need directory, --owner and --topology")
        elif a.action == "banks":
            owner = np.fromfile(a.owner, dtype=np.int8).reshape(41, 512)
            result = calibrated_banks(a.directory, check_owner(owner, a.topology))
        elif a.action != "pack" and not a.teacher:
            raise ValueError("need --teacher full.npz")
        elif a.action == "screen":
            if argv[0] != "screen":
                raise ValueError("put screen first")
            rc, result = screen(argv[1:])
        else:
            owner = check_owner(np.load(a.owner, allow_pickle=False), a.topology)
            ckpt = cm.Checkpoint(a.model)
            if a.action == "pack":
                if bool(a.train) != (a.mode != "example"):
                    raise ValueError("only adaptive modes require --train")
                result = pack(a, ckpt, owner)
            else:
                result = evaluate(a, ckpt, owner)
                rc = int(result["reject"])
        print(json.dumps(result, allow_nan=False))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
        MemoryError,
        AttributeError,
        ArithmeticError,
        EOFError,
    ) as exc:
        print(json.dumps({"status": "BLOCKED", "reason": str(exc)}))
        return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
