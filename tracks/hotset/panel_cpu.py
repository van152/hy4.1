"""CPU-only, not target throughput. Run from tracks/hotset with build/panel_cpu.

    mkdir -p build
    git show BASE_REV:engine/kernels/moe_avx2.cpp > build/before.cpp
    make panel-cpu BASE_CPP=build/before.cpp
    python panel_orders.py --out build/orders
    python panel_cpu.py gold FULL.npz EXTENDED.npz
    python panel_cpu.py bench standard --repeats 5
    python panel_cpu.py dfly
    python panel_cpu.py bench dfly --repeats 3

Each case runs one eight-position block at a time with the 41 layers' active
experts resident. Measurements are in [baseline, candidate] order. cpu_us is
time inside cpu_moe; cold_wall_us also includes masks, plans and counters.
Both are per K1 token or K8 round. cold_bytes is the total per trace pass.
DFly K1 only runs the anchor; other cases decode all eight positions.

The wire format per layer is two int32 (layer, rows), int32 [rows,16] sorted
IDs, float32 [rows,1536] inputs and float32 [rows,16] ID-aligned gains.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from analyze import BYTES, EXPERTS, LAYERS, TOP, read_trace
from domain_profiles import owner_a0
from profiles import BANK, NAMES

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path("build")
MODEL = Path("/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4")
NATIVE = [ROOT / "engine/target/build/safe", BUILD / "panel_cpu", MODEL]
POLICIES = ("global", "k1", "k8", "w8", "code", "k8-code", "w8-code")
RAW = ("code", "zh", "math", "en")
DIM = 1536


def record(layer, ids, x, gains):
    n = len(ids)
    if ids.shape != (n, TOP) or gains.shape != ids.shape or x.shape != (n, DIM):
        raise ValueError("bad record shape")
    if ids.min() < 0 or ids.max() >= EXPERTS or not (np.diff(ids, axis=1) > 0).all():
        raise ValueError("unsorted or repeated expert")
    if not np.isfinite(x).all() or not np.isfinite(gains).all():
        raise ValueError("nonfinite panel")
    return (struct.pack("<ii", layer, n) + ids.astype("<i4").tobytes() +
            x.astype("<f4").tobytes() + gains.astype("<f4").tobytes())


def dfly():
    import verify_block

    def capture(layer, trace, requests):
        def tail(key):
            x = trace[key].numpy().reshape(requests, -1, trace[key].shape[-1])
            return x[:, -8:].reshape(requests*8, -1)

        ids = tail("route_ids")
        perm = ids.argsort(axis=1)
        f.write(record(layer, np.take_along_axis(ids, perm, axis=1), tail("latent"),
                       np.take_along_axis(tail("route_weights"), perm, axis=1)))

    with (BUILD / "draft.part").open("wb") as f:
        verify_block.main(on_verify_layer=capture)
    (BUILD / "draft.part").replace(BUILD / "draft.bin")


def gold(full, extended):
    from collect import Checkpoint, LayerWeights, forward, memory_guard, text, torch
    sys.path.extend([str(ROOT / "bench"), str(ROOT / "engine/target")])
    from mixedbit_gate import cases
    from compare import metrics

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    ref, ext = np.load(full), np.load(extended)
    for key, digest in json.loads((ROOT / "oracle/golden.json").read_bytes())["full"]["sha256"].items():
        if sha256(ref[key].tobytes()).hexdigest() != digest:
            raise ValueError("not L0 full: " + key)
    if sha256(ext["logits"].tobytes()).hexdigest() != (
            "48e450c14636894e96ad117e9b8831bcb919fda0e5639c43cefdfc22b576c7b9"):
        raise ValueError("wrong extended logits")
    seq = ext["ids"].tolist() + [13, 15641, 198, 34, 13, 21960, 198, 35]
    if len(seq) != 21 or seq[:5] != ref["ids"].tolist():
        raise ValueError("wrong extended fixture")
    raw = cases(MODEL)
    rows = [torch.tensor(ids) for ids in (seq[:5], seq[:13], seq, *(raw[k][:24] for k in RAW))]

    # As in target, normalize selected router scores in expert-ID order.
    # All attention, shared projections, norms and head stay in L0.
    def moe(w, name, x, trace):
        scores = w.linear(name + "gate", x).sigmoid()
        ids = (scores + w(name + "gate.e_score_correction_bias")).topk(TOP).indices.sort(1).values
        gains = scores.gather(1, ids)
        gains = 3.998 * (gains / (gains.sum(1, True) + 1e-20))
        latent = w.linear(name + "routed_expert_down_proj", x)
        buf = record(int(name.split(".")[2]), ids.numpy(), latent.numpy(), gains.numpy())
        f.write(buf)
        proc.stdin.write(buf)
        proc.stdin.flush()
        data = bytearray(proc.stdout.read(latent.numel()*4))
        merged = torch.frombuffer(data, dtype=torch.float32).view_as(latent)
        routed = w.linear(name + "routed_expert_up_proj", merged)
        shared = text.dense(w, name + "shared_experts.", x)
        trace.update(expert_gate_up=None, expert_out=None, shared=None, routed=None, router=None)
        return w.norm(name + "combine_output_norm", routed + shared)

    with torch.inference_mode(), patch.object(text, "moe", moe):
        w = LayerWeights(Checkpoint(MODEL))
        states = [w.embed(r.tolist())[:, None].expand(-1, 4, -1).contiguous() for r in rows]
        with (BUILD / "real.part").open("wb") as f, subprocess.Popen(
                [*NATIVE, str(sum(map(len, rows)))], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            for layer in range(LAYERS+1):
                memory_guard()
                states, _ = forward(w, layer, states, rows)
            if proc.wait():
                raise RuntimeError("native shard equality failed")
        for i, fixture in enumerate((ref, ext, None)):
            h = text.hyper(w, "model.hc_head.hc_head_", states[i], {}, "head", head=True)
            logits = w.logits("lm_head", w.norm("model.norm", h)).numpy()
            if fixture is None:
                np.testing.assert_array_equal(logits[4:-1].argmax(1), seq[5:])
                continue
            start = 5 if i else 0
            result = metrics(logits[start:], fixture["logits"][start:], True)
            print(json.dumps(result))
            if result["max_abs"] > 2.5e-5 or result["top5_ordered"] != (8 if i else 5):
                raise ValueError("L0 parity failed")
    (BUILD / "real.part").replace(BUILD / "real.bin")


def select(case):
    if case == "dfly":
        _, blocks, _ = read_trace(BUILD / "verification.npz")
        expected = np.sort(np.concatenate([x for _, x in blocks]), axis=-1)
        path, n, take = BUILD / "draft.bin", 8*len(blocks), slice(None)
    else:
        # gold(): lengths 5, 13, 21 (five-token prompt + 16 greedy), then 4x24.
        first = 23 if case == "standard" else 39 + RAW.index(case)*24 + 16
        path, n = BUILD / "real.bin", 135
        take = slice(first, first + (16 if case == "standard" else 8))
    data, routes = bytearray(), []
    with path.open("rb") as f:
        for l in range(1, LAYERS+1):
            if struct.unpack("<ii", f.read(8)) != (l, n):
                raise ValueError("wrong layer or request count")
            ids = np.fromfile(f, "<i4", n*TOP).reshape(n, TOP)[take]
            x = np.fromfile(f, "<f4", n*DIM).reshape(n, DIM)[take]
            gains = np.fromfile(f, "<f4", n*TOP).reshape(n, TOP)[take]
            if case == "dfly":
                np.testing.assert_array_equal(ids, expected[:, l-1])
            data.extend(record(l, ids, x, gains))
            routes.append(ids + (l-1)*EXPERTS)
        if f.read(1):
            raise ValueError("trailing panel data")
    return data, np.stack(routes, axis=1)


def bench(case, repeats):
    if repeats < 1:
        raise ValueError("need at least one repetition")
    data, ids = select(case)
    serial = 1 if case == "dfly" else 8
    bank = np.fromfile(BANK, "<u2").reshape(len(NAMES), -1)
    files = [p if p in NAMES else BUILD / "orders" / (p + ".order") for p in POLICIES]
    args = [*NATIVE, str(len(ids)), str(repeats), str(serial), *files]
    raw = subprocess.check_output(args, input=data)
    samples = np.fromstring(raw, dtype=np.int64, sep=" ").reshape(-1, 16)
    blocks = len(ids)//8
    if samples.shape[0] != blocks*repeats*len(files)*2:
        raise ValueError("incomplete timing matrix")
    result = dict(case=case, sha256=sha256(data).hexdigest(), blocks=blocks,
                  versions=["baseline", "candidate"], policies={})
    for i, (name, path) in enumerate(zip(POLICIES, files)):
        order = bank[NAMES.index(name)] if name in NAMES else np.loadtxt(path, int)
        cold = (owner_a0(order, (1550, 4030)) < 0).ravel()
        result["policies"][name] = {}
        for k in (1, 8):
            calls = blocks * (serial if k == 1 else 1)
            selected = samples[(samples[:, 2] == i) & (samples[:, 3] == k)]
            cells = selected[:, 0]*repeats + selected[:, 1]
            matrix = selected[cells.argsort()].reshape(blocks, repeats, -1)
            np.testing.assert_array_equal(matrix[:, :, 0], np.arange(blocks)[:, None].repeat(repeats, 1))
            np.testing.assert_array_equal(matrix[:, :, 1], np.tile(np.arange(repeats), (blocks, 1)))
            # Independent counts from request-local IDs, not the C++ Plan.
            hist = np.zeros((blocks, 8), np.int64)
            for j, block in enumerate(np.split(ids, blocks)):
                if k == 1:
                    hist[j, 0] = cold[block[:serial]].sum()
                else:
                    m = np.bincount(block.ravel(), minlength=len(cold))[cold]
                    hist[j] = np.bincount(m, minlength=9)[1:]
            np.testing.assert_array_equal(matrix[:, :, 8:], hist[:, None, :].repeat(repeats, 1))
            if (matrix[:, :, 4:6] <= 0).any() or (matrix[:, :, 4:6] > matrix[:, :, 6:8]).any():
                raise ValueError("invalid nested timing")
            times = matrix[:, :, 4:8].sum(0).T / (1000*calls)
            cpu, wall = times[:2], times[2:]
            result["policies"][name][k] = dict(
                calls=calls, cold_bytes=int(hist.sum())*BYTES, m=hist.sum(0).tolist(),
                cpu_us=cpu.round(2).tolist(), cold_wall_us=wall.round(2).tolist(),
                median_cpu_us=np.median(cpu, axis=1).round(2).tolist(),
                median_cold_wall_us=np.median(wall, axis=1).round(2).tolist())
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    g = commands.add_parser("gold")
    g.add_argument("full")
    g.add_argument("extended")
    commands.add_parser("dfly")
    b = commands.add_parser("bench")
    b.add_argument("case", choices=("standard", "dfly", *RAW))
    b.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.command == "gold":
        gold(args.full, args.extended)
    elif args.command == "dfly":
        dfly()
    else:
        bench(args.case, args.repeats)
