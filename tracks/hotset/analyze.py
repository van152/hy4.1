"""Offline profile: make metrics [VERIFY=verification.npz] [LOGS='build/*.log'].

With NumPy and a C++17 compiler this uses the shipped routes.npz, or a new
build/trace.npz if present. Output in build/: stats.json, report.json, sim.tsv
and one ASCII layout per policy (41 lines: n0 n1 gpu0_ids... gpu1_ids...).
--slots N0 N1 writes only hot.txt and block8.txt at those total GPU budgets;
use a separate --out directory, not the fixed-capacity L5 replay directory.

For GPU replay on oak-direct, first run collect.py with L0 CPU Python, then
make && make metrics PYTHON=$P. Example: bash run.sh 21 2 1 prefix hot probation
(start layer, layer count, K, policies); redirect stdout to a .log, and pass
the file(s) to report.py. Only aggregate disjoint layer ranges per policy/K.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

LAYERS, EXPERTS, TOP = 41, 512, 16
BYTES = 3649536
GPU0, GPU1 = 26, 101
SLOTS = (LAYERS*GPU0, LAYERS*GPU1)


def default_trace():
    full = Path("build/trace.npz")
    return full if full.is_file() else Path(__file__).with_name("routes.npz")


def read_trace(path):
    with np.load(path, allow_pickle=False) as z:
        ids, labels, lengths, train = (z[k] for k in ("routes", "labels", "lengths", "train"))
        meta = json.loads(str(z["metadata"]))
    if (ids.shape != (sum(lengths), LAYERS, TOP) or ids.dtype != np.uint16
            or labels.shape != lengths.shape or train.shape != lengths.shape
            or train.dtype != bool or lengths.min() < 8 or ids.max() >= EXPERTS
            or not np.all(np.diff(np.sort(ids, axis=2), axis=2))
            or sha256(ids.tobytes()).hexdigest() != meta["route_sha256"]):
        raise ValueError("invalid routes or split")
    rows = np.split(ids, np.cumsum(lengths)[:-1])
    return [(str(label), row) for label, row, tr in zip(labels, rows, train) if tr], [
        (str(label), row) for label, row, tr in zip(labels, rows, train) if not tr], meta


def indicators(ids):
    x = np.zeros((len(ids), LAYERS, EXPERTS), bool)
    np.put_along_axis(x, ids, True, axis=2)
    return x


def windows(requests):
    """Count inclusion once per expert per within-request sliding window."""
    counts = np.zeros((8, LAYERS, EXPERTS), np.int64)
    pairs = np.zeros((7, LAYERS), np.int64)
    n = np.zeros(8, np.int64)
    for _, ids in requests:
        x = indicators(ids)
        union = x.copy()
        for lag in range(8):
            if lag:
                pairs[lag-1] += (x[:-lag] & x[lag:]).sum(axis=(0, 2))
                union = union[:-1]
                union |= x[lag:]
            counts[lag] += union.sum(axis=0)
            n[lag] += len(union)
    return counts, n, pairs / n[1:, None]


def transitions(requests):
    """Most frequent *different* expert at t -> expert at t+1, and count."""
    result = []
    for l in range(LAYERS):
        bins = np.zeros(EXPERTS**2, np.int64)
        for _, ids in requests:
            a = ids[:, l].astype(np.int32)
            keys = a[:-1, :, None] * EXPERTS + a[1:, None, :]
            bins += np.bincount(keys.ravel(), minlength=len(bins))
        np.fill_diagonal(bins.reshape(EXPERTS, EXPERTS), 0)
        i = int(bins.argmax())
        result.append([i // EXPERTS, i % EXPERTS, int(bins[i])])
    return result


def distribution(counts):
    # Descriptive fit only: slope and R² on ranks 1..128, not a power-law test.
    p = np.sort(counts, axis=1)[:, ::-1] / counts.sum(axis=1, keepdims=True)
    entropy = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
    x = np.log(np.arange(1, 129))
    y = np.log(p[:, :128])
    slope, intercept = np.polyfit(x, y.T, 1)
    residual = y - slope[:, None]*x - intercept[:, None]
    r2 = 1 - (residual**2).sum(1) / ((y-y.mean(1, keepdims=True))**2).sum(1)
    return np.column_stack([entropy, -slope, r2, p[:, :16].sum(1), p[:, :127].sum(1)])


def place(counts, fixed=False, g0=GPU0, g1=GPU1, *, slots=None):
    """Choose residency by marginal cold panels saved. Then balance GPU load."""
    rank = np.argsort(-counts, axis=1, kind="stable")
    heat = np.take_along_axis(counts, rank, 1)
    if fixed:
        if slots is not None:
            raise ValueError("fixed layout requires per-layer quotas")
        return [list(map(int, row[:g0+g1])) for row in rank], [g0]*LAYERS
    if slots is None:
        slots = (g0*LAYERS, g1*LAYERS)
    # Equal costs. At the global cutoff prefer smaller within-layer rank.
    order = np.argsort(-heat.T.ravel(), kind="stable")[:sum(slots)]
    sizes = np.bincount(order % LAYERS, minlength=LAYERS)
    # L2 measured 114.84 / 147.18 us per 16 W4-F32 experts. Give next
    # GPU0 slot to the most GPU1-heavy layer; take its hottest remaining ID.
    remaining = (heat * (np.arange(EXPERTS) < sizes[:, None])).sum(1)
    imbalance = remaining * 147.18
    cut = np.zeros(LAYERS, int)
    for _ in range(slots[0]):
        l = np.where(cut < sizes, imbalance, -np.inf).argmax()
        imbalance[l] -= heat[l, cut[l]] * (114.84 + 147.18)
        cut[l] += 1
    return [list(map(int, a[:n])) for a, n in zip(rank, sizes)], cut.tolist()


def marginal_order(counts):
    """Flatten layer/ID, not layer/rank. Ties: rank, layer; within layer: ID."""
    ids = np.argsort(-counts, axis=1, kind="stable")
    heat = np.take_along_axis(counts, ids, axis=1)
    order = np.argsort(-heat.T.ravel(), kind="stable")
    layer = order % LAYERS
    return layer * EXPERTS + ids[layer, order // LAYERS]


def layouts(train):
    counts, _, _ = windows(train)
    return {
        "prefix": ([list(range(GPU0+GPU1)) for _ in range(LAYERS)], [GPU0]*LAYERS),
        "flat": place(counts[0], fixed=True),
        "hot": place(counts[0]),
        "block8": place(counts[7]),
    }


def save_layout(out, name, placement, slots=SLOTS):
    ids, cut = placement
    owners = np.full((LAYERS, EXPERTS), 2, np.int8)
    with (out / (name + ".txt")).open("w") as f:
        for l, (a, n) in enumerate(zip(ids, cut, strict=True)):
            owners[l, a[:n]] = 0
            owners[l, a[n:]] = 1
            print(n, len(a)-n, *a, file=f)
    if not np.array_equal(np.bincount(owners.ravel(), minlength=3)[:2], slots):
        raise ValueError("placement capacity")
    return owners


def summary(requests, owners, detailed=False):
    c, n, pairs = windows(requests)
    stats = distribution(c[0])
    u = c.sum(2) / n[:, None]
    cold = {name: (c * (owner == 2)).sum(axis=(1, 2)) for name, owner in owners.items()}
    rate = {name: round(1 - int(arr[0]) / int(c[0].sum()), 6) for name, arr in cold.items()}
    data = dict(requests=len(requests), windows=n.tolist(), mean_dist=stats.mean(0).round(5).tolist(),
                intersection_lag1_7=pairs.mean(1).round(4).tolist(),
                U=u.mean(1).round(4).tolist(), hit=rate)
    if detailed:
        data.update(layer_dist=stats.round(5).tolist(), next_pair=transitions(requests),
                    layer_U=u.T.round(4).tolist(), layer_lag1=pairs[0].round(4).tolist(),
                    cold_windows={name: a.tolist() for name, a in cold.items()},
                    U_total=c.sum((1, 2)).tolist(),
                    cold_U={name: (a / n / LAYERS).round(4).tolist() for name, a in cold.items()})
    return data


def verification(path, owners, test, meta):
    train, blocks, info = read_trace(path)
    if (train or [d for d, _ in blocks] != [d for d, _ in test]
            or info["corpus_sha256"] != meta["corpus_sha256"]):
        raise ValueError("wrong verifier sample")
    u = np.zeros((8, LAYERS, EXPERTS), np.int64)
    for _, block in blocks:
        if len(block) != 8:
            raise ValueError("expected anchor + 7")
        u += np.logical_or.accumulate(indicators(block), axis=0)
    return dict(meta=info, blocks=len(blocks), U_total=u.sum((1, 2)).tolist(),
                U=(u.sum(2).mean(1)/len(blocks)).round(4).tolist(),
                cold_total={name: (u * (owner == 2)).sum((1, 2)).tolist()
                            for name, owner in owners.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, nargs="?", default=default_trace())
    p.add_argument("--out", type=Path, default=Path("build"))
    p.add_argument("--verification", type=Path, help="optional verify_block.py result")
    p.add_argument("--slots", nargs=2, type=int, metavar=("GPU0", "GPU1"),
                   help="export train-only maps for target; total slots, not per layer")
    p.add_argument("--order", choices=("k1", "k8"), help="export a train-only order for live VRAM planning")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train, test, meta = read_trace(args.trace)
    if args.order:
        if args.slots or args.verification:
            p.error("--order takes no fixed budget or verification trace")
        counts, _, _ = windows(train)
        np.savetxt(out / (args.order + ".order"),
                   marginal_order(counts[0 if args.order == "k1" else 7]), fmt="%d")
        return
    if args.slots is not None:
        if min(args.slots) < 0 or sum(args.slots) > LAYERS*EXPERTS:
            p.error("invalid slot budget")
        counts, _, _ = windows(train)
        for name, k in (("hot", 1), ("block8", 8)):
            placement = place(counts[k-1], slots=args.slots)
            save_layout(out, name, placement, args.slots)
        return
    owners = {name: save_layout(out, name, placement) for name, placement in layouts(train).items()}
    with (out / "test.txt").open("w") as f:
        for label, ids in test:
            print(label, len(ids), file=f)
            np.savetxt(f, ids.reshape(-1, TOP), fmt="%d")
    data = dict(meta=meta, profile=summary(train, owners), test=summary(test, owners, True),
                metrics=["entropy_bits", "zipf_alpha_1_128", "R2", "top16_mass", "top127_mass"],
                by_domain={d: summary([r for r in test if r[0] == d], owners)
                           for d in sorted({r[0] for r in test})},
                slots={name: np.stack([(v == g).sum(1) for g in (0, 1)], 1).tolist()
                       for name, v in owners.items()})
    if args.verification:
        data["verification"] = verification(args.verification, owners, test, meta)
    (out / "stats.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in data["test"].items() if not k.startswith("layer")
                      and k != "next_pair"}, indent=2))
    print("hot slots per layer (0,1)", data["slots"]["hot"])


if __name__ == "__main__":
    main()
