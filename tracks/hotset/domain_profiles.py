"""Reproduce Wave 14's training-only L5 expert orders and held-out accounting.

The order ABI is ASCII integers (layer - 1)*512 + expert, not a fixed owner map.
Nothing here imports model/runtime code or opens a GPU.
"""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from analyze import BYTES, EXPERTS, LAYERS, TOP, indicators, marginal_order, read_trace

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "routes.npz"
OUT = HERE / "profiles"
TRACE_SHA = "62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9"
DOMAINS = ("code", "math", "zh", "en", "chat")
BLENDS = {"code-en": ("code", "en"), "code-zh": ("code", "zh")}
NAMES = ("global", *DOMAINS, *BLENDS)
TOTAL = LAYERS * EXPERTS
PACKS = {"l5": (1066, 4141), "w10": (1011, 4016), "l13": (533, 4223)}
B25 = (2773, 2351)
WORST = (0, 1, 2, 4, 4, 8, 8, 8, 8)


def dataset():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != TRACE_SHA:
        raise ValueError(f"L5 capture mismatch: {SOURCE}")
    train, test, _ = read_trace(SOURCE)
    if len(train) != 40 or len(test) != 20:
        raise ValueError("unexpected L5 split")
    if {label for label, _ in train} != set(DOMAINS) or {label for label, _ in test} != set(DOMAINS):
        raise ValueError("unexpected labels")
    if any(sum(label == d for label, _ in train) != 8 or
           sum(label == d for label, _ in test) != 4 for d in DOMAINS):
        raise ValueError("unexpected request counts")
    return train, test


def route_counts(requests):
    layer = (np.arange(LAYERS, dtype=np.int32) * EXPERTS)[None, :, None]
    return sum(np.bincount((layer + x).ravel(), minlength=TOTAL).reshape(LAYERS, EXPERTS)
               for _, x in requests)


def train_profiles(train):
    counts = {d: route_counts([(k, x) for k, x in train if k == d]) for d in DOMAINS}
    n = {d: sum(len(x) for k, x in train if k == d) for d in DOMAINS}
    scores = {"global": sum(counts.values()), **counts}
    # Exact integer proxy for equally weighted per-token rates, not equal
    # request row counts or an unweighted pooling of two uneven domains.
    scores.update({name: n[b] * counts[a] + n[a] * counts[b] for name, (a, b) in BLENDS.items()})
    assert sum(n.values()) == 2133
    assert all(int(counts[d].sum()) == n[d] * LAYERS * TOP for d in DOMAINS)
    return scores, n


def independent_order(s):
    # Independent lexicographic oracle for the production analyze.py sort.
    ids = np.argsort(-s, axis=1, kind="stable")
    rank = np.empty_like(ids)
    np.put_along_axis(rank, ids, np.broadcast_to(np.arange(EXPERTS), ids.shape), axis=1)
    layers = np.repeat(np.arange(LAYERS), EXPERTS)
    return np.lexsort((layers, rank.ravel(), -s.ravel()))


def render(ids):
    return ("".join(f"{i}\n" for i in ids)).encode("ascii")


def profiles(scores, write):
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    orders, sha = {}, {}
    for name in NAMES:
        expected = marginal_order(scores[name])
        if not np.array_equal(expected, independent_order(scores[name])):
            raise ValueError(f"rank parity: {name}")
        payload = render(expected)
        file = OUT / f"{name}.order"
        if write and (not file.exists() or file.read_bytes() != payload):
            file.write_bytes(payload)
        raw = file.read_bytes()
        if raw != payload:
            raise ValueError(f"stale or invalid expert order: {file}")
        ids = np.array([int(v) for v in raw.split()], dtype=np.int32)
        if not np.array_equal(np.sort(ids), np.arange(TOTAL)):
            raise ValueError(f"not a permutation: {file}")
        orders[name] = ids
        sha[name] = hashlib.sha256(raw).hexdigest()
    return orders, sha


def owner_a0(order, slots, *, extra=0, first=1, end=42):
    """Match allocate_hot: take a prefix, round-robin its G0 portion by layer."""
    a, b = slots
    layer = order // EXPERTS + 1
    order = order[(layer >= first) & (layer < end)]
    if min(a, b, extra) < 0 or a + b + extra > len(order):
        raise ValueError("invalid A0 slots")
    prefix = order[:a+b]
    owners = np.full((LAYERS, EXPERTS), -1, np.int8)
    owners.flat[prefix] = 1
    # Group layer subsequences, then interleave by within-layer prefix rank.
    ls = prefix // EXPERTS
    stride = np.bincount(ls, minlength=LAYERS)
    grouped = prefix[np.argsort(ls, kind="stable")]
    runs = np.cumsum(stride) - stride
    ranked = np.arange(len(prefix)) - np.repeat(runs, stride)
    picked = np.lexsort((grouped // EXPERTS, ranked))[:a]
    owners.flat[grouped[picked]] = 0
    owners.flat[order[a+b:a+b+extra]] = 0
    assert tuple(np.count_nonzero(owners == d) for d in range(2)) == (a+extra,b)
    return owners


def owner_b25(order, slots):
    """Match plan_split at full layer limit: filter each card before the quota."""
    if not (0 <= slots[0] <= 24 * EXPERTS and 0 <= slots[1] <= 17 * EXPERTS):
        raise ValueError("invalid B25 slots")
    owners = np.full((LAYERS, EXPERTS), -1, np.int8)
    mask = order < 24*EXPERTS
    owners.flat[order[mask][:slots[0]]] = 0
    owners.flat[order[~mask][:slots[1]]] = 1
    return owners


def morph(a, b):
    hot_a, hot_b = a >= 0, b >= 0
    new = int((hot_b & ~hot_a).sum())
    old = int((hot_a & ~hot_b).sum())
    assert new == old
    entering = [int(((b == j) & (a != j)).sum()) for j in range(2)]
    leaving = [int(((a == j) & (b != j)).sum()) for j in range(2)]
    migrations = [int(((a == j) & (b == 1-j)).sum()) for j in range(2)]
    assert entering == leaving and sum(entering) == new + sum(migrations)
    return {"new": new, "delta": 2*new, "enter": entering, "cross": migrations}


def limited_morph(start, goal, score, caps):
    """Constrained simple mode: keep all common owners, swap only cold/hot IDs.

    Incoming candidates are limited to their canonical destination card; never
    route common hot weights via the other card just to meet a quota.
    """
    out = start.copy()
    score = score.ravel()
    ops = []
    for d, cap in enumerate(caps):
        release = np.flatnonzero((start == d) & (goal < 0))
        incoming = np.flatnonzero((start < 0) & (goal == d))
        release = release[np.argsort(score[release], kind="stable")]
        incoming = incoming[np.argsort(-score[incoming], kind="stable")]
        m = min(cap, len(release), len(incoming))
        improve = score[incoming[:m]] - score[release[:m]]
        m = int((improve > 0).sum())
        out.flat[release[:m]] = -1
        out.flat[incoming[:m]] = d
        ops.append(m)
    assert morph(start, out)["enter"] == ops
    return out, ops


def cold_curve(test, owners, *, paired=False):
    # Histograms distinguish unique panels U, live rows M and old padded P.
    n = np.zeros(8, np.int64)
    h = np.zeros((8,9), np.int64)
    for _, x in test:
        v = (indicators(x) & (owners < 0)[None,:,:]).astype(np.uint8)
        m = v.copy()
        for i in range(8):
            if i:
                m = m[:-1] + v[i:]
            q = m[:len(v)-7] if paired else m
            n[i] += len(q)
            h[i] += np.bincount(q.ravel(), minlength=9)
    return np.stack((n,h[:,1:].sum(axis=1),h@np.arange(9),h@np.asarray(WORST)),axis=1).tolist()


def measurement(orders, scores, test):
    test_by = {d: [(k, r) for k,r in test if k == d] for d in DOMAINS}
    n = {d: sum(len(x) for _,x in xs) for d,xs in test_by.items()}
    counts = {d: route_counts(xs) for d,xs in test_by.items()}
    def hit(o, d):
        return int(counts[d][o >= 0].sum())
    results = {}
    for tag, slots in PACKS.items():
        owners = {k: owner_a0(o, slots) for k,o in orders.items()}
        hits = {k:{d:hit(o,d) for d in DOMAINS} for k,o in owners.items()}
        pairs = {f"{a}/{b}": morph(owners[a],owners[b]) for a,b in combinations(NAMES,2)}
        curves = {k:cold_curve(test_by["code"],owners[k]) for k in ("global","code","code-en","code-zh")}
        pairs_code = {k:cold_curve(test_by["code"],owners[k],paired=True) for k in ("global","code")}
        partial = {}
        for dest in ("zh","math","en","chat"):
            # 100 ms each direction at the slower L1 measured direction/card.
            # Decimal GB/s; line-rate assumption, not observed swap throughput.
            caps = [int(bw * 100 * 1e6 // BYTES) for bw in (6.5056,14.1751)]
            q,m = limited_morph(owners["code"],owners[dest],scores[dest],caps)
            partial[dest] = {"moves":m,"hit":hit(q,dest),"start":hits["code"][dest],
                             "goal":hits[dest][dest],"train_gain":
                             int(scores[dest][q>=0].sum()-scores[dest][owners["code"]>=0].sum())}
        results[tag] = {"hits":hits,"pairs":pairs,"curves":curves,"paired_code":pairs_code,"partial":partial}
    # Independent published anchor: order allocates same union even when its
    # owner split differs from the Wave 13 replay.
    assert n == {"code":238,"math":243,"zh":157,"en":206,"chat":259}
    ref = results["l5"]["hits"]
    assert (sum(ref["global"].values()),ref["global"]["code"],ref["code"]["code"]) == (423646,73371,109378)
    bowners = {k:owner_b25(o,B25) for k,o in orders.items()}
    bhit = {k:{d:hit(o,d) for d in DOMAINS} for k,o in bowners.items()}
    # Historical same-clock CPU calibration anchor, flat 38+100 ranking.
    legacy = np.full((LAYERS,EXPERTS),-1,np.int8)
    ids = np.argsort(-scores["global"],axis=1,kind="stable")
    np.put_along_axis(legacy,ids[:,:38],0,axis=1)
    np.put_along_axis(legacy,ids[:,38:138],1,axis=1)
    return {"test_rows":n,"cases":results,"b25_hits":bhit,"legacy":cold_curve(test,legacy)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="regenerate profiles/ from the pinned L5 train split")
    ap.add_argument("--metrics", action="store_true", help="also emit held-out and morph counts as JSON on stdout")
    args = ap.parse_args()
    train,test = dataset()
    scores,n = train_profiles(train)
    orders,digests = profiles(scores,args.write)
    out = {"sha256":digests,"train_rows":n,"ids_per_order":TOTAL}
    if args.metrics:
        out.update(measurement(orders,scores,test))
    print(json.dumps(out,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
