"""Summarize CPU dispatch counters and optional guarded replay logs."""
import json
from pathlib import Path
import sys

import numpy as np

from analyze import read_trace, default_trace, indicators, LAYERS, TOP, BYTES

BUILD = Path("build")
SIM = "policy k layer domain start blocks gpu0 gpu1 ram fills"
WALL = "policy k layer start gpu0 gpu1 ram fills us err"


def table(path, names):
    fmt = [(n, "U16" if n in ("policy", "domain") else
            "f8" if n in ("us", "err") else "i8") for n in names.split()]
    return np.loadtxt(path, dtype=fmt, skiprows=int(names == SIM), ndmin=1).view(np.recarray)


def groups(data):
    for k in np.unique(data.k):
        for name in np.unique(data.policy[data.k == k]):
            yield f"{name}_{k}", data[(data.policy == name) & (data.k == k)]


def by_request(v, starts, n):
    return np.bincount(starts, v, minlength=n)


def counters(a):
    return np.array([getattr(a, key).sum() for key in ("gpu0", "gpu1", "ram", "fills")])


def check_static(test, sim):
    # Independent held-out recount, directly from the unmodified trace.
    for name in ("prefix", "flat", "hot", "block8"):
        owner = np.full((LAYERS, 512), 2, np.int8)
        lines = (BUILD / f"{name}.txt").read_text().splitlines()
        for l, line in enumerate(lines):
            a, b, *ids = map(int, line.split())
            assert len(ids) == a+b == len(set(ids))
            owner[l, ids[:a]] = 0
            owner[l, ids[a:]] = 1
        for k in (1, 8):
            counts = np.zeros_like(owner, dtype=np.int64)
            for _, ids in test:
                x = indicators(ids[:len(ids)//k*k])
                counts += x.reshape(-1, k, LAYERS, 512).any(1).sum(0)
            actual = counters(sim[(sim.policy == name) & (sim.k == k)])
            assert actual.tolist() == [int(counts[owner == g].sum()) for g in range(3)] + [0]


def percentile(x):
    return np.round(np.percentile(x, [2.5, 97.5]), 6).tolist()


def main():
    _, test, _ = read_trace(default_trace())
    sim = table(BUILD / "sim.tsv", SIM)
    assert len(sim) == 7*2*LAYERS*len(test)
    check_static(test, sim)
    offsets = np.cumsum([0] + [len(x) for _, x in test])
    n = len(test)
    rng = np.random.default_rng(510)
    boot = rng.integers(n, size=(10000, n))
    results, cold = {}, {}
    for key, a in groups(sim):
        g0, g1, ram, fills = map(int, counters(a))
        u = g0+g1+ram
        assert key.endswith("_8") or u == offsets[-1]*LAYERS*TOP
        rid = np.searchsorted(offsets, a.start, side="right") - 1
        cold[key] = by_request(a.ram, rid, n)
        by_domain = {}
        for d in sorted(set(a.domain)):
            b = a[a.domain == d]
            x, y, z, _ = counters(b)
            by_domain[str(d)] = round(float((x+y)/(x+y+z)), 6)
        results[key] = dict(tiers=[g0, g1, ram], hit=round((g0+g1)/u, 6), fills=fills,
                            promotion_bytes=fills*BYTES, by_domain=by_domain)
    for key, c in cold.items():
        base = cold["prefix_"+key.split("_")[1]]
        results[key]["cold_drop_vs_prefix"] = round(float(1-c.sum()/base.sum()), 6)
        results[key]["cold_drop_ci95"] = percentile(1-c[boot].sum(1)/base[boot].sum(1))
    out = dict(dispatch=results)
    if len(sys.argv) > 1:
        domains = np.array([d for d, _ in test])
        wall = np.concatenate([table(f, WALL) for f in sys.argv[1:]]).view(np.recarray)
        out["wall"] = {}
        times, keys = {}, {}
        for key, a in groups(wall):
            k = int(a.k[0])
            layers = sorted(set(a.layer.tolist()))
            b = sim[(sim.policy == a.policy[0]) & (sim.k == k) & np.isin(sim.layer, layers)]
            expected = [(l, pos) for l in layers for r in range(n)
                        for pos in range(offsets[r], offsets[r+1]-k+1, k)]
            actual = sorted(zip(a.layer.tolist(), a.start.tolist()))
            if actual != expected or not np.array_equal(counters(a), counters(b)):
                raise ValueError("missing, duplicate, or mismatched replay: " + key)
            if not np.all((a.err <= 2e-5) & (a.us > 0)):
                raise ValueError("bad wall/parity: " + key)
            keys[key] = actual
            rid = np.searchsorted(offsets, a.start, side="right")-1
            times[key] = by_request(a.us, rid, n)
            by_domain = {str(d): round(float(a.us[domains[rid] == d].mean()), 3)
                         for d in np.unique(domains)}
            per_layer = [round(float(a.us[a.layer == l].mean()), 3) for l in layers]
            out["wall"][key] = dict(layers=layers, samples=len(a), tier_fills=counters(a).tolist(),
                                    layer_us=per_layer, domain_us=by_domain,
                                    mean_us=round(float(a.us.mean()), 3),
                                    p50_p95_us=np.round(np.percentile(a.us, [50, 95]), 3).tolist(),
                                    max_rel_l2=float(a.err.max()))
        for key, t in times.items():
            base_key = "prefix_" + key.split("_")[1]
            if keys.get(base_key) != keys[key]:
                continue
            base = times[base_key]
            out["wall"][key].update(speedup=round(float(base.sum()/t.sum()), 5),
                                    speedup_ci95=percentile(base[boot].sum(1)/t[boot].sum(1)))
    (BUILD / "report.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
