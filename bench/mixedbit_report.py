"""Score mixedbit_live outputs. Never pool across formats or missing domains."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mixedbit_gate import MODEL, VOCAB, cases, summarize
else:
    from mixedbit_gate import MODEL, VOCAB, cases, summarize

GIB = 2**30
KV_BYTES = {512: 26050560, 32768: 351492096, 131072: 1351833600}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def runs(paths, mode, ids, cap=512):
    meta, rows = [], {}
    owner = None
    for path in paths:
        log = (path / (mode + ".jsonl")).read_bytes()
        start, *events, peak = map(json.loads, log.splitlines())
        cold = start["slots"][2]
        reserve = 2*GIB + (168*2**20 if mode == "long" else 0)
        if (not events or start["mode"] != mode or start["topology"] != "A0"
                or start["cap"] != cap or start["kv_bytes"] != KV_BYTES[cap]
                or start["chunk"] != (128 if mode == "long" else 0)
                or start["kv"] != "q8_0" or start["profile"] != "global"
                or start["mixed"] not in (0, 1) or start["w4_bytes"] != cold*3649536
                or start["payload"] != cold*(2379008 if start["mixed"] else 3649536)
                or start["host_reserve"] != reserve or start["arena"] < start["payload"]
                or sum(start["slots"]) != 41*512 or min(start["slots"]) <= 0
                or peak["samples"] <= 0 or peak["min_available_bytes"] < 2*GIB
                or not start["arena"]+reserve <= start["host_charge"] <= 57*GIB
                or not 0 < peak["maxrss_KiB"] <= 57*2**20):
            raise ValueError("bad run or memory budget")
        raw = (path / (mode + ".i8")).read_bytes()
        a = np.frombuffer(raw, dtype=np.int8)
        if len(raw) != 41*512 or [int((a == k).sum()) for k in (0, 1, -1)] != start["slots"]:
            raise ValueError("bad owner")
        if owner is not None and owner != raw:
            raise ValueError("placement drift")
        owner = raw
        if "refine_charge" in events[0]:
            extra = events.pop(0)
            if (not events or not start["mixed"] or extra["refine_charge"] != 2704*2**20
                    or start["host_charge"] < start["arena"]+reserve+extra["refine_charge"]):
                raise ValueError("incorrect HYR budget")
            start["refine_charge"] = extra["refine_charge"]
            start["load_bound_s"] = extra["load_bound_s"]
        if meta and (start["mixed"], start.get("refine_charge")) != (
                meta[0]["mixed"], meta[0].get("refine_charge")):
            raise ValueError("mixed candidates")
        if "refine_charge" in start:
            if not (events[-1]["cumulative_reads"] > 0 and events[-1]["bytes"] > 0):
                raise ValueError("missing refinements")
            start.update({k: events[-1][k] for k in ("cumulative_reads", "bytes", "hits")})
        # Lower bound: even charge shared workspace and page tables to HYCB
        # only. W4 on the same owners needs at least payload + common reserve.
        if start["mixed"]:
            start["net_floor_gib"] = (start["w4_bytes"] + reserve - start["host_charge"])/GIB
        meta.append(dict(start, **peak, log_sha256=digest(log)))
        for event in events:
            d = event["domain"]
            if d not in ids or event["input"] != ids[d]:
                raise ValueError("unexpected prompt or labels")
            if d in rows:
                raise ValueError("duplicate domain")
            rows[d] = path, event
    if set(rows) != set(ids):
        raise ValueError("incomplete domain set")
    return dict(owner=digest(owner), runs=meta), rows


def screen(reference, candidate, ids):
    logits, traces = {}, []
    for side, dirs in enumerate((reference, candidate)):
        info, rows = runs(dirs, "screen", ids)
        if any(r["mixed"] != side for r in info["runs"]):
            raise ValueError("need W4 then HYCB")
        first, hashes = {}, {}
        for d in ids:
            path, event = rows[d]
            data = (path / (d + ".f32")).read_bytes()
            hashes[d] = digest(data)
            x = logits[d, bool(side)] = np.frombuffer(data, "<f4").reshape(48, VOCAB)
            if not np.isfinite(x).all() or not event["jobs"]:
                raise ValueError("invalid forward")
            first[d] = []
            for n in (24, 48):
                p = event[f"p{n}"]
                if p["anchor"] != x[n-1].argmax() or not 1 <= p["first"] <= p["rows"] <= 8:
                    raise ValueError("invalid DFly prefix")
                first[d].append(p["first"])
        info.update(logits_sha256=hashes, first=first, first_al=sum(map(sum, first.values()))/8)
        traces.append(info)
    if traces[0]["owner"] != traces[1]["owner"]:
        raise ValueError("unmatched controls")
    result = summarize(ids, logits)
    for d, s in result["domains"].items():
        s["relative_delta_nll"] = s["delta_nll"]/s["w4_nll"]
        s["ordered_equal"] = round(s["top5_ordered"]*s["rows"])
        s["first_al"] = [sum(t["first"][d])/2 for t in traces]
        s["target_missed"] = (s["top1_agreement"] < .98 or s["relative_delta_nll"] > .01
                              or s["first_al"][1] < s["first_al"][0])
    reject = result["total"]["reject"] or any(s["target_missed"] for s in result["domains"].values())
    return dict(result, controls=traces, screen_reject=reject)


def speed(paths, ids):
    info, rows = runs(paths, "speed", ids)
    times = {}
    for d in ids:
        event = rows[d][1]
        serial = event["k1"]["ids"]
        n = len(serial)-1
        if (n != 16 or event["k1"]["rounds"] != n or event["k8"]["rows"] != n
                or any(type(i) is not int or not 0 <= i < VOCAB for i in serial)):
            raise ValueError("incomplete timed blocks")
        times[d] = {}
        for k in ("k1", "k8", "full", "online"):
            r = event[k]
            if (not 0 < r["us"] < 60e6 or r["jobs"] <= 0 or not n <= r["rows"] <= 8*n
                    or (k != "k8" and (r["ids"] != serial or not 1 <= r["rounds"] <= n
                                       or not 1 <= r["first"] <= 8))):
                raise ValueError("invalid rollout")
            times[d][k] = r["us"]
        times[d]["rounds"] = [event[k]["rounds"] for k in ("full", "online")]
        times[d]["first"] = event["full"]["first"]
        times[d]["ids"] = serial
    total = sum(len(v["ids"])-1 for v in times.values())
    rates = {k: total*1e6/sum(v[k] for v in times.values()) for k in ("k1", "k8", "full", "online")}
    al = [total/sum(v["rounds"][i] for v in times.values()) for i in (0, 1)]
    return dict(info, us=times, timed=total, rates=rates, al=al)


def capacity(path, ids, cap):
    if cap not in (32768, 131072):
        raise ValueError("expected 32K or 128K capacity")
    info, rows = runs([path], "long", {"zh": ids["zh"]}, cap)
    event = rows["zh"][1]
    trial = event["long"]
    if (event["bulk_rows"] != 24 or event["chunks"] != 1 or len(trial["ids"]) != 5
            or trial["jobs"] <= 0 or not 0 < trial["us"] < 60e6):
        raise ValueError("missing bulk or decode")
    return dict(info, bulk_rows=24, decode=trial, rss_gib=info["runs"][0]["maxrss_KiB"]/2**20)


def paired(a, b):
    if (a["owner"] != b["owner"] or any(r["mixed"] for r in a["runs"])
            or not all(r["mixed"] for r in b["runs"])):
        raise ValueError("unmatched controls")
    return dict(w4=a, candidate=b,
                charge_saved_gib=(a["runs"][0]["host_charge"]-b["runs"][0]["host_charge"])/GIB,
                rss_saved_gib=(max(r["maxrss_KiB"] for r in a["runs"]) -
                               max(r["maxrss_KiB"] for r in b["runs"]))/2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("screen", "speed", "long"))
    p.add_argument("--cap", type=int, choices=(32768, 131072))
    p.add_argument("ids", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--w4", type=Path)
    a = p.parse_args()
    ids = cases(MODEL)
    if a.ids.read_text().splitlines() != [" ".join(map(str, (d, *v))) for d, v in ids.items()]:
        raise ValueError("input drift")
    if a.mode == "screen":
        if not a.w4:
            p.error("screen requires --w4")
        result = screen([a.w4], a.runs, ids)
    elif a.mode == "long":
        if len(a.runs) != 1 or not a.cap:
            p.error("long requires one run and --cap")
        result = capacity(a.runs[0], ids, a.cap)
        if a.w4:
            result = paired(capacity(a.w4, ids, a.cap), result)
    else:
        result = speed(a.runs, ids)
        if a.w4:
            ref = speed([a.w4], ids)
            result = paired(ref, result)
            result["rate_ratios"] = {k: result["candidate"]["rates"][k]/r for k, r in ref["rates"].items()}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
