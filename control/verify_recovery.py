"""Strict decoder for target/main.cpp + compare.py JSONL. No log-line filtering."""
import argparse
import json
import math
from pathlib import Path

from bench.decode import aggregate, analyze, counter

GIB = 1 << 30
MIB = 1 << 20
# HIP order, not drm/cardN numbering. L1 sysfs totals, also checked live in G.
DEVICES = ("0000:25:00.0", "0000:2f:00.0")
VRAM = (17095983104, 17163091968)
VOCAB = 120832
W4 = 3649536
HYCB = 2379008


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def strict_json(line):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def finite(s):
        n = float(s)
        require(math.isfinite(n), "nonfinite JSON number")
        return n

    obj = json.loads(line, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    require(type(obj) is dict and obj, "expected JSON object")
    return obj


def fields(obj, names, optional=""):
    required = set(names.split())
    require(type(obj) is dict and required <= obj.keys() <= required.union(optional.split()),
            f"missing or unexpected fields, expected {names}")


def expect(obj, **values):
    for key, value in values.items():
        require(type(obj.get(key)) is type(value) and obj[key] == value, f"wrong {key}: expected {value}")


def number(x):
    require(type(x) in (int, float) and 0 <= x < math.inf, "invalid nonnegative number")
    return x


def vector(values, n, maximum=None):
    require(type(values) is list and len(values) == n, f"expected {n} entries")
    for x in values:
        counter(x)
        require(maximum is None or x < maximum, "out of range")
    return values


def load_check(load, expected, feature=""):
    fields(load, "load_s ranked expert_slots payload_bytes host_limit host_charge load_jobs load_spans "
           "capacity mla_bytes kv_credit " + " ".join(expected),
           "slot_cap experts profile profile_epoch greedy overlap host_slack cold_format host_arena")
    expect(load, **expected, ranked=0, capacity=512, mla_bytes=42*512*2304, kv_credit=0,
           host_limit=57*GIB)
    slots = vector(load["expert_slots"], 3)
    payload = vector(load["payload_bytes"], 3)
    require(0 < number(load["load_s"]) < 30 and
            0 < counter(load["load_jobs"]) <= counter(load["load_spans"]), "bad load telemetry")
    mixed = feature == "mixedbit"
    require(sum(slots) == 41*512 and min(slots) > 0 and
            payload[2] == slots[2]*(HYCB if mixed else W4) and
            payload[2]+2*GIB <= counter(load["host_charge"]) <= 57*GIB and
            all(slots[i]*W4 <= payload[i] <= VRAM[i]-768*MIB for i in range(2)),
            "unsafe payload or host charge")
    if expected["topology"] == "B25":
        caps = vector(load.get("slot_cap"), 2)
        require(all(s <= c for s, c in zip(slots, caps)), "slot cap exceeded")
    else:
        require("slot_cap" not in load, "unexpected B25 caps")
    if "experts" in load:
        require([41*x for x in vector(load["experts"], 3)] == slots, "incorrect placement")
    if feature == "code":
        expect(load, profile="code")
        counter(load.get("profile_epoch"))
    else:
        require("profile" not in load and "profile_epoch" not in load, "unexpected profile")
    if feature in ("check", "device") or {"greedy", "overlap", "host_slack"} & load.keys():
        expect(load, greedy=feature if feature in ("check", "device") else "host", overlap=0,
               host_slack=load["host_limit"]-load["host_charge"])
    if mixed or {"cold_format", "host_arena"} & load.keys():
        expect(load, cold_format="mixedbit" if mixed else "w4")
        arena = counter(load.get("host_arena"))
        require(payload[2] <= arena <= load["host_charge"]-2*GIB, "invalid host arena")
        if mixed:
            require(arena == payload[2] and load["load_jobs"] > slots[2], "missing dense HYCB cache reads")


def peak_check(peak, load):
    fields(peak, "samples vram_peak_bytes maxrss_KiB min_available_bytes")
    used = vector(peak["vram_peak_bytes"], 2)
    rss = counter(peak["maxrss_KiB"])*1024
    available = counter(peak["min_available_bytes"])
    require(counter(peak["samples"]) >= 2 and
            all(load["payload_bytes"][i] <= used[i] <= VRAM[i]-768*MIB for i in range(2)) and
            load["payload_bytes"][2] <= rss <= 57*GIB and
            2*GIB <= available <= 60*GIB-load["payload_bytes"][2], "unsafe peak telemetry")


def comparison(events):
    # Exactly one comparison per trace array, including non-logit tensors.
    keys = {"streams", "collapsed", "hidden", "L1.engram_features", "L1.engram_delta", "engram_rows"}
    for layer in range(3):
        names = "q kv_cache attn_out streams"
        if layer < 2:
            names += " index_q index_token index_k"
        if layer:
            names += " merged shared route_ids route_weights"
        keys.update(f"L{layer}.{name}" for name in names.split())
    ranked = {"logits": 5, "incremental": 5, "verify_vs_greedy": 8}
    keys.update(ranked)
    for event in events:
        require(len(event) == 1, "expected one comparison")
        (key, m), = event.items()
        require(key in keys, f"unexpected or duplicate comparison {key}")
        keys.remove(key)
        if key.endswith("route_ids") or key == "engram_rows":
            require(counter(m) > 0, f"empty {key}")
            continue
        stats = "n max_abs mean_abs rel_l2"
        if key in ranked:
            stats += " top1 top5_ordered top5_set top5_hits last_top5 last_values"
        fields(m, stats)
        require(counter(m["n"]) and number(m["mean_abs"]) <= number(m["max_abs"]) and
                number(m["rel_l2"]) <= 5e-4, f"invalid comparison: {key}")
        if key in ranked:
            n = ranked[key]
            ids = vector(m["last_top5"], 5, VOCAB)
            values = m["last_values"]
            require(m["n"] == n*VOCAB and m["max_abs"] <= .01 and
                    all(counter(m[k]) == n for k in ("top1", "top5_ordered", "top5_set")) and
                    counter(m["top5_hits"]) == n*5 and len(set(ids)) == 5 and
                    type(values) is list and len(values) == 5 and
                    all(type(v) in (int, float) for v in values) and
                    list(zip(values, ids)) == sorted(zip(values, ids), key=lambda p: (-p[0], p[1])),
                    f"failed ordered comparison: {key}")
    require(not keys, f"missing comparisons: {sorted(keys)}")


def exercise(events, mode, load, feature):
    modes = ["decode_k1", "verify_k8"]
    if mode != "parity":
        modes.insert(0, "prefill")
    for name in modes:
        e = events.pop(0)
        n = 5 if name == "prefill" else 8
        ints = "waits cold_bytes copy_bytes data_legs copies graph_launches"
        timers = "wall_us tok_s host_wait_us aio_wait_us cpu_us graph_build_us"
        profile = "engram_aio us nested_moe_us unique_jobs cold_m_1_to_8 pcie_bytes" if mode == "bench" else ""
        fields(e, f"mode tokens top1 calls_us {ints} {timers} {profile}", "head_bytes")
        expect(e, mode=name, tokens=n, graph_launches=0)
        for k in ints.split():
            counter(e[k])
        for k in timers.split():
            number(e[k])
        calls = e["calls_us"]
        require(type(calls) is list and len(calls) == (8 if name == "decode_k1" else 1)
                and all(number(t) > 0 for t in calls) and e["wall_us"] > 0, "wrong native calls")
        ids = vector(e["top1"], n, VOCAB)
        if name == "decode_k1":
            serial = ids
        if name == "verify_k8":
            require(ids == serial, "K8 replay divergence")
        if feature in ("check", "device"):
            expect(e, head_bytes=n*(8 + (VOCAB*4 if feature == "check" else 0)))
        elif "head_bytes" in e:
            counter(e["head_bytes"])
        if mode == "bench":
            units = "embed engram_io engram_compute ihc swa_proj swa_mla dsa_proj dsa_index dsa_mla " \
                    "dense_shared router_latent dispatch parallel_moe pcie_sync lm_head other"
            fields(e["us"], units)
            for key, value in e["us"].items():
                if key == "other":  # elapsed minus nested timers can be slightly negative
                    require(type(value) in (int, float), "bad profile residual")
                else:
                    number(value)
            nested = e["nested_moe_us"]
            require(type(nested) is list and len(nested) == 3 and all(number(t) >= 0 for t in nested),
                    "invalid nested MoE timers")
            vector(e["unique_jobs"], 3)
            vector(e["cold_m_1_to_8"], 8)
            counter(e["pcie_bytes"])
            a = e["engram_aio"]
            names = "rows raw_pages pages reads submits rounds late_rounds pending_after_l0"
            fields(a, names)
            for k in names.split():
                counter(a[k])
            require(a["rows"] == n*64 and 0 < a["reads"] <= a["pages"] <= a["raw_pages"] <= 2*a["rows"] and
                    a["late_rounds"] <= a["rounds"] == len(calls) <= a["submits"] <= a["reads"]
                    and a["pending_after_l0"] <= a["reads"], "bad coalesced Engram evidence")
    replay = events.pop(0)
    expect(replay, top1_matches=8)
    if feature == "device" and "replay_max" not in replay:
        fields(replay, "top1_matches")
    else:
        fields(replay, "top1_matches replay_max replay_mean")
        require(number(replay["replay_mean"]) <= number(replay["replay_max"]) <= .01, "K8 error")
    peak_check(events.pop(0), load)
    if mode == "parity":
        comparison(events)
    else:
        require(not events, "extra events")
    return {"top1": ids}


def summary(run, mode, prompt_len, chunk):
    counts = "rounds decoded waits cold_bytes copy_bytes data_legs screen_rounds pruned_rows screen_d2h_bytes"
    timers = "prefill_us wall_us cpu_us sync_us screen_us tok_s AL"
    fields(run, f"mode tokens bulk_rows bulk_chunks {counts} {timers}")
    expect(run, mode=mode, bulk_rows=prompt_len if chunk else 0,
           bulk_chunks=(prompt_len+chunk-1)//chunk if chunk else 0)
    for k in counts.split():
        counter(run[k])
    for k in timers.split():
        number(run[k])
    if mode != "cascade":
        expect(run, screen_rounds=0, screen_d2h_bytes=0, pruned_rows=0)
        require(not run["screen_us"], "unexpected screen activity")
    return vector(run["tokens"], run["decoded"]+1, VOCAB)


def round_check(r, beam, swap, audit):
    ints = ("pos anchor width commit proposed_rows pruned_rows data_legs copies budget beam leaf_hit "
            "suffix_order shared agreement waits cold_bytes copy_bytes")
    timers = ("price forecast_bytes draft_us draft_readback_us verify_us round_us cpu_us sync_us "
              "aio_us screen_us")
    extra = "draft confidence" if "draft" in r else "suffix" if r.get("budget", 1) > 1 else ""
    if "draft" in r and beam > 1:
        extra += " greedy"
    if audit:
        extra += " pre_norm draft confidence"
    fields(r, f"{ints} {timers} leaf_slot sibling target appends {extra}", "head_bytes")
    for key in ints.split():
        counter(r[key])
    for key in timers.split():
        number(r[key])
    if "head_bytes" in r:
        counter(r["head_bytes"])
    require(r["round_us"] >= r["verify_us"] > 0 and
            (swap or r["leaf_slot"] == -1), "bad round or swap")
    expect(r, beam=beam if "draft" in r else 1)
    vector(r["target"], r["width"], VOCAB)
    for key in ("draft", "greedy", "pre_norm", "suffix"):
        if key in r:
            vector(r[key], r["budget"]-1 if key == "suffix" else 7, VOCAB)
    if "draft" in r:
        conf = r["confidence"]
        require(type(conf) is list and len(conf) == 7 and all(number(c) <= 1 for c in conf),
                "invalid confidence")


def verify_appends(events, topology, cascade):
    """Bind the already replayed rounds to exact calls, not the merged target width."""
    tail = DEVICES[int(topology == "B25")]
    append_id = 0
    epoch = None
    for r in events:
        calls, hit = r["appends"], r["leaf_hit"]
        require(type(calls) is list and len(calls) == 1+hit, "missing or extra append")
        screened = cascade and r["proposed_rows"] > 1
        require(screened or not r["screen_us"], "unexpected round screen activity")
        if epoch is not None:
            epoch += int(screened)  # scratch pass consumes the previous lease
        for i, call in enumerate(calls):
            fields(call, "append_id role target_tail_bdf pos rows epoch status ids argmax")
            append_id += 1
            n = counter(call["rows"])
            require(1 <= n <= 8, "invalid append width")
            current = counter(call["epoch"])
            require(current > 0 and (epoch is None or current == epoch+1), "stale append epoch")
            epoch = current
            expect(call, append_id=append_id, role="sibling" if i else "main",
                   target_tail_bdf=tail, status="ok")
            ids = vector(call["ids"], n, VOCAB)
            predictions = vector(call["argmax"], n, VOCAB)
            if not i:
                expect(call, pos=r["pos"], rows=r["proposed_rows"]-r["pruned_rows"])
                proposed = r["draft"] if "draft" in r else r.get("suffix", [])
                require(ids == [r["anchor"], *proposed[:n-1]], "wrong main append inputs")
                merged = predictions[:]
                if r["commit"]-hit < n:
                    epoch += 1  # rewind discards the rejected main tail
            else:
                offset = r["leaf_slot"]+1
                expect(call, pos=r["pos"]+offset, rows=1)
                require(ids == [r["sibling"]], "wrong sibling append input")
                merged.insert(offset, predictions[0])
        require(merged == r["target"], "append argmax differs from target")


def check(path, mode, cores, topology, cascade, chunk, beam, swap, fusion, prompt_len, cap, feature=""):
    events = [strict_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(events) >= 4 and cores in (9, 10) and topology in ("A0", "B25") and
            beam in (1, 2, 4) and swap in (0, 1) and (not swap or beam > 1) and
            cascade in (0, 1) and 0 <= chunk <= 1024 and fusion in ("pre", "post") and
            feature in ("", "device", "check", "code", "mixedbit"), "bad recovery case")
    expected = dict(cores=cores, topology=topology, vram_cascade=cascade, chunk=chunk,
                    lc_beam=beam, leaf_swap=swap, kv="fp32", full_prefill=True, vision=True,
                    async_load=1, ring_slots=8)
    require(not feature or mode == ("speed" if feature in ("check", "device") else "check8"),
            "wrong feature probe")
    load = events.pop(0)
    load_check(load, expected, feature)
    if mode in ("parity", "speed", "bench"):
        require(len(events) >= (4 if mode == "parity" else 5), "incomplete replay")
        return dict(exercise(events, mode, load, feature), **expected)
    peak_check(events.pop(), load)
    require(mode in ("check", "check8", "audit") and prompt_len > 0 and cap > 1, "bad decode case")
    audit = mode == "audit"
    if audit:
        spec = serial = events.pop()
        requested = "audit"
    else:
        require(len(events) >= 5 and events.pop(0) == {"fusion": fusion}, "missing trace or wrong fusion")
        serial = events.pop(0)
        matched, spec = events.pop(), events.pop()
        summary(serial, "serial", prompt_len, chunk)
        fields(matched, "matched")
        expect(matched, matched=len(serial["tokens"]))
        requested = "cascade" if cascade else "full" if mode == "check8" else "adaptive"
    summary(spec, requested, prompt_len, chunk)
    if feature == "mixedbit":
        for run in (serial, spec):
            require(run["cold_bytes"] > 0 and not run["cold_bytes"] % HYCB
                    and run["cold_bytes"] <= run["rounds"]*41*16*HYCB*(1 if run is serial else 8),
                    "missing or invalid mixedbit jobs")
    for r in events:
        round_check(r, beam, swap, audit)
        if feature == "mixedbit":
            require(not r["cold_bytes"] % HYCB and r["cold_bytes"] <= r["width"]*41*16*HYCB,
                    "bad per-round mixedbit jobs")
    parsed = analyze(serial, spec, events, prompt_len, cap)
    verify_appends(events, topology, cascade)
    rows = parsed["dfly"]["trace"]
    require(rows and all(sum(r[k] for r in events) == spec[k] for k in ("waits", "copy_bytes", "data_legs")),
            "missing or inconsistent trace")
    if audit:
        require(all(r["V_exec"] == 1 for r in rows), "not a serial audit")
        return expected
    width = max((r["appends"][0]["rows"] for r in events if "draft" in r), default=0)
    require(width > 1, "no proposal verified")
    if mode == "check8":
        require(width == 8, "missing single main DFly K8 append")
    swaps = sum(r["leaf_slot"] >= 0 for r in rows)
    hits = sum(r["leaf_hit"] for r in rows)
    # rejected_at is the first verified main mismatch, excluding hits, EOS
    # and the bonus row. A selection alone says nothing about reachability.
    misses = sum(r["leaf_slot"] >= 0 and r["rejected_at"] == r["leaf_slot"] for r in rows)
    require(not swap or hits, "leaf swap requires a reachable hit")
    require(not swap or misses, "leaf swap requires an eligible miss")
    require(not cascade or spec["screen_rounds"], "missing screen activity")
    return dict(aggregate([parsed]), **expected, output=parsed["output_ids_digest"], max_width=width,
                swaps=swaps, hits=hits, eligible_misses=misses,
                screens=spec["screen_rounds"], pruned=spec["pruned_rows"])


def matrix(root, cores):
    # A common, unchunked A0 baseline prevents two internally consistent but
    # identically wrong paired runs from passing the topology/handoff gate.
    digest = None
    for tag, topology, cascade, chunk in [("post1", "A0", 0, 0)] + [
        (f"{t}-c{c}", t, c, 3) for t in ("A0", "B25") for c in (0, 1)
    ]:
        path = root / (tag + ".jsonl")
        stats = check(path, "check8", cores, topology, cascade, chunk, 1, 0, "post", 11, 17)
        if digest is None:
            digest = stats["output"]
        elif stats["output"] != digest:
            raise ValueError(f"{tag}: token divergence vs unchunked A0")
    return {"matrix": "A0/B25 x cascade off/on", "output": digest}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("cores", type=int, choices=(9, 10))
    p.add_argument("mode", choices=("matrix", "check", "check8", "audit", "speed", "parity", "bench"))
    p.add_argument("--topology", choices=("A0", "B25"), default="A0")
    p.add_argument("--cascade", type=int, choices=(0, 1), default=0)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--beam", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--swap", type=int, choices=(0, 1), default=0)
    p.add_argument("--fusion", choices=("pre", "post"), default="post")
    p.add_argument("--prompt-len", type=int, default=11)
    p.add_argument("--cap", type=int, default=17)
    p.add_argument("--feature", choices=("check", "device", "code", "mixedbit"), default="")
    args = p.parse_args()
    result = matrix(args.path, args.cores) if args.mode == "matrix" else check(**vars(args))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
