"""Fail-closed checks for the JSONL produced by the locked target launcher."""
import argparse
import json
from pathlib import Path

from bench.decode import aggregate, counter, duration, parse

GIB = 1 << 30


def one(events, key):
    (value,) = [e[key] for e in events if key in e]
    return value


def read(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines, [json.loads(line) for line in lines if line.lstrip().startswith("{")]


def check(path, mode, cores, topology, cascade, chunk, beam, swap, fusion, prompt_len, cap):
    lines, events = read(path)
    (load,) = [e for e in events if "load_s" in e]
    (peak,) = [e for e in events if "vram_peak_bytes" in e]
    expected = dict(cores=cores, topology=topology, vram_cascade=cascade, chunk=chunk,
                    lc_beam=beam, leaf_swap=swap, kv="fp32", full_prefill=True, vision=True,
                    async_load=1, ring_slots=8, greedy="check", overlap=1)
    for key, value in expected.items():
        if type(load[key]) is not type(value) or load[key] != value:
            raise ValueError(f"wrong {key}: {load[key]!r}, expected {value!r}")
    if (cores not in (9, 10) or topology not in ("A0", "B25")
            or not 0 < counter(load["host_charge"]) <= load["host_limit"] == 57 * GIB
            or counter(load["host_slack"]) != load["host_limit"] - load["host_charge"]
            or not 0 < counter(load["load_jobs"]) <= counter(load["load_spans"])
            or duration(load["load_s"]) <= 0 or counter(peak["samples"]) == 0
            or len(peak["vram_peak_bytes"]) != 2 or not all(map(counter, peak["vram_peak_bytes"]))
            or counter(peak["min_available_bytes"]) < 2 * GIB):
        raise ValueError("unsafe telemetry")
    if mode in ("parity", "speed"):
        if one(events, "top1_matches") != 8 or duration(one(events, "replay_max")) > 0.01:
            raise ValueError("K8 replay divergence")
        # The same K=8 rows must traverse both the exact host and packet paths.
        (verify,) = [e for e in events if e.get("mode") == "verify_k8"]
        if counter(verify["head_bytes"]) != 8 * (120832 * 4 + 8):
            raise ValueError("missing full logits or greedy packet")
        if mode == "parity":
            for key, n in (("logits", 5), ("incremental", 5), ("verify_vs_greedy", 8)):
                m = one(events, key)
                if (m["n"] != n * 120832 or duration(m["max_abs"]) > 0.01
                        or duration(m["rel_l2"]) > 5e-4
                        or any(m[k] != n for k in ("top1", "top5_ordered", "top5_set"))):
                    raise ValueError(f"failed ordered comparison: {key}")
        return expected
    if mode == "audit":  # audit.py checks the paired pre/post predictions.
        if not any(e.get("mode") == "audit" for e in events):
            raise ValueError("missing audit")
        return expected
    if mode not in ("check", "check8") or one(events, "fusion") != fusion:
        raise ValueError("unexpected decode mode or fusion")
    requested = "cascade" if cascade else "full" if mode == "check8" else "adaptive"
    (spec,) = [e for e in events if e.get("mode") == requested]
    (serial,) = [e for e in events if e.get("mode") == "serial"]
    for run in (serial, spec):
        if (counter(run["bulk_rows"]) != (prompt_len if chunk else 0)
                or counter(run["bulk_chunks"]) != ((prompt_len + chunk - 1) // chunk if chunk else 0)):
            raise ValueError("incomplete bulk handoff")
    parsed = parse(lines, prompt_len, cap)
    rows = parsed["dfly"]["trace"]
    if not rows or any((r["draft_slots"] and r["beam"] != beam) or
                       (not swap and r["leaf_slot"] != -1) for r in rows):
        raise ValueError("missing trace or wrong beam/swap")
    if mode == "check8" and not any(r["draft_slots"] and r["Q"] for r in rows):
        raise ValueError("no proposal verified")
    # parse() reconciles mask traffic and pruning against every proposal.
    if (cascade and not spec["screen_rounds"]) or (
            not cascade and any(counter(spec[k]) for k in ("screen_rounds", "screen_d2h_bytes", "pruned_rows"))):
        raise ValueError("wrong screen activity")
    return dict(aggregate([parsed]), **expected, output=parsed["output_ids_digest"],
                swaps=sum(r["leaf_slot"] >= 0 for r in rows), hits=sum(r["leaf_hit"] for r in rows),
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
    p.add_argument("mode", choices=("matrix", "check", "check8", "audit", "speed", "parity"))
    p.add_argument("--topology", choices=("A0", "B25"), default="A0")
    p.add_argument("--cascade", type=int, choices=(0, 1), default=0)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--beam", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--swap", type=int, choices=(0, 1), default=0)
    p.add_argument("--fusion", choices=("pre", "post"), default="post")
    p.add_argument("--prompt-len", type=int, default=11)
    p.add_argument("--cap", type=int, default=17)
    args = p.parse_args()
    result = matrix(args.path, args.cores) if args.mode == "matrix" else check(**vars(args))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
