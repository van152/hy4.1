"""Prepare exact production CLI inputs, or score one *completed* target spec JSONL.
Run with python -m bench.mixedbit_long CAP DEPTH --ids PATH [--log JSONL --kv FORMAT].
For an externally guarded target run, read -ra prompt < PATH inside the lock, then
pass --profile global MODEL spec 32 "${prompt[@]}" to engine/target/build/target.
This module never acquires the GPU or launches the model.
"""
import argparse
import json
import math
from pathlib import Path

from .mixedbit_gate import MODEL
from .prompts import Codec, DEPTHS, Needle, digest, needle, user


def case(codec, capacity, depth):
    # Reuse the pinned archive/key. Reserve output space by removing whole
    # filler records near the end, never truncating the query or the needle.
    original = needle(codec, capacity, depth)
    body, query = original.messages[0]["content"].rsplit("\n", 1)
    goal = capacity - 32
    while True:
        body = body.rsplit("\n", 1)[0]
        content = body + "\n" + query
        ids = codec.encode(codec.render([user(content)]))
        if len(ids) <= goal:
            break
        if "\n" not in body:
            raise ValueError("cannot reserve response space")
    for _ in range(4):
        if len(ids) == goal:
            break
        body += " ." * (goal - len(ids))
        content = body + "\n" + query
        ids = codec.encode(codec.render([user(content)]))
    at = original.offset
    if (len(ids) != goal or ids[:at+16] != original.ids[:at+16]
            or content.count(original.expected) != 1 or abs(at-round(goal*depth/100)) > goal*.01):
        raise ValueError("needle drift")
    return Needle([user(content)], ids, original.expected, at)


def score(codec, sample, kv, log):
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    if [r["fusion"] for r in rows if "fusion" in r] != ["post"]:
        raise ValueError("expected repaired DFly post-norm fusion")
    meta, peak = rows[0], rows[-1]
    result, = [r for r in rows if r.get("mode") == "adaptive"]
    expected = dict(capacity=len(sample.ids)+32, cold_format="mixedbit", kv=kv, cores=9,
                    overlap=0, greedy="device", profile="global", topology="A0", vram_cascade=0)
    limit = 57 << 30
    if (any(meta.get(k) != v for k, v in expected.items()) or not meta["chunk"]
            or meta["host_limit"] != limit or not 0 < meta["host_charge"] <= limit
            or result["bulk_rows"] != len(sample.ids)
            or result["bulk_chunks"] != math.ceil(len(sample.ids)/meta["chunk"])
            or not 0 < result["prefill_us"] < math.inf
            or not 0 < peak["maxrss_KiB"]*1024 < limit or peak["samples"] < 2
            or len(peak["vram_peak_bytes"]) != 2 or min(peak["vram_peak_bytes"]) <= 0):
        raise ValueError("wrong configuration, partial prefill or invalid memory sample")
    tokens = result["tokens"]
    if (not 1 <= len(tokens) <= 32 or result["decoded"] != len(tokens)-1
            or any(not isinstance(t, int) or not 0 <= t < 120832 for t in tokens)
            or 120025 in tokens[:-1] or (len(tokens) < 32 and tokens[-1] != 120025)):
        raise ValueError("partial answer")
    if tokens[-1] == 120025:
        tokens = tokens[:-1]
    answer = codec.tok.decode(tokens, skip_special_tokens=False)
    return dict(kv=kv, answer=answer, recalled=sample.correct(answer), load_s=meta["load_s"],
                warm_ttft_s=result["prefill_us"]/1e6, host_charge=meta["host_charge"], **peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capacity", type=int, choices=(32768, 131072))
    parser.add_argument("depth", type=int, choices=DEPTHS)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--kv", choices=("bf16", "q8_0"))
    args = parser.parse_args()
    codec = Codec(args.model)
    sample = case(codec, args.capacity, args.depth)
    report = dict(capacity=args.capacity, depth=args.depth, tokens=len(sample.ids),
                  offset=sample.offset, gold=sample.expected, sha256=digest(sample.ids))
    if args.log:
        if not args.kv or list(map(int, args.ids.read_text().split())) != sample.ids:
            raise ValueError("KV or input mismatch")
        report.update(score(codec, sample, args.kv, args.log))
    else:
        with args.ids.open("x", encoding="ascii") as f:
            print(*sample.ids, file=f)
    print(json.dumps(report, allow_nan=False))
    return int(report.get("recalled") is False)


if __name__ == "__main__":
    raise SystemExit(main())
