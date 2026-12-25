"""Audit L7 'target MODEL check N ID...' JSONL. Never infer acceptance from text."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from .prompts import digest

ROOT = Path(__file__).resolve().parents[1]
EOS = 120025
LOCK = "/mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py"


class Mismatch(ValueError):
    def __init__(self, index):
        super().__init__(f"greedy divergence at output index {index}")
        self.index = index


def ratio(a, b):
    return a / b if b else None


def first_diff(a, b):
    return next((i for i in range(max(len(a), len(b))) if i >= min(len(a), len(b)) or a[i] != b[i]), None)


def counter(value):
    if type(value) is not int or value < 0:
        raise ValueError("negative or non-integer counter")
    return value


def duration(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid timer")
    return value


def _summary(summary, cap):
    ids = summary["tokens"]
    if (
        not 0 < len(ids) <= cap
        or any(type(i) is not int or not 0 <= i < 120832 for i in ids)
        or EOS in ids[:-1]
        or (len(ids) < cap and ids[-1] != EOS)
        or len(ids) - 1 != summary["decoded"]
    ):
        raise ValueError("invalid output IDs, truncation or EOS")
    wall = duration(summary["wall_us"])
    if len(ids) > 1 and wall == 0:
        raise ValueError("missing decode clock")
    return {
        "rounds": counter(summary["rounds"]),
        "C": len(ids) - 1,
        "wall_us": wall,
        "prefill_us": duration(summary["prefill_us"]),
        "cold_bytes": counter(summary["cold_bytes"]),
        "decode_tok_s": ratio(1e6 * (len(ids) - 1), wall) if len(ids) > 1 else None,
    }


def analyze(serial, spec, rounds, prompt_len, cap):
    diff = first_diff(serial["tokens"], spec["tokens"])
    if diff is not None:
        raise Mismatch(diff)
    base, run = _summary(serial, cap), _summary(spec, cap)
    if base["rounds"] != base["C"] or run["rounds"] != len(rounds):
        raise ValueError("missing rounds")
    tokens = spec["tokens"]
    cascade = spec.get("mode") == "cascade"
    progress = cold = screened = pruned = 0
    trace = []
    for r in rounds:
        target, draft = r["target"], r.get("draft")
        width = counter(r["width"])
        budget = counter(r.get("budget", width))
        slot, sibling, hit = r.get("leaf_slot", -1), r.get("sibling", -1), r.get("leaf_hit", 0)
        beam = r.get("beam", 1)
        proposed = counter(r.get("proposed_rows", budget - (slot != -1)))
        cut = counter(r.get("pruned_rows", 0))
        if (
            type(slot) is not int or type(sibling) is not int or type(hit) is not int or hit not in (0, 1)
            or beam not in (1, 2, 4)
            or not 1 <= width <= budget <= min(8, cap - progress - 1)
            or proposed != budget - (slot != -1)
            or not 0 <= cut < proposed or (cut and not cascade)
            or width != proposed - cut + hit
            or (slot == -1 and (sibling != -1 or hit))
            or (slot != -1 and (slot not in (0, 1) or slot >= budget - 2 or beam == 1
                                or not draft or not 0 <= sibling < 120000))
        ):
            raise ValueError("invalid beam or verifier budget")
        if cascade:
            if "proposed_rows" not in r or "pruned_rows" not in r or (not draft and proposed > 1):
                raise ValueError("missing cascade trace")
            duration(r["screen_us"])
            screened += proposed > 1
            pruned += cut
        # A live sibling adds one prediction after the committed main prefix.
        # Dead siblings never reach the verifier or count towards Q.
        q = width - 1
        primary = q - hit
        submitted = draft if draft is not None else r.get("suffix", [])
        if (
            len(submitted) < primary
            or width != len(target)
            or r["pos"] != prompt_len + progress
            or r["anchor"] != tokens[progress]
            or (draft is None and len(submitted) != primary)
            or (draft is not None and len(draft) != 7)
        ):
            raise ValueError("inconsistent round position, anchor or verification width")
        if any(type(i) is not int or not 0 <= i < 120832 for i in target) or any(
            type(i) is not int or not 0 <= i < 120832 or i in (EOS, 120002, 120120, 120124)
            for i in submitted[:primary]
        ):
            raise ValueError("invalid target or submitted proposal")
        accepted = 0
        while accepted < primary and submitted[accepted] == target[accepted]:
            accepted += 1
        if slot != -1:
            # The bonus after the last surviving proposal is not a fork.
            reachable = slot < primary and accepted == slot
            if submitted[slot] == sibling or hit != (reachable and target[slot] == sibling):
                raise ValueError("inconsistent sibling verification")
            accepted += hit
        c = accepted + 1
        if c != r["commit"] or tokens[progress + 1 : progress + 1 + c] != target[:c]:
            raise ValueError("commit does not follow the verified prefix")
        progress += c
        cold += counter(r["cold_bytes"])
        row = {
            "pos": r["pos"],
            "Q": q,
            "V_exec": width,
            "A": accepted,
            "C": c,
            "draft_slots": 7 if draft is not None else 0,
            "cold_bytes": r["cold_bytes"],
            "beam": beam,
            "budget": budget,
            "pruned_rows": cut,
            "leaf_slot": slot,
            "leaf_hit": hit,
            "rejected_at": accepted if accepted < primary and not hit and target[accepted] != EOS else None,
            "eos": tokens[progress] == EOS,
        }
        for k in ("draft_us", "verify_us", "round_us", "sync_us"):
            row[k] = duration(r[k])
        for k in ("copy_bytes", "U_l", "m_e"):
            if k in r:
                row[k] = r[k]
        trace.append(row)
    if cascade and (counter(spec["pruned_rows"]) != pruned or counter(spec["screen_rounds"]) != screened
                    or counter(spec["screen_d2h_bytes"]) != 4 * screened):
        raise ValueError("inconsistent cascade summary")
    if progress != run["C"] or cold != run["cold_bytes"]:
        raise ValueError("commits/cold bytes disagree with summary")
    # A committed block arrives as a burst. These are round timers, not wire ITL.
    intervals = [t for r in trace for t in [r["round_us"]] + [0.0] * (r["C"] - 1)]
    run.update(
        trace=trace,
        commit_gap_us_p50_p95=(np.percentile(intervals, [50, 95]).tolist() if intervals else None),
    )
    return {
        "serial": base,
        "dfly": run,
        "output_ids_digest": digest(tokens),
        "stop": "eos" if tokens[-1] == EOS else "length",
    }


def aggregate(results):
    """Micro-averages across rounds. K1 contributes to progress, not to A/Q."""
    data = [r["dfly"] for r in results]
    trace = [e for r in data for e in r["trace"]]
    q, a, c, v = [sum(r[key] for r in trace) for key in ("Q", "A", "C", "V_exec")]
    verified = [r for r in trace if r["Q"]]
    wall = sum(r["wall_us"] for r in data)
    cold = sum(r["cold_bytes"] for r in data)
    serial = sum(r["serial"]["wall_us"] for r in results)
    request_wall = wall + sum(r["prefill_us"] for r in data)
    return {
        "requests": len(data),
        "rounds": len(trace),
        "Q": q,
        "A": a,
        "C": c,
        "V_exec": v,
        "model_rps": ratio(1e6 * len(data), request_wall),
        "AL": ratio(c, len(trace)),
        "acceptance": ratio(a, q),
        "verify_only_AL": ratio(sum(r["C"] for r in verified), len(verified)),
        "A_hist": [sum(r["A"] == i for r in verified) for i in range(8)],
        "target_only": sum(not r["draft_slots"] for r in trace),
        "censored": sum(bool(r["draft_slots"]) and not r["Q"] for r in trace),
        "draft_slots": sum(r["draft_slots"] for r in trace),
        "cold_bytes": cold,
        "cold_per_commit": ratio(cold, c),
        "serial_cold_bytes": sum(r["serial"]["cold_bytes"] for r in results),
        "decode_us": wall,
        "decode_tok_s": ratio(c * 1e6, wall) if c else None,
        "serial_tok_s": ratio(c * 1e6, serial) if c else None,
        "speedup": ratio(serial, wall) if c else None,
    }


def parse(lines, prompt_len, cap, exit_code=0):
    events = [json.loads(line) for line in lines if line.strip().startswith("{")]
    (serial,) = [e for e in events if e.get("mode") == "serial"]
    (spec,) = [e for e in events if e.get("mode") in ("adaptive", "full", "cascade")]
    result = analyze(serial, spec, [e for e in events if "commit" in e], prompt_len, cap)
    if exit_code or [e["matched"] for e in events if "matched" in e] != [len(spec["tokens"])]:
        raise ValueError("target failed or missing matched count")
    for event in events:
        for key in ("load_s", "experts", "capacity", "vram_peak_bytes", "min_available_bytes"):
            if key in event:
                result[key] = event[key]
    return result


def live(target, model, ids, cap):
    # Check both before and inside the existing lock. Refuse to relax the watchdog.
    idle = 'source "$1" && idle'
    guard = str(ROOT / "engine/core/gpu_idle.sh")
    if subprocess.run(["bash", "-c", idle, "preflight", guard], check=False).returncode:
        raise BlockingIOError("no valid idle samples for both GPUs")
    command = [
        "python3",
        LOCK,
        "--owner",
        "L11-vit-and-bench-suite",
        "--",
        "timeout",
        "30s",
        "bash",
        "-c",
        idle + ' || exit 75; shift; exec "$@"',
        "locked",
        guard,
        str(Path(target).resolve()),
        str(model),
        "check",
        str(cap),
        *map(str, ids),
    ]
    env = os.environ.copy()
    rocm = "/mnt/z/aiproject/qwen4-infra2/rocm102"
    for key, directory in (("PATH", "bin"), ("LD_LIBRARY_PATH", "lib")):
        env[key] = os.pathsep.join(filter(None, (f"{rocm}/{directory}", env.get(key))))
    run = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False, env=env)
    if run.returncode in (75, 124):
        raise BlockingIOError(f"GPU guard/watchdog exit {run.returncode}")
    return parse(run.stdout.splitlines(), len(ids), cap, run.returncode)


def replay():
    """L7 retained one token array after its own serial check. Not a fresh parity run."""
    path = ROOT / "control/ledger/L7-spec-e2e-and-sync-kill.json"
    s = json.loads(path.read_bytes())["speculation"]
    for name in s["groups"]["final"] + s["groups"]["extra"]:
        r = s["runs"][name]
        rounds = []
        for values in r["rounds"]:
            row = dict(zip(s["round_columns"], values, strict=True))
            row.update(target=row["target_argmax"], draft=row["draft_ids"])
            for k in ("draft", "verify", "round", "sync"):
                row[k + "_us"] = row[k + "_ms"] * 1000
            rounds.append(row)
        ids = s["prompts"][r["prompt"]]["ids"]
        yield (
            name,
            analyze(
                dict(r["serial"], tokens=r["tokens"]),
                dict(r["adaptive"], tokens=r["tokens"]),
                rounds,
                len(ids),
                r["matched"],
            ),
        )
