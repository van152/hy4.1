"""Wave 17 paired confirmation. No deployment or production flag edits.

  python -m bench.ab_runner presets
  python -m bench.ab_runner plan config.json > plan.json
  python -m bench.ab_runner run plan.json p0.json legs.jsonl -- ./approved-reload-adapter
  python -m bench.ab_runner score plan.json legs.jsonl quality.json review.json

JSON contract (see test_ab_runner.py for a complete synthetic fixture):
* config: preset, mode (speed/memory), domain (code/math/zh/en/chat/all),
  blocks, seed, scope, boot, oid, artifacts_sha256 (frozen build/model/inputs/
  settings), deadline_ns (absolute monotonic on this boot), slots [G0,VII],
  owners [A,B SHA256], cases [{id,domain,ids},...]. Optional base overrides.
  Supply 2 pilot + 2 pre A/A + n scored + 2 post A/A blocks, x,y per
  block in execution order. Five-domain scored cycles follow DOMAINS.
* P0 and final independent review are external supervisor attestations.
  The runner does not grant GPU access, infer RAS/affinity from benchmark
  speed or provide a process-tree/lock supervisor. Only run within that
  supervisor. Each fresh adapter invocation reads one JSON task on stdin,
  waits for decode_at_ns after prefill (null for pilots), outputs exactly
  one JSON object as validated by check_leg, and exits AFTER owner drain.
  The adapter must enforce the task's cutoff, lock and physical scope.
  No shell, concurrent owners, replacement blocks or adaptive stopping.
* quality: plan_sha256, shadow (full-vocab paired stats for all actual
  rows), docs {domain: [{id, ...logit_stats(...)}]}, needles (raw matched
  answers). Hash-bind audited streaming reductions rather than keep two
  models or a corpus of logits in RAM. review binds the exact plan, JSONL
  and quality files and owner-specific path evidence. See check_review.
  Digests identify evidence, not signatures; trust the independent reviewer.
* Only score can return PROMOTE. A successful run is still HOLD until H.
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DOMAINS = ("code", "math", "zh", "en", "chat")
VOCAB = 120832
GIB = 1 << 30
NS = 10**9
ALPHA = 1 / 240
DRAWS = 100_000
# gate, single variable, control, treatment, speed lower bound
PRESETS = {
    "profile": (2, "profile", "global", "code", 1.10),
    "topology": (3, "topology", "A0", "B25", 1.03),
    "greedy": (4, "greedy", "host", "device", 1.005),
    "lc2": (5, "beam", 1, 2, 1.03),
    "lc4": (6, "beam", 1, 4, 1.05),
    "kv": (7, "kv", "bf16", "q8_0", 1.02),
    "hycb": (8, "cold", "W4", "HYCB", 1.05),
}
# e_inf, relative L2, top1, ordered top5, relative PPL cap, needle n, loss cap
QUALITY = {
    "lossless": (0.01, 0.0005, 1.0, 1.0, 0.001, 600, 0.01),
    "kv": (0.25, 0.012, 0.995, 0.97, 0.005, 300, 0.02),
    "hycb": (0.50, 0.020, 0.99, 0.93, 0.01, 200, 0.03),
}
PATH_CHECKS = {
    "profile": ("train_only_orders", "same_slots", "teacher_replay"),
    "topology": ("same_rank_caps", "owner_tail_bridge_payload"),
    "greedy": ("k1_to_8", "single_k8_64B", "exact_argmax_score", "ties_signed_zero_nan", "full_trace"),
    "lc2": ("candidate_order_confidence", "rollback", "paid_costs"),
    "lc4": ("candidate_order_confidence", "rollback", "paid_costs"),
    "kv": ("dsa_only", "same_rows_no_reinvest"),
    "hycb": ("hot_byte_identity", "native_m1_to_8", "no_w4_shadow", "screen_60s"),
}


class Verdict(Exception):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


def require(ok, reason, status="REJECT"):
    if not ok:
        raise Verdict(status, reason)


def uint(x, minimum=0):
    require(type(x) is int and x >= minimum, "invalid integer counter")
    return x


def number(x, minimum=0):
    require(type(x) in (int, float) and math.isfinite(x) and x >= minimum, "invalid measurement")
    return x


def name(x):
    require(type(x) is str and x.strip(), "empty identifier")
    return x


def sha(x, length=64):
    require(
        type(x) is str and len(x) == length and all(c in "0123456789abcdef" for c in x),
        "missing evidence digest",
        "BLOCKED",
    )
    return x


def dumps(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def loads(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    obj = json.loads(raw, object_pairs_hook=unique)
    dumps(obj)  # also rejects overflow such as 1e999
    return obj


def flags(obj, keys, status="BLOCKED"):
    for key in keys:
        require(obj.get(key) is True, key + " not proven", status)


def tokens(values):
    require(
        type(values) is list and all(type(t) is int and 0 <= t < VOCAB for t in values), "invalid token IDs"
    )
    return values


def make_plan(config):
    c = config
    gate, field, control, candidate, rate = PRESETS[c["preset"]]
    n, seed, domain = uint(c["blocks"]), uint(c["seed"]), c["domain"]
    require(domain in (*DOMAINS, "all") and (gate != 2 or domain == "code"), "invalid scope")
    multi = domain == "all"
    require(
        (n >= 25 and n % 5 == 0) if multi else (n >= 16 and n % 2 == 0),
        "need complete five-domain cycles or adjacent pairs at fixed n",
        "HOLD",
    )
    if c["mode"] == "memory":
        require(gate in (7, 8), "no memory endpoint for preset")
        rate = 0.98 if gate == 7 else 0.97
    else:
        require(c["mode"] == "speed", "unknown endpoint")
    name(c["boot"])
    name(c["scope"])
    sha(c["oid"], 40)
    sha(c["artifacts_sha256"])
    uint(c["deadline_ns"], 1)
    require(
        type(c["slots"]) is list and len(c["slots"]) == 2 and 0 < sum(uint(v) for v in c["slots"]) < 41 * 512,
        "invalid slots",
    )
    if gate == 3:
        require(c["slots"][0] <= 24 * 512 and c["slots"][1] <= 17 * 512, "B25 slots exceed owner layers")
    own_a, own_b = map(sha, c["owners"])
    require((own_a != own_b) == (gate in (2, 3)), "owner is not isolated")
    base = {
        "topology": "A0",
        "profile": "global",
        "kv": "fp32",
        "cold": "W4",
        "greedy": "host",
        "draft": gate in (5, 6),
        "beam": 1,
        "swap": False,
        "overlap": False,
        "cascade": False,
        "cores": 9,
        "reuse": False,
        "pre_norm": False,
        "sampling": False,
        "output_cap": 17,
    }
    choices = {
        "topology": ("A0", "B25"),
        "profile": ("global", "code"),
        "kv": ("fp32", "bf16", "q8_0"),
        "greedy": ("host", "device"),
        "draft": (True, False),
    }
    for k, v in c.get("base", {}).items():
        require(
            k != field and k in choices and v in choices[k] and type(v) is type(choices[k][0]),
            "unsupported or confounded base flag",
        )
        base[k] = v
    require(
        (gate != 3 or base["greedy"] == "host") and (gate not in (5, 6) or base["draft"]),
        "invalid comparison base",
    )
    arms = {
        ab: dict(base, **{field: value}, slots=c["slots"], owner_sha256=owner)
        for ab, value, owner in zip("AB", (control, candidate), (own_a, own_b))
    }
    require(len(c["cases"]) == 2 * (n + 6), "incomplete or extra cohort", "HOLD")
    rng = random.Random(seed)
    schedule, ids, prompts = [], set(), set()
    for i, phase in enumerate(["pilot"] * 2 + ["pre"] * 2 + ["score"] * n + ["post"] * 2):
        bit = rng.getrandbits(1) if phase == "score" else i % 2
        x, y = c["cases"][2 * i : 2 * i + 2]
        d = x["domain"]
        require(d in DOMAINS and y["domain"] == d and (multi or d == domain), "wrong stratum")
        if multi and phase == "score":
            require(d == DOMAINS[(i - 4) % 5], "incomplete time cycle")
        for case in (x, y):
            prompt = tuple(tokens(case["ids"]))
            require(
                48 <= len(prompt) <= 192 and name(case["id"]) not in ids and prompt not in prompts,
                "invalid or reused prompt",
            )
            ids.add(case["id"])
            prompts.add(prompt)
        for slot, label in enumerate("BAAB" if bit else "ABBA"):
            arm = "A" if phase in ("pre", "post") else label
            case = 2 * i + slot // 2
            schedule.append(
                {
                    "block": i,
                    "phase": phase,
                    "slot": slot,
                    "bit": bit,
                    "label": label,
                    "arm": arm,
                    "domain": d,
                    "case": case,
                    "input_sha256": digest(dumps(c["cases"][case]).encode()),
                }
            )
    data = {
        "protocol": "wave17-reload-v1",
        "config": c,
        "gate": gate,
        "arms": arms,
        "schedule": schedule,
        "speed_floor": rate,
        "itg_cap": 1.25 if gate in (5, 6) else 1.10,
        "ttft_cap": 1.10,
        "bootstrap_seed": 17000 + gate,
        "draws": DRAWS,
        "alpha": ALPHA,
    }
    return dict(data, sha256=digest(dumps(data).encode()))


def read_plan(path):
    plan = loads(path.read_bytes())
    require(dumps(plan) == dumps(make_plan(plan["config"])), "plan mismatch")
    return plan


def quantile(values, p):
    return float(values[max(0, math.ceil(p * len(values)) - 1)])


def interval(values):
    require(np.isfinite(values).all(), "nonfinite resample")
    z = np.sort(values)
    return {
        "ci95": [quantile(z, 0.025), quantile(z, 0.975)],
        "lower": quantile(z, ALPHA),
        "upper": quantile(z, 1 - ALPHA),
    }


def interval_pair(point, primary, temporal):
    a, b = interval(primary), interval(temporal)
    return {
        "point": float(point),
        "primary": a,
        "temporal": b,
        "lower": min(a["lower"], b["lower"]),
        "upper": max(a["upper"], b["upper"]),
    }


def resamples(n, multi, seed, draws=DRAWS):
    """Match Wave 17 reference RNG. Each column indexes a complete four-leg block."""
    rng = random.Random(seed)

    def choices(k, size):
        return np.fromiter(
            (rng.randrange(k) for _ in range(size * draws)), np.int32, count=size * draws
        ).reshape(draws, size)

    if multi:
        cycles = n // 5
        primary = choices(cycles, n) * 5 + np.repeat(np.arange(5), cycles)
        temporal = (choices(cycles, cycles)[:, :, None] * 5 + np.arange(5)).reshape(draws, n)
    else:
        primary = choices(n, n)
        starts = choices(n, n // 2)
        temporal = np.stack((starts, (starts + 1) % n), axis=2).reshape(draws, n)
    return primary, temporal


def sign_test(delta, seed):
    """One-sided randomization test on block decode wall, not token rates."""
    d = np.asarray(delta, np.float64)
    n = len(d)
    exact = n == 16
    trials = 1 << n if exact else 131071
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, trials, 4096):
        size = min(trials - start, 4096)
        if exact:
            flip = (np.arange(start, start + size)[:, None] >> np.arange(n)) & 1
        else:
            flip = rng.integers(2, size=(size, n), dtype=np.int8)
        extreme += int(np.count_nonzero((flip * d).sum(axis=1) <= 0))
    return extreme / trials if exact else (1 + extreme) / (1 + trials)


def paired_bootstrap(rows, gate=1, multi=False, draws=DRAWS):
    """rows in time order: (C_A,T_A,C_B,T_B). All rate estimands are ratios of sums."""
    data = np.asarray(rows, np.float64)
    if (
        data.shape != (len(rows), 4)
        or not len(rows)
        or len(rows) % (5 if multi else 2)
        or not np.isfinite(data).all()
        or data.min() <= 0
    ):
        raise ValueError("invalid paired blocks")

    def ratio(values):
        ca, ta, cb, tb = values.T
        return (cb / tb) / (ca / ta)

    samples = resamples(len(rows), multi, 17000 + gate, draws)
    return interval_pair(ratio(data.sum(axis=0)), *(ratio(data[s].sum(axis=1)) for s in samples))


def cp_upper(k, n):
    """One-sided Clopper-Pearson via monotone binomial CDF inversion in log space."""
    require(0 <= uint(k) <= uint(n, 1), "invalid binomial count")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)
    j = np.arange(k + 1)
    logcomb = np.array(
        [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(k + 1)]
    )
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        if p == 1:
            break
        prob = np.exp(logcomb + j * math.log(p) + (n - j) * math.log1p(-p)).sum()
        if prob > ALPHA:
            lo = p
        else:
            hi = p
    return hi


def logit_stats(a, b, labels=None):
    """Reduce aligned full-vocab label rows (or shadow rows) in bounded FP64 scratch."""
    require(
        a.shape == b.shape and a.ndim == 2 and a.shape[1] == VOCAB and len(a), "missing full-vocabulary row"
    )
    if labels is not None:
        labels = np.asarray(labels)
        require(
            labels.shape == (len(a),)
            and labels.dtype.kind in "iu"
            and labels.min() >= 0
            and labels.max() < VOCAB,
            "bad next-token labels",
        )
    result = {"rows": len(a), "top1": 0, "ordered_top5": 0, "linf": 0.0, "l2": 0.0}
    nll = [0.0, 0.0]
    for i in range(0, len(a), 8):
        x, y = (np.asarray(z[i : i + 8], np.float64) for z in (a, b))
        require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite logit")
        diff = y - x
        rel = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
        result["linf"] = max(result["linf"], float(np.max(abs(diff))))
        result["l2"] = max(result["l2"], float(rel.max()))
        # Stable descending order on the *whole* vocabulary retains low IDs at ties.
        u, v = (np.argsort(-z, axis=1, kind="stable")[:, :5] for z in (x, y))
        result["top1"] += int((u[:, 0] == v[:, 0]).sum())
        result["ordered_top5"] += int((u == v).all(axis=1).sum())
        if labels is not None:
            for j, z in enumerate((x, y)):
                norm = z - z.max(axis=1, keepdims=True)
                label = norm[np.arange(len(z)), labels[i : i + len(z)]]
                nll[j] += float((np.log(np.exp(norm).sum(axis=1)) - label).sum())
    if labels is not None:
        result.update(nll_a=nll[0], nll_b=nll[1])
    return result


def check_logits(row, kind):
    linf, l2, *_ = QUALITY[kind]
    n = uint(row["rows"], 1)
    require(number(row["linf"]) <= linf and number(row["l2"]) <= l2, "logit error")
    require(uint(row["ordered_top5"]) <= uint(row["top1"]) <= n, "bad ordered Top-5 count")
    if kind == "lossless":
        require(row["ordered_top5"] == n, "ordered Top-5 mismatch")
    return n


def doc_gate(docs, kind, seed, exclude):
    _, _, top1, top5, delta, *_ = QUALITY[kind]
    rng = np.random.default_rng(seed)
    used = set(exclude)
    report = {}
    for d in DOMAINS:
        rows = docs[d]
        require(len(rows) >= 40, d + ": insufficient PPL documents", "HOLD")
        values = []
        for r in rows:
            require(
                name(r["id"]) not in used and check_logits(r, kind) == 256, "duplicate or incomplete PPL doc"
            )
            used.add(r["id"])
            values.append([number(r["nll_a"]), number(r["nll_b"]), r["top1"], r["ordered_top5"]])
        x = np.asarray(values, np.float64) / 256
        means = x.mean(axis=0)
        x[:, 1] -= x[:, 0]
        draws = np.empty((DRAWS, 3))
        for i in range(0, DRAWS, 2048):
            sub = draws[i : i + 2048]
            indices = rng.integers(len(rows), size=(len(sub), len(rows)))
            sub[:] = x[indices, 1:].mean(axis=1)
        ci, one, five = map(interval, draws.T)
        require(one["lower"] >= top1 and five["lower"] >= top5, d + ": ordered top gate")
        require(
            ci["upper"] <= math.log1p(delta) and (kind != "lossless" or ci["lower"] >= -math.log1p(delta)),
            d + ": delta PPL",
        )
        pa, pb = map(math.exp, means[:2])
        report[d] = {
            "docs": len(rows),
            "ppl_a": pa,
            "ppl_b": pb,
            "diff": pb - pa,
            "delta_pct": 100 * math.expm1(means[1] - means[0]),
            "log_ratio": ci,
            "top1": one,
            "ordered_top5": five,
        }
    return report


def needle_gate(rows, kind):
    minimum, loss_limit = QUALITY[kind][-2:]
    groups = {
        (cap, depth, variant): {}
        for cap in (32768, 131072)
        for depth in (10, 50, 90)
        for variant in ("positive", "changed", "absent")
    }
    for r in rows:
        cap, depth, variant = uint(r["cap"]), uint(r["depth"]), r["variant"]
        key = cap, depth, variant
        require(key in groups and uint(r["tokens"]) == cap - 32, "wrong needle capacity")
        cell = groups[key]
        doc, gold = name(r["id"]), name(r["gold"])
        require(doc not in cell and gold == gold.strip(), "duplicate needle or malformed gold")
        a, b = r["a"], r["b"]
        require(type(a) is str and type(b) is str, "missing needle answer")
        if variant == "absent":
            require(gold == "NOT_FOUND" and r["offset"] is None, "invalid absent reference")
        else:
            require(
                gold != "NOT_FOUND"
                and abs(uint(r["offset"]) - round((cap - 32) * depth / 100)) <= 0.01 * (cap - 32),
                "needle offset",
            )
            if variant == "changed":
                require(name(r["old"]) != gold and b.strip() != r["old"], "stale needle answer")
        if kind == "lossless":
            require(a == b, "lossless needle mismatch")
        cell[doc] = (a.strip() == gold, b.strip() == gold)
    report = {}
    for key, cell in groups.items():
        n = len(cell)
        require(n >= minimum, f"{key}: insufficient needles", "HOLD")
        both, lost, gained, neither = [
            sum(v == pair for v in cell.values())
            for pair in ((True, True), (True, False), (False, True), (False, False))
        ]
        floor = 0.95 if key[-1] == "absent" else 0.90
        la, lb = 1 - cp_upper(gained + neither, n), 1 - cp_upper(lost + neither, n)
        upper = cp_upper(lost, n)
        require(
            min(la, lb) >= floor and upper <= loss_limit and (kind != "lossless" or not lost),
            f"{key}: needle recall/loss",
        )
        report["/".join(map(str, key))] = {
            "n": n,
            "both": both,
            "lost": lost,
            "gained": gained,
            "neither": neither,
            "lower_a": la,
            "lower_b": lb,
            "upper_loss": upper,
        }
    return report


def memory_gate(m, plan, arm):
    """Bytes, not GiB approximations or summed free space across devices."""
    flags(m, ("controllers_complete", "peak_crosschecked"))
    require(uint(m["swap"]) == uint(m["events"]) == 0, "swap or memory events", "STOP")
    cap = uint(m["configured"], 1)
    limit = min(uint(m["limit"], 1), cap)
    require(
        uint(m["charge"], 1) <= limit
        and cap <= 57 * GIB
        and uint(m["peak"], 1) <= limit
        and uint(m["mem_available"]) >= 2 * GIB,
        "host memory cap",
    )
    require(isinstance(m["ancestors"], list), "missing ancestor checks")
    for a in m["ancestors"]:
        require(
            uint(a["current"]) + uint(a["increment"]) <= uint(a["max"], 1) and limit <= a["max"],
            "ancestor limit",
        )
    require(type(m["gpus"]) is list and len(m["gpus"]) == 2, "missing GPU")
    for gpu in m["gpus"]:
        total, used = uint(gpu["total"], 1), uint(gpu["used"])
        free = min(uint(gpu["hip_free"], 1), total - used)
        reserve = 768 << 20
        require(
            gpu["hip_free"] <= total
            and uint(gpu["planned"], 1) + reserve <= free
            and 0 < uint(gpu["allocated_peak"]) <= uint(gpu["physical_peak"]) <= total
            and reserve <= uint(gpu["ready_min_free"]) <= total
            and gpu["physical_peak"] >= used,
            "device reserve or peak",
        )
    if plan["gate"] == 8:
        count = 41 * 512 - sum(plan["config"]["slots"])
        panel = 3649536 if arm == "A" else 2379008
        require(
            uint(m["panel_bytes"]) == panel and count * panel <= uint(m["arena_bytes"]) <= m["charge"],
            "wrong cold geometry",
        )
        if arm == "B" and plan["config"]["mode"] == "memory":
            require(limit - m["peak"] >= GIB, "insufficient HYCB peak margin", "HOLD")
    if plan["gate"] == 7:
        require(
            len(m["dsa_rows"]) == 12 and all(uint(v, 1) for v in m["dsa_rows"]) and uint(m["kv_bytes"], 1),
            "missing DSA allocation",
        )


def thermal(t):
    flags(t, ("exclusive", "unthrottled", "io_accounted"), "HOLD")
    require(
        number(t["external_cores"]) <= 0.45
        and number(t["external_MB_s"]) <= 20
        and number(t["psi_full_pct"]) <= 1,
        "external interference",
        "HOLD",
    )
    for key, count in (("temps", 3), ("clocks", 11)):
        require(len(t[key]) == count and all(number(x) > 0 for x in t[key]), "missing thermal probes")


def check_pair(plan, a, b, aa):
    ta, tb = a["thermal"], b["thermal"]
    require(
        all(abs(x - y) <= gap for x, y, gap in zip(ta["temps"], tb["temps"], (3, 2, 2)))
        and all(max(x, y) / min(x, y) <= 1.05 for x, y in zip(ta["clocks"], tb["clocks"])),
        "paired temperature or clock drift",
        "HOLD",
    )
    ma, mb = a["memory"], b["memory"]
    if aa or plan["gate"] not in (7, 8):
        require(a["output_ids"] == b["output_ids"] and a["stop"] == b["stop"], "greedy/EOS mismatch")
    if plan["gate"] == 2:
        require(a["teacher_total"] == b["teacher_total"], "teacher replay mismatch")
    if plan["gate"] == 7:
        require(ma["dsa_rows"] == mb["dsa_rows"], "changed physical DSA rows")
        if not aa and plan["config"]["mode"] == "memory":
            require(ma["kv_bytes"] - mb["kv_bytes"] >= 480 * sum(ma["dsa_rows"]), "KV saving", "HOLD")


def check_rounds(result, arm):
    """No leaf swap or cascade in these seven comparisons. h=0, V=m."""
    output = tokens(result["output_ids"])
    require(
        0 < len(output) <= 17
        and 120025 not in output[:-1]
        and result["stop"] == ("eos" if output[-1] == 120025 else "length"),
        "invalid EOS",
    )
    progress = 0
    for r in result["rounds"]:
        target, proposed = tokens(r["target"]), tokens(r["proposed"])
        v = len(target)
        require(
            1 <= v <= min(8, 16 - progress)
            and len(proposed) == v - 1
            and r["anchor"] == output[progress]
            and uint(r["m"]) == v
            and uint(r["h"]) == 0,
            "invalid verifier width/anchor",
        )
        accepted = 0
        while accepted < v - 1 and target[accepted] == proposed[accepted]:
            accepted += 1
        commit = accepted + 1
        require(
            uint(r["commit"]) == commit and output[progress + 1 : progress + 1 + commit] == target[:commit],
            "invalid accepted prefix",
        )
        require(
            type(r["paid"]) is bool
            and (not r["paid"] or arm["draft"])
            and uint(r["beam"]) == (arm["beam"] if r["paid"] else 1),
            "wrong beam path",
        )
        require(
            uint(r["head_bytes"]) == v * (8 if arm["greedy"] == "device" else 4 * VOCAB),
            "head transfer mismatch",
        )
        uint(r["cold_bytes"])
        progress += commit
    require(progress == len(output) - 1, "incomplete commits")
    require(
        progress == 16, "short decode", "HOLD" if arm["cold"] == "HYCB" or arm["kv"] == "q8_0" else "REJECT"
    )
    require(
        type(result["itg_us"]) is list
        and 1 <= len(result["itg_us"]) <= 16
        and all(number(t) > 0 for t in result["itg_us"]),
        "missing visible burst intervals",
    )


def check_leg(plan, task, record):
    require(dumps(record["task"]) == dumps(task), "leg identity, order or schedule mismatch")
    result = record["result"]
    flags(result, ("healthy", "drained"), "STOP")
    require(type(record["exit_code"]) is int and record["exit_code"] == 0, "adapter error", "HOLD")
    flags(result, ("ready", "reset", "normal", "settled", "path_verified", "warmed"))
    require(
        dumps(result["actual"]) == dumps(task["expected"])
        and result["boot"] == plan["config"]["boot"]
        and result["task_sha256"] == digest(dumps(task).encode()),
        "readback or input mismatch",
    )
    memory_gate(result["memory"], plan, task["arm"])
    thermal(result["thermal"])
    check_rounds(result, task["expected"])
    if plan["gate"] == 2:
        require(uint(result["teacher_hits"]) <= uint(result["teacher_total"], 1), "bad teacher hits")
    start, end = uint(record["started_ns"]), uint(record["finished_ns"])
    decode, us = uint(result["decode_start_ns"]), number(result["decode_us"])
    require(
        us > 0
        and start <= decode
        and decode + us * 1000 <= end
        and 0 < number(result["ttft_us"]) <= (decode - start) / 1000
        and number(result["load_us"]) <= (decode - start) / 1000,
        "invalid wall boundaries",
    )
    require(
        task["slot_start_ns"] <= start <= task["slot_start_ns"] + NS // 10 and end <= task["cutoff_ns"],
        "slot overrun",
        "HOLD",
    )
    at = task["decode_at_ns"]
    if at is not None:
        require(abs(decode - at) <= NS // 10, "missed decode grid", "HOLD")
    return result


def campaign(plan, p0, exchange):
    """Same state machine for execution and independent transcript replay."""
    c = plan["config"]
    require(p0["plan_sha256"] == plan["sha256"], "P0 belongs to another plan")
    flags(p0, ("ras", "idle", "cpu_9c_240", "affinity", "scope_ready", "artifacts", "supervised"))
    sha(p0["evidence_sha256"])
    start = uint(p0["start_ns"], 1)
    deadline = c["deadline_ns"]
    require(0 < deadline - start <= 7200 * NS, "invalid absolute window", "HOLD")
    pilot = [0.0, 0.0, 0.0]
    reserve = 180 * NS
    blocks, pair = [], {}
    caps = None
    for seq, item in enumerate(plan["schedule"]):
        if seq == 8:
            prepare, normal, drain = (math.ceil(x / NS + 0.25) * NS for x in pilot)
            stride = prepare + normal + drain
            start += NS
            require(
                start + (len(plan["schedule"]) - 8) * stride + reserve <= deadline,
                "pilot budget cannot fit fixed n and drain",
                "HOLD",
            )
        at = None if seq < 8 else start + prepare
        cutoff = min(deadline - reserve, start + 30 * NS, start + stride if seq >= 8 else deadline)
        require(cutoff > start, "no time for leg", "HOLD")
        task = dict(
            item,
            seq=seq,
            plan_sha256=plan["sha256"],
            expected=plan["arms"][item["arm"]],
            request=c["cases"][item["case"]],
            slot_start_ns=start,
            decode_at_ns=at,
            cutoff_ns=cutoff,
        )
        record = exchange(task)
        result = check_leg(plan, task, record)
        # Derive wall outside decode from the outer reload clock, not kernel timers.
        result = dict(
            result,
            case_id=task["request"]["id"],
            drain_us=(record["finished_ns"] - result["decode_start_ns"]) / 1000 - result["decode_us"],
        )
        m = result["memory"]
        current = (m["configured"], m["limit"], *(g["total"] for g in m["gpus"]))
        if caps is None:
            caps = current
        require(current == caps, "memory caps changed within campaign")
        if seq < 8:
            t = result["decode_start_ns"]
            length = result["decode_us"] * 1000
            for j, v in enumerate((t - start, length, record["finished_ns"] - t - length)):
                pilot[j] = max(pilot[j], v)
            start = record["finished_ns"]
        else:
            start += stride
        if not item["slot"]:
            blocks.append({"domain": item["domain"], "phase": item["phase"], "A": [], "B": []})
        label = item["label"]
        blocks[-1][label].append(result)
        pair[label] = result
        if item["slot"] % 2:
            check_pair(plan, pair["A"], pair["B"], item["phase"] in ("pre", "post"))
            pair.clear()
    return blocks, {
        "prepare_s": prepare // NS,
        "normal_s": normal // NS,
        "drain_s": drain // NS,
        "stride_s": stride // NS,
        "last_end_ns": record["finished_ns"],
    }


def invoke(task, command):
    start = task["slot_start_ns"]
    wait = (start - time.monotonic_ns()) / NS
    if wait > 0:
        time.sleep(wait)
    now = time.monotonic_ns()
    remaining = (task["cutoff_ns"] - now) / NS
    require(now <= start + NS // 10 and remaining > 0, "late before launch", "HOLD")
    try:
        proc = subprocess.run(
            command,
            input=dumps(task).encode() + b"\n",
            stdout=subprocess.PIPE,
            timeout=remaining,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise Verdict("STOP", "adapter timeout: supervisor must prove drain") from exc
    end = time.monotonic_ns()
    try:
        result = loads(proc.stdout)
    except (ValueError, Verdict) as exc:
        raise Verdict("STOP", "malformed adapter output; drain unproven") from exc
    return {
        "task": task,
        "started_ns": now,
        "finished_ns": end,
        "exit_code": proc.returncode,
        "result": result,
    }


def execute(plan, p0, path, command):
    require(command, "missing approved adapter", "BLOCKED")
    with path.open("x", encoding="utf-8", newline="\n") as log:
        print(dumps(p0), file=log, flush=True)

        def record(task):
            try:
                row = invoke(task, command)
            except Verdict as exc:
                print(dumps({"task": task, "status": exc.status, "error": str(exc)}), file=log, flush=True)
                raise
            print(dumps(row), file=log, flush=True)
            return row

        _, grid = campaign(plan, p0, record)
    return {
        "status": "HOLD",
        "reason": "await independent review and scoring",
        "grid": grid,
        "legs_sha256": digest(path.read_bytes()),
        "plan_sha256": plan["sha256"],
    }


def replay(plan, raw):
    records = iter(raw.splitlines())

    def read():
        line = next(records, None)
        require(line is not None, "missing leg or P0", "HOLD")
        row = loads(line)
        if "status" in row and "error" in row:
            raise Verdict("STOP" if row["status"] == "STOP" else "HOLD", row["error"])
        return row

    blocks, grid = campaign(plan, read(), lambda _: read())
    require(next(records, None) is None, "extra or replayed leg")
    return blocks, grid


def totals(blocks, arm, key):
    return np.array([sum(r[key] for r in block[arm]) for block in blocks], np.float64)


def aa_gate(blocks, gate):
    pre, post = blocks[2:4], blocks[-2:]
    aa = pre + post
    sham = totals(aa, "A", "decode_us").sum() / totals(aa, "B", "decode_us").sum()
    drift = sum(totals(pre, arm, "decode_us").sum() for arm in "AB") / sum(
        totals(post, arm, "decode_us").sum() for arm in "AB"
    )
    tolerance = 0.005 if gate == 4 else 0.02
    require(
        1 - tolerance <= sham <= 1 + tolerance and 0.95 <= drift <= 1.05, "A/A sham effect or drift", "HOLD"
    )
    return {"sham_ratio": float(sham), "post_over_pre": float(drift)}


def coverage(blocks, arm):
    runs = [r for block in blocks for r in block[arm]]
    rounds = [x for r in runs for x in r["rounds"]]
    paid = [x for x in rounds if x["paid"]]
    commits = sum(x["commit"] for x in rounds)
    verified = sum(x["m"] for x in rounds)
    widths = {}
    for v in sorted({x["m"] for x in rounds}):
        group = [x for x in rounds if x["m"] == v]
        accepted = sum(x["commit"] for x in group)
        widths[v] = {"rounds": len(group), "AL": accepted / len(group), "rejected": len(group) * v - accepted}
    return {
        "requests": len(runs),
        "commits": commits,
        "verified": verified,
        "rounds": len(rounds),
        "AL": commits / len(rounds),
        "utilization": commits / verified,
        "paid": len(paid),
        "paid_rate": len(paid) / len(rounds),
        "no_draft": len(rounds) - len(paid),
        "paid_v1": sum(r["m"] == 1 for r in paid),
        "paid_wide": sum(r["m"] >= 2 for r in paid),
        "paid_requests": sum(any(x["paid"] for x in r["rounds"]) for r in runs),
        "by_width": widths,
        "host_peak": max(r["memory"]["peak"] for r in runs),
        "cold_per_commit": sum(x["cold_bytes"] for x in rounds) / commits,
        "load_us": sum(r["load_us"] for r in runs),
        "events": sum(len(r["itg_us"]) for r in runs),
        "drain_us": sum(r["drain_us"] for r in runs),
        "slowest_id": max(runs, key=lambda r: r["decode_us"])["case_id"],
        "slowest_us": max(r["decode_us"] for r in runs),
        "tok_s": 1e6 * commits / sum(r["decode_us"] for r in runs),
    }


def tail(events, weights):
    """Exact nearest-rank p95 after repeating whole blocks, not block p95s."""
    values = np.concatenate(events)
    if values.min() == values.max():
        return np.full(len(weights), values[0])
    index = np.repeat(np.arange(len(events)), list(map(len, events)))
    order = np.argsort(values)
    values, index = values[order], index[order]
    out = np.empty(len(weights))
    for i in range(0, len(out), 1024):
        w = weights[i : i + 1024, index].cumsum(axis=1, dtype=np.int32)
        rank = (w[:, -1] * 95 + 99) // 100
        out[i : i + len(w)] = values[(w >= rank[:, None]).argmax(axis=1)]
    return out


def performance(blocks, plan):
    gate, seed = plan["gate"], plan["bootstrap_seed"]
    multi = plan["config"]["domain"] == "all"
    n = len(blocks)
    a, b = totals(blocks, "A", "decode_us"), totals(blocks, "B", "decode_us")
    # Exactly 32 commits per arm per scored block after check_rounds.
    metrics = {"speed": (a, b)}
    if gate == 2:
        hits = totals(blocks, "B", "teacher_hits") - totals(blocks, "A", "teacher_hits")
        metrics["hit_delta"] = (hits, totals(blocks, "A", "teacher_total"))

        def cold(arm):
            return np.array(
                [sum(x["cold_bytes"] for r in row[arm] for x in r["rounds"]) for row in blocks], np.float64
            )

        metrics["cold_ratio"] = (cold("B"), cold("A"))
    weights = [np.ones((1, n), np.int32)]
    for draw in resamples(n, multi, seed):
        w = np.zeros((DRAWS, n), np.int32)
        np.add.at(w, (np.arange(DRAWS)[:, None], draw), 1)
        weights.append(w)
    out = {"sign_p": sign_test(a - b, seed)}
    for key, (num, den) in metrics.items():
        require(den.min() > 0, "missing rate denominator")
        point, primary, temporal = [((w * num).sum(axis=1) / (w * den).sum(axis=1)) for w in weights]
        out[key] = interval_pair(point[0], primary, temporal)
    for key in ("itg_us", "ttft_us"):
        tails = []
        for arm in "AB":
            events = [
                np.array([t for r in block[arm] for t in (r[key] if key == "itg_us" else [r[key]])])
                for block in blocks
            ]
            tails.append([tail(events, w) for w in weights])
        point, primary, temporal = [y / x for x, y in zip(*tails)]
        out[key] = dict(
            interval_pair(point[0], primary, temporal),
            p95_a=float(tails[0][0][0]),
            p95_b=float(tails[1][0][0]),
        )
    return out


def check_review(plan, raw, evidence, review, grid):
    c = plan["config"]
    require(
        review["plan_sha256"] == plan["sha256"]
        and review["legs_sha256"] == digest(raw)
        and review["quality_sha256"] == digest(evidence),
        "review evidence binding",
    )
    flags(review, ("healthy", "drained", "lock_returned", "scope_empty"), "STOP")
    flags(
        review,
        (
            "independent",
            "same_scope_reference",
            "blind_disjoint",
            "shadow_all_branches",
            "small_gold_top1",
            "deterministic_replay",
            "rollback_eos",
            "actual_paths",
            "negative_controls",
            "p0_to_h",
            "fixed_n_once",
        ),
    )
    flags(review, PATH_CHECKS[c["preset"]])
    flags(review, ("no_long_correlation",), "HOLD")
    sha(review["evidence_sha256"])
    name(review["reviewer"])
    name(review["rollback"])
    require(grid["last_end_ns"] <= uint(review["sealed_ns"]) <= c["deadline_ns"], "absolute deadline", "HOLD")


def score(plan, raw, evidence, review):
    report = {
        "status": "BLOCKED",
        "plan_sha256": plan["sha256"],
        "gate": plan["gate"],
        "scope": plan["config"]["scope"],
        "mode": plan["config"]["mode"],
        "blocks": plan["config"]["blocks"],
        "draws": DRAWS,
        "seed": plan["bootstrap_seed"],
        "alpha": ALPHA,
        "speed_floor": plan["speed_floor"],
        "itg_cap": plan["itg_cap"],
        "ttft_cap": plan["ttft_cap"],
        "legs_sha256": digest(raw),
        "quality_sha256": digest(evidence),
    }
    try:
        require(dumps(plan) == dumps(make_plan(plan["config"])), "unfrozen plan")
        blocks, report["grid"] = replay(plan, raw)
        check_review(plan, raw, evidence, review, report["grid"])
        report.update(rollback=review["rollback"], evidence_sha256=review["evidence_sha256"])
        report["aa"] = aa_gate(blocks, plan["gate"])
        measured = blocks[4:-2]
        cov = report["coverage"] = {arm: coverage(measured, arm) for arm in "AB"}
        if plan["config"]["domain"] == "all":
            report["by_domain"] = {
                d: {arm: coverage([b for b in measured if b["domain"] == d], arm) for arm in "AB"}
                for d in DOMAINS
            }
        if plan["gate"] in (5, 6):
            r = cov["B"]
            require(
                r["paid"] >= 64 and r["paid_requests"] >= 16 and r["paid_wide"] >= 32,
                "insufficient paid beam coverage",
                "HOLD",
            )
        q = loads(evidence)
        require(q["plan_sha256"] == plan["sha256"], "quality plan mismatch")
        kind = {7: "kv", 8: "hycb"}.get(plan["gate"], "lossless")
        need = sum(x["m"] for block in blocks for arm in "AB" for r in block[arm] for x in r["rounds"])
        shadow = q["shadow"]
        require(check_logits(shadow, kind) == need, "missing shadow rows")
        require(
            shadow["top1"] / need >= QUALITY[kind][2] and shadow["ordered_top5"] / need >= QUALITY[kind][3],
            "shadow top agreement",
        )
        report["shadow"] = q["shadow"]
        report["needles"] = needle_gate(q["needles"], kind)
        report["ppl"] = doc_gate(
            q["docs"], kind, plan["bootstrap_seed"], (case["id"] for case in plan["config"]["cases"])
        )
        perf = report["performance"] = performance(measured, plan)
        require(perf["speed"]["lower"] >= plan["speed_floor"], "speed lower bound", "HOLD")
        if plan["config"]["mode"] == "speed":
            require(perf["sign_p"] <= ALPHA, "sign-flip test", "HOLD")
        require(
            perf["itg_us"]["upper"] <= plan["itg_cap"] and perf["ttft_us"]["upper"] <= plan["ttft_cap"],
            "tail upper bound",
            "HOLD",
        )
        if plan["gate"] == 2:
            require(
                perf["hit_delta"]["lower"] >= 0.10 and perf["cold_ratio"]["upper"] <= 0.90,
                "profile hit/payload bounds",
                "HOLD",
            )
        report["status"] = "PROMOTE"
    except Verdict as exc:
        report.update(status=exc.status, reason=str(exc))
    except KeyError as exc:
        report.update(status="BLOCKED", reason="missing evidence " + str(exc))
    except (ValueError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        report.update(status="REJECT", reason="malformed evidence: " + str(exc))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("presets")
    sub.add_parser("plan").add_argument("config", type=Path)
    run = sub.add_parser("run")
    for key in ("plan", "p0", "log"):
        run.add_argument(key, type=Path)
    run.add_argument("command", nargs=argparse.REMAINDER)
    scoring = sub.add_parser("score")
    for key in ("plan", "log", "quality", "review"):
        scoring.add_argument(key, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "presets":
            result = {
                k: {"gate": g, "field": f, "A": a, "B": b, "speed_floor": t, "path_checks": PATH_CHECKS[k]}
                for k, (g, f, a, b, t) in PRESETS.items()
            }
        elif args.action == "plan":
            result = make_plan(loads(args.config.read_bytes()))
        elif args.action == "run":
            command = args.command
            if command[:1] == ["--"]:
                command = command[1:]
            result = execute(read_plan(args.plan), loads(args.p0.read_bytes()), args.log, command)
        else:
            result = score(
                read_plan(args.plan),
                args.log.read_bytes(),
                args.quality.read_bytes(),
                loads(args.review.read_bytes()),
            )
        print(dumps(result))
        return 0 if args.action != "score" or result["status"] == "PROMOTE" else 1
    except Verdict as exc:
        status, reason = exc.status, str(exc)
    except (OSError, KeyError) as exc:
        status, reason = "BLOCKED", str(exc)
    except (ValueError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        status, reason = "REJECT", str(exc)
    print(dumps({"status": status, "reason": reason}))
    return 2


if __name__ == "__main__":
    sys.exit(main())
