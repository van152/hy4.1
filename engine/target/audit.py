"""No args: audit the checked-in L7 core traces. Or pass 'run.sh audit' JSONL files."""
import json
import sys
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError("inconsistent greedy trace")


def matches(draft, remaining):
    for i, (a, b) in enumerate(zip(draft, remaining)):
        if a != b:
            return i
    return min(len(draft), len(remaining))


def full_step(draft, remaining):
    # Mirror check8: a target-only bonus/correction always needs one row.
    safe = next((j for j, x in enumerate(draft)
                 if not 0 <= x < 120832 or x in (120025, 120002, 120120, 120124)), 7)
    return 1+min(matches(draft, remaining), safe, len(remaining)-1)


def replay_bounds(data, run):
    """Conditional on prefix-deterministic proposals across L7 builds and widths."""
    tokens = run["tokens"]
    pos = len(data["prompts"][run["prompt"]]["ids"])
    known = {}
    repeats = 0
    for group in ("final", "pilot", "backoff"):
        for name in data["groups"][group]:
            other = data["runs"][name]
            if other["prompt"] != run["prompt"]:
                continue
            require(other["tokens"] == tokens[:other["matched"]])
            for row in other["rounds"]:
                r = dict(zip(data["round_columns"], row))
                i, d = r["pos"]-pos, r["draft_ids"]
                require(0 <= i < len(other["tokens"])-1 and r["anchor"] == tokens[i])
                if d:
                    require(len(d) == 7 and known.get(i, d) == d)
                    repeats += i in known
                    known[i] = d

    # Widening a round changes which anchor comes next. At a missing anchor
    # allow any legal progress, not an imputed hit rate or automatic K1.
    end = len(tokens)-1
    low, high = [0]*(end+1), [0]*(end+1)
    for i in reversed(range(end)):
        if i in known:
            steps = [full_step(known[i], tokens[i+1:])]
        else:
            steps = range(1, 1+min(8, end-i))
        low[i] = 1+min(low[i+j] for j in steps)
        high[i] = 1+max(high[i+j] for j in steps)
    return dict(known=len(known), repeat_checks=repeats,
                min_full_rounds=low[0], max_full_rounds=high[0])


def historical():
    path = Path(__file__).resolve().parents[2] / "control/ledger/L7-spec-e2e-and-sync-kill.json"
    data = json.loads(path.read_text(encoding="utf-8"))["speculation"]
    totals = {}
    for name in data["groups"]["final"]:
        run = data["runs"][name]
        tokens = run["tokens"]
        pos = len(data["prompts"][run["prompt"]]["ids"])
        counts = dict(decoded=0, rounds=0, attempted=0, no_draft=0, paid_k1=0,
                      cooldown=0, tail_cap=0, slot1_hits=0, slot1_misses=0,
                      high_conf=0, high_conf_misses=0, accepted=0, clipped_matches=0)
        misses = cooldown = 0
        for row in run["rounds"]:
            r = dict(zip(data["round_columns"], row))
            j, w, c = counts["decoded"], r["width"], r["commit"]
            require(r["pos"] == pos+j and tokens[j] == r["anchor"])
            rest = tokens[j+1:]
            require(1 <= c <= w <= len(rest) and r["target_argmax"][:c] == rest[:c])
            counts["rounds"] += 1
            counts["decoded"] += c
            counts["attempted"] += w
            d = r["draft_ids"]
            require(bool(d) == (len(rest) > 1 and not cooldown))
            if not d:
                require(w == 1)
                counts["no_draft"] += 1
                if len(rest) == 1:
                    counts["tail_cap"] += 1
                else:
                    counts["cooldown"] += 1
                    cooldown -= 1
                continue
            counts["paid_k1"] += w == 1
            if w > 1:
                misses = 0 if c > 1 else misses+1
                if misses == 2:
                    misses, cooldown = 0, 4
            counts["high_conf"] += r["confidence"][0] >= .9
            hit = matches(d, rest)
            counts["slot1_hits" if hit else "slot1_misses"] += 1
            counts["high_conf_misses"] += not hit and r["confidence"][0] >= .9
            require(c == 1+min(w-1, hit))
            counts["accepted"] += c-1
            # Same observed anchors, capped to leave room for correction. These
            # opportunities can overlap: NOT counterfactual AL or extra tokens.
            counts["clipped_matches"] += min(hit, len(rest)-1)-(c-1)
        require(counts["decoded"] == len(tokens)-1 == run["matched"]-1)
        counts.update(replay_bounds(data, run))
        print(name, json.dumps(counts))
        for k, v in counts.items():
            totals[k] = totals.get(k, 0)+v
    n = totals["decoded"]
    print("core", json.dumps(dict(totals, AL=n/totals["rounds"],
                                  conditional_full_AL=[n/totals["max_full_rounds"],
                                                       n/totals["min_full_rounds"]])))


def paired(path):
    events = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()
              if s.startswith("{")]
    rounds = [r for r in events if "pre_norm" in r]
    tokens, = [e["tokens"] for e in events if e.get("mode") == "audit"]
    require(len(rounds) == len(tokens)-1 and rounds)
    for i, r in enumerate(rounds):
        require(r["pos"] == rounds[0]["pos"]+i and r["anchor"] == tokens[i]
                and r["target"] == [tokens[i+1]] and len(r["draft"]) == len(r["pre_norm"]) == 7)
    for key in ("pre_norm", "draft"):
        # Serial trace includes every possible anchor. Walk only reachable
        # anchors for this variant, mirroring check8 exclusions and final cap.
        hits = [matches(r[key], tokens[i+1:]) for i, r in enumerate(rounds)]
        i = steps = 0
        while i < len(rounds):
            i += full_step(rounds[i][key], tokens[i+1:i+9])
            steps += 1
        print(path, "post_norm" if key == "draft" else key,
              json.dumps(dict(anchors=len(hits), slot1_hits=sum(h > 0 for h in hits),
                              replay_rounds=steps, replay_AL=i/steps)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        historical()
    for arg in sys.argv[1:]:
        paired(arg)
