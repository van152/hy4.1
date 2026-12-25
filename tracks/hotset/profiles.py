"""Train-only K1 profiles. From repo root:

python tracks/hotset/profiles.py --write      # regenerate profiles.bin
python tracks/hotset/profiles.py --check engine/target/build/test_profiles

Each row is a complete permutation of flattened layer/ID, not a hardcoded
5,207-slot map. code_zh weights per-token frequencies 70:30, independent
of request lengths. Never tune this mixture or the cutoff on the holdout.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from analyze import BYTES, EXPERTS, LAYERS, marginal_order, read_trace

ROOT = Path(__file__).resolve().parent
TRACE = ROOT / "routes.npz"
BANK = ROOT / "profiles.bin"
DOMAINS = ("code", "math", "zh", "en", "chat")
NAMES = ("global", *DOMAINS, "code_zh")
# The archive hash also pins request boundaries, labels and train/test flags.
ARCHIVE = "62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9"
N = LAYERS * EXPERTS


def train_orders(train):
    counts = {d: np.zeros((LAYERS, EXPERTS), np.int64) for d in DOMAINS}
    rows = dict.fromkeys(DOMAINS, 0)
    for d, ids in train:
        np.add.at(counts[d], (np.arange(LAYERS)[:, None], ids), 1)
        rows[d] += len(ids)
    counts["global"] = sum(counts.values())
    counts["code_zh"] = 7*rows["zh"]*counts["code"] + 3*rows["code"]*counts["zh"]
    return np.array([marginal_order(counts[d]) for d in NAMES], dtype="<u2")


def replay(orders, held, topology, slots, check):
    # Independent membership oracle: B25 cut is checkpoint layer 25.
    masks = {}
    for name, order in zip(NAMES, orders, strict=True):
        mask = np.zeros(N, bool)
        if topology == "A0":
            mask[order[:sum(slots)]] = True
        else:
            side = order >= 24 * EXPERTS
            for d, count in enumerate(slots):
                mask[order[side == d][:count]] = True
        if check:
            args = [check, BANK, topology, *map(str, slots), name]
            owners = subprocess.check_output(args, text=True).strip()
            actual = np.fromiter(map(int, owners), dtype=np.int8)
            if (actual.shape != (N,) or not np.isin(actual, [0, 1, 2]).all()
                    or tuple(np.bincount(actual, minlength=3)[:2]) != slots
                    or not np.array_equal(actual != 2, mask)
                    or (topology == "B25" and ((actual[:24*EXPERTS] == 1).any()
                                                or (actual[24*EXPERTS:] == 0).any()))):
                raise ValueError(f"native placement mismatch: {args}")
            mask = actual != 2
        masks[name] = mask

    result = {}
    for d in DOMAINS:
        routes = np.concatenate([ids for label, ids in held if label == d])
        flat = routes + EXPERTS * np.arange(LAYERS)[:, None]
        hits = {p: int(mask[flat].sum()) for p, mask in masks.items()}
        result[d] = dict(rows=len(routes), routes=routes.size, hits=hits,
                         saved_GB_tok=(hits[d]-hits["global"])*BYTES/len(routes)/1e9)
    if (topology, slots) == ("A0", (1066, 4141)):
        for p, expected in [("global", 423646), (None, 528232)]:
            if sum(result[d]["hits"][p or d] for d in DOMAINS) != expected:
                raise ValueError("R2 reference mismatch")
    mix = {p: sum(w*result[d]["hits"][p]/result[d]["routes"]
                  for d, w in (("code", .7), ("zh", .3))) for p in ("global", "code_zh")}
    delta = {f"{a}->{b}": int((masks[b] & ~masks[a]).sum())
             for a, b in (("global", "code"), ("code", "zh"), ("code", "code_zh"))}
    return dict(topology=topology, slots=slots, domains=result, mix_hit=mix, swaps=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", type=Path, help="cross-check native test_profiles owner maps")
    args = parser.parse_args()
    if sha256(TRACE.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("expected the pinned L5 archive")
    train, held, _ = read_trace(TRACE)
    orders = train_orders(train)
    if not (np.sort(orders) == np.arange(N)).all():
        raise ValueError("invalid permutations")
    if args.write:
        BANK.write_bytes(orders.tobytes())
    raw = BANK.read_bytes()
    if raw != orders.tobytes():
        raise ValueError("stale profile bank")
    print(json.dumps(dict(archive=ARCHIVE, bank=sha256(raw).hexdigest(), names=NAMES)))
    # A0 historical comparison and B25 4K BF16 + draft S+ ceiling.
    for t, slots in (("A0", (1066, 4141)), ("B25", (2773, 2351))):
        print(json.dumps(replay(orders, held, t, slots, args.check)))
    if args.check:
        # Empty, one-sided, tiny and realistic caps, including A0 FP32 4K.
        budgets = ((0, 0), (1, 0), (0, 1), (1, 1), (533, 4223),
                   (1265, 4339), (1368, 4339), (2772, 2350))
        checked = 0
        for t in ("A0", "B25"):
            for slots in budgets:
                result = replay(orders, held, t, slots, args.check)
                checked += len(NAMES)
                if (t, slots) == ("A0", (1265, 4339)):
                    print(json.dumps(result))
        print(json.dumps(dict(extra_owner_maps=checked)))


if __name__ == "__main__":
    main()
