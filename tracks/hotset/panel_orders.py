"""Train and replay A0 verifier orders without modifying the shipped K1 bank.

    python tracks/hotset/panel_orders.py --domain code --slots 1550 4030 --out build/l33

Use HY4_EXPERT_ORDER=/absolute/path/to/w8-code.order, without a named profile.
Slots affect the replay only: every order is a full layer/ID permutation.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze import BYTES, indicators, marginal_order, read_trace, verification, windows
from domain_profiles import TOTAL, dataset, owner_a0, render
from profiles import BANK, DOMAINS, NAMES, TRACE, train_orders


def panel_counts(requests):
    """Count reads and extra FMAs in complete windows within each request."""
    union = repeats = 0
    for _, ids in requests:
        panels = np.lib.stride_tricks.sliding_window_view(indicators(ids), 8, axis=0)
        m = panels.sum(axis=-1, dtype=np.int16)
        reads = np.count_nonzero(m, axis=0)
        union = union + reads
        repeats = repeats + m.sum(axis=0) - reads
    return union, repeats


def fit(train, domain):
    bank = train_orders(train)
    if bank.tobytes() != BANK.read_bytes():
        raise ValueError("stale K1 bank")
    orders = {name: bank[NAMES.index(name)] for name in ("global", domain)}
    for suffix, sample in (("", train), ("-" + domain, [r for r in train if r[0] == domain])):
        counts, _, _ = windows(sample)
        k1 = marginal_order(counts[0])
        if not np.array_equal(k1, orders[domain if suffix else "global"]):
            raise ValueError("K1 order disagrees with bank")
        if not suffix:
            orders["k1"] = k1
        union, repeats = panel_counts(sample)
        if not np.array_equal(union, counts[7]):
            raise ValueError("K8 union disagrees with sliding OR")
        orders["k8" + suffix] = marginal_order(union)
        # A width-8 panel costs roughly 2.8 singletons on the 3900X, not 8.
        # Charge one read + 1/4 for each subsequent row sharing that read.
        orders["w8" + suffix] = marginal_order(4*union + repeats)
    return orders


def replay(requests, orders, slots):
    counts, n, _ = windows(requests)
    cold = {}
    for name, order in orders.items():
        mask = owner_a0(order, slots) < 0
        cold[name] = [int(counts[k][mask].sum())*BYTES for k in (0, 7)]
    return dict(requests=len(requests), windows=n[[0, 7]].tolist(), cold_bytes=cold)


def verifier(path, held, orders, slots):
    # analyze.verification expects native cache labels 0/1/2, not host=-1.
    owners = {name: np.where(owner_a0(order, slots) < 0, 2, 0)
              for name, order in orders.items()}
    _, _, meta = read_trace(TRACE)
    result = verification(path, owners, held, meta)
    return dict(blocks=result["blocks"], route_sha256=result["meta"]["route_sha256"],
                cold_bytes={name: [x[0]*BYTES, x[7]*BYTES]
                            for name, x in result["cold_total"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=DOMAINS, default="code")
    p.add_argument("--slots", nargs=2, type=int, default=(1550, 4030), metavar=("GPU0", "GPU1"))
    p.add_argument("--out", type=Path, default=Path("build/panel-orders"))
    p.add_argument("--verification", type=Path, help="verify_block.py trace: K1 anchor vs anchor + 7 proposals")
    args = p.parse_args()
    if min(args.slots) < 0 or sum(args.slots) > TOTAL:
        p.error("invalid A0 slot budget")
    train, held = dataset()
    orders = fit(train, args.domain)
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, order in orders.items():
        if not np.array_equal(np.sort(order), np.arange(TOTAL)):
            raise ValueError(f"not a permutation: {name}")
        if name not in NAMES:
            payload = render(order)
            (args.out / (name + ".order")).write_bytes(payload)
            hashes[name] = sha256(payload).hexdigest()
    result = dict(slots=args.slots, order_sha256=hashes, axes=["K1", "K8"],
                  all=replay(held, orders, args.slots), domain=args.domain,
                  matched=replay([r for r in held if r[0] == args.domain], orders, args.slots))
    if args.verification:
        result["verifier"] = verifier(args.verification, held, orders, args.slots)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
