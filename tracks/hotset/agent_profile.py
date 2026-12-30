"""Check or regenerate the native long-context Agent priority order (no model needed)."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from analyze import marginal_order, read_trace
from profiles import TRACE

ROOT = Path(__file__).resolve().parent


def order():
    # Eight calibration tasks; one raw, pre-pruning top-16 sample per
    # anchor. Only aggregated layer / expert counts are distributed.
    with np.load(ROOT / "agent_train.npz", allow_pickle=False) as z:
        hits = z["hits"].astype(np.float64)
    if hits.shape != (41, 512) or not (hits.sum(axis=1) == 577 * 16).all():
        raise ValueError("unexpected Agent training histogram")
    counts = np.zeros_like(hits)
    train, _, _ = read_trace(TRACE)
    for label, ids in train:
        if label == "code":
            np.add.at(counts, (np.arange(41)[:, None], ids), 1)
    if not (counts.sum(axis=1) == counts[0].sum()).all() or not counts[0].sum():
        raise ValueError("missing or incomplete L5 code training split")
    scores = 80 * (hits / hits[0].sum()) + 20 * (counts / counts[0].sum())
    ids = marginal_order(scores)
    if not np.array_equal(np.sort(ids), np.arange(hits.size)):
        raise ValueError("incomplete expert permutation")
    return ids.astype("<u2").tobytes()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace agent.bin instead of checking")
    args = parser.parse_args()
    data = order()
    dest = ROOT / "agent.bin"
    if args.write:
        dest.write_bytes(data)
    elif data != dest.read_bytes():
        raise SystemExit("Agent order differs from the checked-in asset")
    print(hashlib.sha256(data).hexdigest(), dest.name)
