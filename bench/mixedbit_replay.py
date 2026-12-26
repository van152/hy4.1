"""Three-way, cold-only timing on frozen W4 teacher routes from mixedbit_oracle.
Link -DHY4_PAIRED and an isolated baseline object as in cold_mixedbit.test.cc.
K1, K8 and both mixedbit implementations must agree within each format.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from mixedbit_gate import CACHE, MODEL
from mixedbit_oracle import Native, checked


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--lib", type=Path, default=Path("build-l30/paired.so"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(1, 42)))
    args = parser.parse_args()
    if len(set(args.layers)) != len(args.layers) or not all(1 <= l <= 41 for l in args.layers):
        parser.error("expect distinct layers in 1..41")
    report = json.loads((args.input / "quality.json").read_text())
    args.profile, args.slots = report["profile"], report["slots"]
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    native = Native(args)
    timings = np.zeros((2, 6, 3))
    jobs = np.zeros(2, dtype=np.int64)
    orders = list(permutations([0, 2, 1]))
    for l in args.layers:
        with np.load(args.input / "trace" / f"routes-{l}.npz", allow_pickle=False) as a:
            inputs = tuple(torch.from_numpy(a[k]) for k in ("ids", "x", "gains"))
        if len(inputs[0]) != report["total"]["rows"] or not all(t.isfinite().all() for t in inputs):
            raise ValueError("incomplete replay inputs")
        with native.window():
            checked(native.lib.audit_stage(l))
            native.layer = l
            ref = {}
            for i, k in enumerate([1, 8]):
                expected = None
                for r in range(6):
                    for m in orders[(r+l) % 6]:
                        y, (us, count) = native.run(*inputs, m, k, True)
                        if expected is None:
                            jobs[i] += int(count)
                            expected = count
                        if count != expected:
                            raise ValueError("different plan")
                        original = ref.setdefault(bool(m), y)
                        if not torch.equal(original, y) or not torch.isfinite(y).all():
                            diff = (original-y).abs()
                            raise ValueError(f"L{l} K{k} format={m} repeat={r} "
                                             f"max={diff.max()} count={diff.count_nonzero()} "
                                             f"index={diff.argmax()}")
                        timings[i, r, [0, 2, 1].index(m)] += us
        if l % 5 == 1:
            print(f"L{l} cumulative us: {np.median(timings,axis=1).tolist()}", flush=True)
    if len(args.layers) == 41 and jobs.tolist() != report["cold_only"]["jobs"]:
        raise ValueError("teacher replay job count mismatch")
    medians = np.median(timings, axis=1)
    print(json.dumps(dict(profile=args.profile, slots=args.slots, layers=args.layers,
                          rows=report["total"]["rows"], jobs=jobs.tolist(),
                          us_k1_k8_by_round_w4_base_new=timings.tolist(),
                          median_us=medians.tolist(),
                          w4_over_new=(medians[:, 0]/medians[:, 2]).tolist(),
                          base_over_new=(medians[:, 1]/medians[:, 2]).tolist()),
                     allow_nan=False))


if __name__ == "__main__":
    main()
