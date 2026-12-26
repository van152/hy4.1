"""L30 diagnostic only; never use these interventions as a calibration set.
Build mixedbit_oracle's bridge with -DHY4_INTERVENE and cold_mixedbit.pack.cc.
"""
import argparse
import json
from pathlib import Path

import torch

from mixedbit_gate import CACHE, MODEL, cases, score
from mixedbit_oracle import Checkpoint, Native, Weights, forward

REGIONS = {"early": (1, 6), "middle": (7, 35), "late": (36, 41)}
ARMS = {"w4": (0, 1, 41), "joint": (1, 1, 41)}
for proj, mode in (("gu", 2), ("down", 3)):
    for name, (lo, hi) in {**REGIONS, "all": (1, 41)}.items():
        ARMS[proj+"_"+name] = mode, lo, hi


class Intervention(Native):
    def __init__(self, args):
        super().__init__(args)
        self.local = {}
        self.jobs = [0]*5

    def moe(self, w, name, x, trace):
        arm = self.mixed
        mode, lo, hi = ARMS[arm]
        self.mixed = mode if lo <= self.layer <= hi else 0
        result = super().moe(w, name, x, trace)
        if arm == "w4":
            # Isolate projection error with teacher latents, IDs and gains frozen.
            # Normalize by energy of the full routed W4 output after up-projection.
            y = [self.run(*trace["inputs"], i)[0] for i in range(5)]
            if not torch.equal(y[0], y[4]):
                raise ValueError(f"W4 identity drift at L{self.layer}")
            up = name + "routed_expert_up_proj"
            energy = w.linear(up, y[0]).double().square().sum()
            errs = [w.linear(up, y[i]-y[0]).double().square().sum() for i in (2, 3, 1)]
            self.local[self.layer] = [float((e/energy).sqrt()) for e in errs]
        return result


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.set_defaults(profile="global", slots=[1312, 4305])
    args = ap.parse_args()
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    ids = cases(args.model)["zh"]
    bridge = Intervention(args)
    data, _ = forward(Weights(Checkpoint(args.model)), bridge,
                      {("zh", arm): ids[:-1] for arm in ARMS})
    rerouted = {}
    for arm in ARMS:
        stats = score(ids, data["zh", "w4"][0], data["zh", arm][0])
        rerouted[arm] = [stats[k] for k in ("top1_equal", "top5_ordered", "delta_nll",
                                            "logit_rmse", "logit_max_abs")]
    print(json.dumps(dict(local_gu_down_joint=bridge.local, rerouted=rerouted), allow_nan=False))


if __name__ == "__main__":
    main()
