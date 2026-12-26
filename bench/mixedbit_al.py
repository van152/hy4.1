"""CPU-only DFly2.1 check8 first-round AL at independent, matched prefixes.
Use --input pointing to the full mixedbit_oracle.py output directory.
This is not the adaptive policy, a GPU throughput number, or a serial rollout.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from mixedbit_gate import CACHE, MODEL, cases
from mixedbit_oracle import Native, Weights, Checkpoint, forward, text
from extensions import draft


def proposals(w, data, directory, positions):
    # The masked decoder only sees the anchor. The other "previous" inputs
    # in extensions.draft affect the LC branch only, which is recomputed
    # autoregressively below. Never feed reference successors to the draft.
    base, hidden, first, chains = [], [], [], {}
    for d, ids in data.items():
        for m in (False, True):
            with np.load(directory / f"{d}-{int(m)}.npz", allow_pickle=False) as a:
                if not np.array_equal(a["ids"], ids):
                    raise ValueError("prompt mismatch")
                for n in positions:
                    ctx = {l: torch.from_numpy(a[f"kv{l}"][:n])
                           for l in w.ckpt.config["dfly_target_kv_layers"]}
                    out = {"hidden": torch.from_numpy(a["hidden"][:n])}
                    anchor = int(a["logits"][n-1].argmax())
                    if anchor in (120025, 120002, 120120, 120124):
                        raise ValueError("special anchor")
                    draft(w, out, ctx, [anchor]*7)
                    chains[d, m, n] = [anchor]
                    hidden.append(out["draft_hidden"])
                    base.append(out["draft_base"])
                    first.append(int(out["draft_logits"][0].argmax()))

    lc = "model.dfly_layers.logit_correction."
    for i in range(7):
        h = torch.stack([x[i] for x in hidden])
        prev = w.embed([row[-1] for row in chains.values()])
        features = torch.cat([w.norm(lc+"hidden_norm", h), w.norm(lc+"embed_norm", prev)], -1)
        low = text.dense(w, lc, features) * w(lc+"slot_scale")[i]
        logits = torch.stack([x[i] for x in base]) + w.linear(lc+"out_proj", low)
        ids = logits.argmax(-1).tolist()
        if not torch.isfinite(logits).all() or (not i and ids != first):
            raise ValueError("invalid or inconsistent LC")
        for row, token in zip(chains.values(), ids):
            row.append(token)
    return chains


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--lib", type=Path, default=Path("build-l30/audit.so"))
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--positions", type=int, nargs="+", default=[24, 48])
    args = parser.parse_args()
    report = json.loads((args.input / "quality.json").read_text())
    args.profile, args.slots = report["profile"], report["slots"]
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    data = cases(args.model)
    if not 1 <= min(args.positions) <= max(args.positions) <= 48:
        raise ValueError("prefix outside gate")
    start = time.monotonic()
    native = Native(args)
    ckpt = Checkpoint(args.model)
    chains = proposals(Weights(ckpt, a8=True), data, args.input, args.positions)
    print(f"draft s={time.monotonic()-start:.2f}", flush=True)
    prompts = {}
    for (d, m, n), row in chains.items():
        limit = next((i for i, v in enumerate(row) if v in (120025, 120002, 120120, 120124)), 8)
        prompts[d, m, n] = data[d][:n] + row[:limit]
    results, _ = forward(Weights(ckpt), native, prompts)
    rows, commits = [], [[], []]
    for key, row in chains.items():
        d, m, n = key
        predicted = results[key][0].argmax(-1)
        if int(predicted[n-1]) != row[0]:
            raise ValueError(f"recomputed prefix anchor changed: {key}")
        verified = predicted[n:].tolist()
        committed = 1
        while committed < len(verified) and row[committed] == verified[committed-1]:
            committed += 1
        commits[m].append(committed)
        rows.append(dict(domain=d, mixed=m, prefix=n, draft_with_anchor=row,
                         target=verified, committed=committed))
    al = [sum(seq)/len(seq) for seq in commits]
    line = json.dumps(dict(profile=args.profile, cpu_check8_first_rounds=rows, AL=al,
                           delta=al[1]-al[0], seconds=time.monotonic()-start), allow_nan=False)
    (args.input / "al.json").write_text(line+"\n")
    print(line)


if __name__ == "__main__":
    main()
