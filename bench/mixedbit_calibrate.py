"""Train-only diagonal moments for the HYCB calibration packer (CPU)."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
L5 = ROOT / "tracks/hotset"
sys.path.insert(0, str(L5))
from collect import Checkpoint, DEFAULT_MODEL, LayerWeights, encode, forward, memory_guard, text


def moments(trace):
    # A factorized diagonal: E[a² x²], E[a² h²], E[a² (dh/dg)²], E[a² (dh/du)²].
    # Never materialize a (512, 3D, D) Hessian or mix prefixes across attention.
    ids = trace["route_ids"].flatten()
    weight = trace["route_weights"].flatten().square()
    n = torch.bincount(ids, minlength=512)
    mass = torch.bincount(ids, weights=weight, minlength=512)
    out = torch.zeros(512, 4, 1536)
    latent = trace["latent"].repeat_interleave(16, dim=0)
    for start in range(0, len(ids), 2048):
        s = slice(start, start+2048)
        g, u = trace["expert_gate_up"].view(-1, 3072)[s].chunk(2, 1)
        c, v = g.clamp_max(10), u.clamp(-10, 10)
        sig = c.sigmoid()
        h = sig*c*v
        dg = sig*(1+c*(1-sig))*v*(g <= 10)
        du = sig*c*(u.abs() <= 10)
        x = latent[s]
        for j, a in enumerate((x, h, dg, du)):
            out[:, j].index_add_(0, ids[s], a.square()*weight[s, None])
    record = torch.cat((n[:, None].float(), mass[:, None], out.flatten(1)), dim=1)
    if not torch.isfinite(record).all() or (record < 0).any():
        raise ValueError("invalid activation statistics")
    return record.numpy().astype("<f4")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    corpus = L5 / "requests.json"
    all_rows, labels, train = encode(args.model, corpus)
    rows = [r for r, keep in zip(all_rows, train) if keep]
    tokens = sum(map(len, rows))
    print(json.dumps(dict(tokens=tokens, train_docs=len(rows), domains=sorted(set(labels[train])),
                          corpus=hashlib.sha256(corpus.read_bytes()).hexdigest())), flush=True)
    w = LayerWeights(Checkpoint(args.model))
    started = time.monotonic()
    base = text.moe
    with args.out.open("xb") as f, args.lock.open("rb") as lock:
        f.write(struct.pack("<8sIIII", b"HY4CAL01", 41, 512, 1536, tokens))

        def observe(w, name, x, trace):
            y = base(w, name, x, trace)
            a = moments(trace)
            if a[:, 0].sum() != tokens*16:
                raise ValueError("incomplete routes")
            a.tofile(f)
            return y

        with patch.object(text, "moe", observe):
            for layer in range(42):
                # Yield to shared GPU jobs; do not retain widened layer weights.
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    memory_guard()
                    if layer == 0:
                        streams = [w.embed(r.tolist())[:, None].expand(-1, 4, -1).contiguous()
                                   for r in rows]
                    streams, trace = forward(w, layer, streams, rows)
                    del trace
                    if not all(torch.isfinite(x).all() for x in streams):
                        raise ValueError(f"nonfinite layer {layer}")
                    print(layer, round(time.monotonic()-started, 2), flush=True)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                time.sleep(.05)


if __name__ == "__main__":
    main()
