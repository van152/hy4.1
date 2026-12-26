"""CPU: one real anchor + seven greedy proposals per held-out short prefix.

For measuring verifier routing only. Not a generation loop, KV cache or
throughput test. Use the same L0 FP32 reference as collect.py.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from collect import (Checkpoint, DEFAULT_MODEL, digest, encode, forward, LayerWeights,
                     memory_guard, text, Weights)
from extensions import draft
from analyze import default_trace, read_trace

T = 16


def target(ckpt, rows, queries, contexts=None, on_layer=None):
    w = LayerWeights(ckpt)
    streams = [w.embed(r.tolist())[:, None].expand(-1, 4, -1).contiguous() for r in rows]
    routes = []
    for i in range(42):
        memory_guard()
        streams, trace = forward(w, i, streams, rows, contexts)
        if i:
            if on_layer is not None:
                on_layer(i, trace, len(rows))
            routes.append(trace["route_ids"].view(len(rows), -1, 16).numpy().astype(np.uint16))
        if i % 5 == 0:
            print("target", len(rows[0]), i, flush=True)
    tail = torch.cat([s[queries] for s in streams])
    collapsed = text.hyper(w, "model.hc_head.hc_head_", tail, {}, "head", head=True)
    hidden = w.norm("model.norm", collapsed)
    logits = w.logits("lm_head", hidden)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("target")
    return hidden, logits.argmax(1).view(len(rows), -1), np.stack(routes, axis=2)


def proposals(w, hidden, contexts, anchors):
    # L0: only the logit correction consumes successors. Compute its full
    # base once; roll the small conditioned head forward using the previous
    # greedy prediction (not a teacher-forced token).
    h, base = [], []
    for x, ctx, a in zip(hidden, contexts, anchors, strict=True):
        memory_guard()
        out = {"hidden": x[None]}
        draft(w, out, ctx, [int(a)]*7)
        h.append(out["draft_hidden"])
        base.append(out["draft_base"])
    h, base = torch.stack(h), torch.stack(base)
    ids = [anchors.flatten()]
    lc = "model.dfly_layers.logit_correction."
    for slot in range(7):
        prev = w.embed(ids[-1].tolist())
        features = torch.cat((w.norm(lc + "hidden_norm", h[:, slot]),
                              w.norm(lc + "embed_norm", prev)), -1)
        low = text.dense(w, lc, features) * w(lc + "slot_scale")[slot]
        logits = base[:, slot] + w.linear(lc + "out_proj", low)
        if not torch.isfinite(logits).all():
            raise ArithmeticError(slot)
        ids.append(logits.argmax(1))
    block = torch.stack(ids, 1)
    # Feed the generated chain back into L0's seven-slot teacher-forced oracle.
    out = {"hidden": hidden[:1]}
    draft(w, out, contexts[0], block[0, :-1].tolist())
    torch.testing.assert_close(out["draft_logits"].argmax(1), block[0, 1:])
    return block


@torch.inference_mode()
def main(on_verify_layer=None):
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()
    ckpt = Checkpoint(DEFAULT_MODEL)
    corpus = Path(__file__).with_name("requests.json")
    rows, labels, train = encode(ckpt.root, corpus)
    rows = [r[:T] for r, tr in zip(rows, train) if not tr]
    _, test, meta = read_trace(default_trace())
    if (digest(corpus.read_bytes()) != meta["corpus_sha256"] or min(map(len, rows)) != T
            or [d for d, _ in test] != labels[~train].tolist()):
        raise ValueError("capture mismatch")
    contexts = [{} for _ in rows]
    hidden, anchors, first = target(ckpt, rows, slice(-1, None), contexts)
    original = np.stack([r[:T] for _, r in test])
    equal = np.all(np.sort(original) == np.sort(first), axis=3)
    print("prefill route sets vs independent T=16 batch", equal.sum(), equal.size, flush=True)
    block = proposals(Weights(ckpt), hidden, contexts, anchors)
    if torch.isin(block, torch.tensor([120002, 120120, 120124])).any():
        raise ValueError("unsupported placeholder")
    print("draft generated; verifying", len(block), "blocks", flush=True)
    full = [torch.cat((prefix, chain)) for prefix, chain in zip(rows, block)]
    _, check, routed = target(ckpt, full, slice(T-1, T+7), on_layer=on_verify_layer)
    torch.testing.assert_close(check[:, :1], anchors)
    match = (block[:, 1:] == check[:, 1:]).int().cumprod(1).sum(1)
    ids = routed[:, T:].reshape(-1, 41, 16)
    meta = dict(route_sha256=digest(ids.tobytes()), corpus_sha256=meta["corpus_sha256"],
                prefix=T, greedy_match_prefix=match.tolist(),
                same_route_sets=int(equal.sum()), compared=int(equal.size))
    path = Path("build/verification.npz")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, routes=ids, labels=labels[~train], train=np.zeros(len(rows), bool),
                        lengths=np.full(len(rows), 8), metadata=json.dumps(meta))
    print(meta, time.monotonic()-start, "s")


if __name__ == "__main__":
    main()
