"""Exact CPU replay; optional same-profile differential check against a verified NPZ."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

GOLD = json.loads((Path(__file__).resolve().parents[1] / "oracle/golden.json").read_bytes())


def verify(case, archive):
    fixture = GOLD[case]
    meta = json.loads(str(archive["metadata"]))
    for key in ("layers", "result", "profile", "threads"):
        if fixture[key] != meta[key]:
            raise ValueError(f"{case}: wrong {key}")
    for key, expected in fixture["sha256"].items():
        value = archive[key]
        if sha256(value.tobytes()).hexdigest() != expected or not np.isfinite(value).all():
            raise ValueError(f"{case}: {key} hash or finiteness mismatch")
    shape = (8, 3072) if case == "vit" else (len(fixture["ids"]), 120832)
    result = archive[fixture["result"]]
    if result.dtype != np.float32 or result.shape != shape:
        raise ValueError("wrong result dtype or shape")
    return {"hashes": len(fixture["sha256"]), "result": fixture["result"], "shape": shape}


def _aligned(data, name):
    x = data[name]
    if "." not in name:
        return x
    layer, kind = name.split(".", 1)
    if kind in {"route_ids", "route_weights", "expert_gate_up", "expert_out"}:
        order = np.argsort(data[layer + ".route_ids"], axis=1)
        return np.take_along_axis(x, order.reshape(order.shape + (1,) * (x.ndim - 2)), axis=1)
    return x


def compare_array(name, actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{name}: shape/dtype mismatch")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError(f"{name}: nonfinite")
    if not np.issubdtype(reference.dtype, np.floating):
        if not np.array_equal(actual, reference):
            raise ValueError(f"{name}: discrete mismatch at {np.argwhere(actual != reference)[0]}")
        return {}
    delta = actual.astype(np.float64) - reference
    absolute = float(np.abs(delta).max(initial=0))
    denom = np.maximum(np.linalg.norm(reference.astype(np.float64), axis=-1), 1e-12)
    relative = np.linalg.norm(delta, axis=-1) / denom
    stats = {"max_abs": absolute, "max_row_rel_l2": float(relative.max(initial=0))}
    if absolute > 0.01 or stats["max_row_rel_l2"] > 2e-4:
        bad = (np.abs(delta) > 0.01).any(-1) | (relative > 2e-4)
        raise ValueError(f"{name}: row {np.argwhere(bad)[0]} outside guard {stats}")
    if name in ("logits", "probe_logits", "draft_logits"):
        # Stable descending score, smaller vocabulary ID first on exact ties.
        top, ref = (np.argsort(-a, axis=-1, kind="stable")[:, :5] for a in (actual, reference))
        margin = float(reference[-1, ref[-1, 0]] - reference[-1, ref[-1, 1]])
        if not np.array_equal(top, ref):
            raise ValueError(f"{name}: top5 mismatch at {np.argwhere(top != ref)[0]}, margin={margin}")
        stats.update(last_top5=top[-1].tolist(), last_margin=margin)
    return stats


def check(case, path, candidate=None):
    fixture = GOLD[case]
    with np.load(path, allow_pickle=False) as ref:
        stats = verify(case, ref)
        if candidate is not None:
            with np.load(candidate, allow_pickle=False) as actual:
                meta = json.loads(str(actual["metadata"]))
                for key in ("profile", "layers", "result"):
                    if meta[key] != fixture[key]:
                        raise ValueError("no matching reference: " + key)
                stages = list(fixture["sha256"])
                # Validate any extra routing / index selections in the reference too.
                stages += sorted(
                    k
                    for k in ref.files
                    if k not in stages
                    and k.endswith(
                        (".route_ids", ".route_weights", ".engram_rows", ".index_ids", ".selected")
                    )
                )
                stats["comparison"] = {
                    k: compare_array(k, _aligned(actual, k), _aligned(ref, k)) for k in stages
                }
    return stats
