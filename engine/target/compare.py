"""Check a target parity capture against the L0 f32 fixture, outside the GPU lock."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def metrics(actual, expected, ranks=False):
    if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("wrong shape or nonfinite values")
    diff = np.abs(actual.astype(np.float64) - expected)
    result = dict(n=diff.size, max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                  rel_l2=float(np.linalg.norm(diff.ravel()) /
                               max(np.linalg.norm(expected.astype(np.float64).ravel()), 1e-30)))
    if ranks:
        a, b = [np.argsort(-t, axis=1, kind="stable")[:, :5] for t in (actual, expected)]
        result.update(top1=int((a[:, 0] == b[:, 0]).sum()),
                      top5_ordered=int((a == b).all(axis=1).sum()),
                      top5_set=int((np.sort(a) == np.sort(b)).all(axis=1).sum()),
                      top5_hits=sum(len(set(x) & set(y)) for x, y in zip(a, b)),
                      last_top5=a[-1].tolist(), last_values=actual[-1, a[-1]].tolist())
    return result


def compare(directory, npz, extended=None):
    fixture = json.loads((Path(__file__).resolve().parents[2] / "oracle/golden.json").read_text())["full"]
    ref = np.load(npz, allow_pickle=False)
    for key, digest in fixture["sha256"].items():
        if hashlib.sha256(ref[key].tobytes()).hexdigest() != digest:
            raise ValueError(f"not L0 full: {key}")

    def read(key, dtype="<f4"):
        return np.fromfile(directory / (key + ".bin"), dtype=dtype)

    np.testing.assert_array_equal(read("ids", "<i4"), ref["ids"])
    np.testing.assert_array_equal(read("L1.engram_rows", "<i8"), ref["L1.engram_rows"].ravel())
    result = {"engram_rows": int(ref["L1.engram_rows"].size)}
    keys = ["streams", "collapsed", "hidden", "L1.engram_features", "L1.engram_delta"]
    for layer in range(3):
        prefix = f"L{layer}."
        keys += [prefix + k for k in ("q", "kv_cache", "attn_out", "streams")]
        if layer < 2:
            keys += [prefix + k for k in ("index_q", "index_token")]
            # L0 zero-fills its last partial group; decode only caches completed groups.
            key = prefix + "index_k"
            complete = ref[key][:len(ref["ids"]) // 4]
            result[key] = metrics(read(key).reshape(complete.shape), complete)
        if layer:
            keys += [prefix + k for k in ("merged", "shared")]
            ids = ref[prefix + "route_ids"]
            order = np.argsort(ids, axis=1)
            np.testing.assert_array_equal(read(prefix + "route_ids", "<i4").reshape(ids.shape),
                                          np.sort(ids, axis=1))
            result[prefix + "route_ids"] = int(ids.size)
            name = prefix + "route_weights"
            aligned = np.take_along_axis(ref[name], order, axis=1)
            result[name] = metrics(read(name).reshape(ids.shape), aligned)
    for key in keys:
        result[key] = metrics(read(key).reshape(ref[key].shape), ref[key])
    for key in ("logits", "incremental"):
        result[key] = metrics(read(key).reshape(ref["logits"].shape), ref["logits"], True)
    shape = (8, ref["logits"].shape[1])
    result["verify_vs_greedy"] = metrics(read("verify").reshape(shape), read("greedy").reshape(shape), True)
    if extended:
        full = np.load(extended, allow_pickle=False)
        meta = json.loads(str(full["metadata"]))
        if (meta["layers"] != 42 or meta["profile"] != "f32" or
                hashlib.sha256(full["logits"].tobytes()).hexdigest() != meta["sha256"]):
            raise ValueError("wrong extended oracle")
        greedy = read("greedy").reshape(shape)
        inputs = np.r_[ref["ids"], read("logits").reshape(ref["logits"].shape)[-1].argmax(),
                       greedy[:-1].argmax(axis=1)]
        np.testing.assert_array_equal(inputs, full["ids"])
        for key in ("greedy", "verify"):
            result[key + "_vs_l0"] = metrics(read(key).reshape(shape), full["logits"][-8:], True)
    for name, stat in result.items():
        print(json.dumps({name: stat}, allow_nan=False))
    (directory / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, stat in result.items():
        if not isinstance(stat, dict):
            continue
        if stat["rel_l2"] > 5e-4:
            raise ValueError(f"{key}: relative L2 above 5e-4")
        if "top1" in stat:
            rows = stat["n"] // shape[1]
            if stat["max_abs"] > 0.01 or min(stat["top1"], stat["top5_set"], stat["top5_ordered"]) != rows:
                raise ValueError(f"{key}: failed logits check")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
