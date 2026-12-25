"""Bounded CPU golden generator for a single Hy4.1-flash-INT4 prompt."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from checkpoint import Checkpoint, DEFAULT_MODEL, digest
from text import hyper, layer
from weights import Weights


def memory_guard():
    info = Path("/proc/meminfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("MemAvailable:") and int(line.split()[1]) < 4 * 1024**2:
                raise MemoryError("Less than 4 GiB available; retry on an idle host")


def token_ids(args):
    if args.text is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        if not hasattr(tok, "encode"):
            tok = tok.compile()
        enc = tok.encode(args.text, add_special_tokens=False)
        ids = getattr(enc, "ids", enc)
    else:
        ids = args.ids
    if not 1 <= len(ids) <= 16 or not all(0 <= i < 120832 for i in ids):
        raise ValueError("Provide 1..16 token IDs in [0,120832)")
    if any(i in (120002, 120120, 120124) for i in ids):
        raise ValueError("Single unpadded text only; no pad/image/video placeholders")
    return torch.tensor(ids)


def run_text(args, w, out):
    ids = token_ids(args)
    out["ids"] = ids
    out["embed"] = w.embed(ids.tolist())
    streams = out["embed"][:, None].expand(-1, 4, -1).contiguous()
    contexts = {}
    for i in range(args.layers):
        memory_guard()
        trace = {}
        streams = layer(w, i, streams, ids, trace)
        if i in args.trace_layers:
            out.update({f"L{i}.{key}": value for key, value in trace.items()})
        if args.draft_prev and i in w.ckpt.config["dfly_target_kv_layers"]:
            contexts[i] = trace["kv_cache"]
    out["streams"] = streams
    out["collapsed"] = hyper(w, "model.hc_head.hc_head_", streams, out, "head", head=True)
    out["hidden"] = w.norm("model.norm", out["collapsed"])
    key = "logits" if args.layers == 42 else "probe_logits"
    memory_guard()
    out[key] = w.logits("lm_head", out["hidden"])
    if args.draft_prev:
        from extensions import draft
        draft(w, out, contexts, args.draft_prev)
    return key


def verify(case, arrays, meta):
    fixtures = json.loads(Path(__file__).with_name("golden.json").read_text())
    if case not in fixtures:
        raise ValueError(f"Unknown fixture {case!r}; choose from {list(fixtures)}")
    expected = fixtures[case]
    for key in ("profile", "layers", "result", "threads"):
        if meta[key] != expected[key]:
            raise ValueError(f"{case}: {key} must be {expected[key]}")
    for key, sha in expected["sha256"].items():
        if key not in arrays or digest(arrays[key].tobytes()) != sha:
            raise ValueError(f"{case}: missing or mismatched {key}; check inputs, traces and CPU environment")
    meta["verified"] = case


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ids", nargs="+", type=int)
    src.add_argument("--text", help="Raw BPE; no BOS or template added")
    src.add_argument("--vision", type=Path, help="One normalized float32 HWC .npy, no resizing")
    p.add_argument("--layers", type=int, default=2, help="Text prefix depth 1..42; only 42 gives real logits")
    p.add_argument("--trace-layers", nargs="*", type=int, help="Default: first min(depth,3) layers")
    p.add_argument("--draft-prev", type=int, nargs=7, help="Anchor + 6 teacher-forced IDs; requires 42 layers")
    p.add_argument("--a8", action="store_true", help="Experimental dynamic activation QDQ, not FP32 baseline")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--check", help="Require an exact match to this case in oracle/golden.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.layers <= 42 or not 1 <= args.threads <= 8 or args.out.suffix != ".npz":
        p.error("Need --layers 1..42, --threads 1..8 and --out FILE.npz")
    if args.vision and (args.draft_prev or args.a8 or args.trace_layers is not None):
        p.error("Vision runs the entire BF16-weight tower, without text options")
    if args.draft_prev and (args.layers != 42 or not all(0 <= i < 120832 for i in args.draft_prev)):
        p.error("--draft-prev requires a full text pass and valid token IDs")
    if args.trace_layers is None:
        args.trace_layers = list(range(min(3, args.layers)))
    if not set(args.trace_layers) <= set(range(args.layers)):
        p.error("Trace layers must be zero-based and inside the requested prefix")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    memory_guard()
    start = time.monotonic()
    ckpt = Checkpoint(args.model)
    w = Weights(ckpt, args.a8)
    out = {}
    if args.vision:
        from extensions import vision
        vision(w, out, args.vision)
        key = "image_features"
    else:
        key = run_text(args, w, out)
    arrays = {name: x.contiguous().numpy() for name, x in out.items()}
    for name, a in arrays.items():
        if not np.isfinite(a).all():
            raise ArithmeticError(f"Non-finite output: {name}")
    meta = dict(ckpt.summary, torch=str(torch.__version__), numpy=np.__version__,
                threads=args.threads, profile="a8-qdq" if args.a8 else "f32",
                layers=27 if args.vision else args.layers, result=key, bytes_read=ckpt.bytes_read,
                sha256=digest(arrays[key].tobytes()), shape=list(arrays[key].shape))
    if not args.vision:
        values, top = out[key][-1].topk(5)
        meta.update(ids=out["ids"].tolist(), top5=top.tolist(), values=values.tolist())
    if args.check:
        verify(args.check, arrays, meta)
    np.savez(args.out, **arrays, metadata=json.dumps(meta, sort_keys=True))
    print(json.dumps(dict(meta, seconds=round(time.monotonic() - start, 3),
                          max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__ == "__main__":
    main()
