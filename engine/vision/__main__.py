"""Encode a single image, or export the exact L0 stages with --fixture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .image import MAX_BYTES, preprocess
from .hip import HipTower, PRECISIONS
from .tower import Tower, reader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="INT4 directory or BF16 vit.safetensors (local towers)")
    p.add_argument("--remote", metavar="URL", help="encode on a remote vision server (engine.vision.remote_server)")
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--fixture", nargs="?", const="64x96", choices=("64x96", "256x288", "1024x1024", "2048x2048"))
    p.add_argument("--hip-device", type=int, choices=(0, 1), help="use make -C engine/vision HIP library")
    p.add_argument("--precision", choices=PRECISIONS, default="fp32",
                   help="gfx1201: fp16x2 compensated WMMA, bf16/fp16 approximate; gfx906: fp16 DOT2, else FP32")
    args = p.parse_args()
    if args.remote and (args.hip_device is not None or args.precision != "fp32"):
        p.error("--remote cannot be combined with --hip-device or --precision")
    if not args.remote and args.model is None:
        p.error("--model is required without --remote")
    if args.hip_device is None and args.precision != "fp32" and not args.remote:
        p.error("--precision requires --hip-device")
    if args.out.suffix != ".npz":
        p.error("expected --out FILE.npz")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    begin = perf_counter()
    if args.fixture:
        h, w = map(int, args.fixture.split("x"))
        pixels = torch.from_numpy(np.linspace(-1, 1, h * w * 3, dtype=np.float32).reshape(h, w, 3))
    else:
        with args.image.open("rb") as f:
            pixels = preprocess(f.read(MAX_BYTES + 1))
    ready = perf_counter()
    trace = {}
    if args.remote:
        from .remote import RemoteTower
        tower = RemoteTower(args.remote, token=os.environ.get("HY4_VISION_TOKEN") or None)
    elif args.hip_device is None:
        tower = Tower(reader(args.model))
    else:
        tower = HipTower(reader(args.model), args.hip_device, precision=args.precision)
    # Large fixtures (and remote towers) retain final features only.
    stages = bool(args.fixture) and not args.remote and pixels.shape[0] * pixels.shape[1] <= 1024 * 16**2
    start = perf_counter()
    x = tower.encode(pixels, trace=trace if stages else None)
    done = perf_counter()
    trace["image_features"] = x
    arrays = {k: v.contiguous().numpy() for k, v in trace.items()}
    metadata = {
        "profile": "remote" if args.remote else ("f32" if args.precision == "fp32" else args.precision),
        "remote": args.remote,
        "hip_device": args.hip_device,
        "threads": 4,
        "layers": 27,
        "result": "image_features",
        "shape": list(x.shape),
        "torch": str(torch.__version__),
        "sha256": hashlib.sha256(arrays["image_features"]).hexdigest(),
        "preprocess_s": ready - begin,
        "tower_s": done - ready,
        "encode_ms": (done - start) * 1000,
    }
    np.savez(args.out, metadata=json.dumps(metadata), **arrays)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
