"""Encode a single image, or export the exact L0 stages with --fixture."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .image import MAX_BYTES, preprocess
from .tower import Tower, reader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="INT4 directory or BF16 vit.safetensors")
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--fixture", nargs="?", const="64x96", choices=("64x96", "256x288"))
    p.add_argument("--hip-device", type=int, choices=(0, 1), help="use make -C engine/vision HIP library")
    args = p.parse_args()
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
    if args.hip_device is None:
        tower = Tower(reader(args.model))
    else:
        from .hip import HipTower

        tower = HipTower(reader(args.model), args.hip_device)
    x = tower.encode(pixels, trace=trace if args.fixture else None)
    done = perf_counter()
    trace["image_features"] = x
    arrays = {k: v.contiguous().numpy() for k, v in trace.items()}
    metadata = {
        "profile": "f32",
        "hip_device": args.hip_device,
        "threads": 4,
        "layers": 27,
        "result": "image_features",
        "shape": list(x.shape),
        "torch": str(torch.__version__),
        "sha256": hashlib.sha256(arrays["image_features"]).hexdigest(),
        "preprocess_s": ready - begin,
        "tower_s": done - ready,
    }
    np.savez(args.out, metadata=json.dumps(metadata), **arrays)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
