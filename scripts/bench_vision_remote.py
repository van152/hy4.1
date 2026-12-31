#!/usr/bin/env python3
"""Measure a running remote vision tower from the client side (oak).

  .venv/bin/python scripts/bench_vision_remote.py --url http://192.168.137.1:8765 \
      --image /tmp/testimg.png [--fixtures] [--cache-mb 0]

Prints health, preprocess time, per-call wall time with and without the client
feature cache, and (with --fixtures) single cold calls for standard fixtures.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.vision.image import MAX_BYTES, preprocess  # noqa: E402
from engine.vision.remote import RemoteTower  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--fixtures", action="store_true", help="also run 64x96/256x288/1024/2048 fixtures")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--cache-mb", type=float, default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    tower = RemoteTower(args.url, cache_mb=args.cache_mb)
    print("health", tower.health())
    if args.image:
        t0 = time.perf_counter()
        pixels = preprocess(args.image.read_bytes()[: MAX_BYTES + 1])
        prep = time.perf_counter() - t0
        print("image", args.image, tuple(pixels.shape[:2]), "preprocess %.3fs" % prep)
        for label, cache in (("no-cache", 0), ("cache", 256)):
            probe = RemoteTower(args.url, cache_mb=cache)
            probe.health()
            for i in range(args.reps):
                t0 = time.perf_counter()
                out = probe.encode(pixels)
                print("  %s call %d %.4fs shape=%s" % (label, i, time.perf_counter() - t0, tuple(out.shape)))
    if args.fixtures:
        for name, (h, w) in (("64x96", (64, 96)), ("256x288", (256, 288)),
                             ("1024x1024", (1024, 1024)), ("2048x2048", (2048, 2048))):
            pixels = torch.from_numpy(np.linspace(-1, 1, h * w * 3, dtype=np.float32).reshape(h, w, 3))
            probe = RemoteTower(args.url, cache_mb=0)
            t0 = time.perf_counter()
            out = probe.encode(pixels)
            print("fixture %-9s %.3fs shape=%s" % (name, time.perf_counter() - t0, tuple(out.shape)))


if __name__ == "__main__":
    main()
