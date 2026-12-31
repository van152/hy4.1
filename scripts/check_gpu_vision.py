#!/usr/bin/env python3
"""On the GPU machine: compare GpuTower (fp16/fp32) with the CPU Tower and time it.

Run from a checkout/copy of the repository (needs torch CUDA, numpy, safetensors):

  python scripts/check_gpu_vision.py --model /path/to/Hy4.1-flash-vit-BF16.safetensors

Prints max abs / mean abs / relative L2 error against the CPU tower for the
64x96, 256x288 and 512x512 fixtures, then fp16/fp32 timings at 768..2048.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.vision.gpu_tower import GpuTower  # noqa: E402
from engine.vision.tower import Tower, reader  # noqa: E402


def fixture(h, w):
    return torch.from_numpy(np.linspace(-1, 1, h * w * 3, dtype=np.float32).reshape(h, w, 3))


def stats(a, b):
    a = a.float()
    b = b.float()
    d = (a - b).abs()
    rel = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a))
    return "maxabs=%.6f meanabs=%.7f relL2=%.7f" % (float(d.max()), float(d.mean()), rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hy4.1-flash-vit-BF16.safetensors")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--skip-cpu", action="store_true", help="timings only, no CPU reference")
    ap.add_argument("--quick", action="store_true", help="skip fixtures above 256x288")
    args = ap.parse_args()
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    towers = {"fp16": GpuTower(reader(args.model), device="cuda", precision="fp16")}
    towers["fp32"] = GpuTower(reader(args.model), device="cuda", precision="fp32")
    print("gpu:", torch.cuda.get_device_name(0), "torch", torch.__version__)
    cpus = None if args.skip_cpu else Tower(reader(args.model))
    cases = [("64x96", (64, 96)), ("256x288", (256, 288))]
    if not args.quick:
        cases.append(("512x512", (512, 512)))
    for name, (h, w) in cases:
        pixels = fixture(h, w)
        ref = None
        if cpus is not None:
            t0 = time.perf_counter()
            ref = cpus.encode(pixels)
            print("%-8s cpu %.2fs" % (name, time.perf_counter() - t0), flush=True)
        for prec, tower in towers.items():
            t0 = time.perf_counter()
            out = tower.encode(pixels)
            dt = time.perf_counter() - t0
            extra = "" if ref is None else " " + stats(ref, out)
            print("%-8s %-4s %.3fs rows=%d%s" % (name, prec, dt, out.shape[0], extra), flush=True)
        torch.cuda.empty_cache()
    for prec, sizes in (("fp16", (512, 1024, 1536, 2048)),
                        ("fp32", (512, 1024) if args.quick else (512, 1024, 1536))):
        tower = towers[prec]
        for hw in sizes:
            img = torch.rand(hw, hw, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
            best = None
            for _ in range(2):
                t0 = time.perf_counter()
                out = tower.encode(img)
                dt = time.perf_counter() - t0
                best = dt if best is None else min(best, dt)
            print("timing %dx%d %-4s %.3fs rows=%d" % (hw, hw, prec, best, out.shape[0]), flush=True)
            del img, out
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
