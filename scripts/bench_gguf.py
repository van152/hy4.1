#!/usr/bin/env python3
"""Standalone microbench, no model load or target link. Run with ROCm on PATH.
Example: python scripts/bench_gguf.py var/Hy4.1-GSQ-RCO --devices 0 1
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"


def fragment(path, start, stop):
    source = path.read_text()
    i = source.index(start)
    return source[i:source.index(stop, i)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--batch", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8])
    parser.add_argument("--jobs", type=int, choices=range(1, 65), default=64)
    args = parser.parse_args()
    manifest = json.loads((args.model / "gguf_experts.json").read_text())
    with tempfile.TemporaryDirectory(prefix="hy4-gguf-") as tmp:
        work = Path(tmp)
        # Compile just the two projection bodies from the worktree. Missing
        # markers are fatal: never run an old binary after a failed build.
        (work / "w4.inc").write_text(fragment(ENGINE / "kernels/moe.hip",
                                              "constexpr int lanes", "// Select top-16"))
        (work / "planes.inc").write_text(fragment(ENGINE / "target/ops.hip",
                                                  "__device__ __forceinline__ __half2 qh_bits",
                                                  "__device__ __forceinline__ void q4_scale_min"))
        with open(manifest["gguf"], "rb") as f:
            for kind in ("Q2", "Q3"):
                layer = next(e for e in manifest["experts"].values()
                             if all(e[p]["type"] == kind + "_K" for p in ("gate", "up", "down")))
                for part in ("gate", "up", "down"):
                    t = layer[part]
                    f.seek(t["offset"])
                    (work / f"{kind}_{part}.bin").write_bytes(f.read(t["bytes"] // 512 * 64))
        exe = work / "bench"
        subprocess.run(["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1201",
                        "--offload-arch=gfx906:sramecc+:xnack-", "-I", str(work),
                        "-I", str(ENGINE / "kernels"), "-I", str(ENGINE / "core"),
                        str(ENGINE / "target/bench_gguf.hip"), "-o", str(exe)], check=True)
        print("Median us / effective GB/s (weight bytes only); U=gate+up, D=down", flush=True)
        for dev in args.devices:
            for batch in args.batch:
                subprocess.run([str(exe), str(dev), str(batch), str(args.jobs)], cwd=work, check=True)


if __name__ == "__main__":
    main()
