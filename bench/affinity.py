"""Pin before importing any BLAS/torch runtime. No unpinned fallback."""

import argparse
import json
import os
import subprocess
import sys

UNSAFE = frozenset({9, 11, 21, 23})


def safe_set(allowed):
    result = set(allowed) - UNSAFE
    if not result:
        raise RuntimeError("no safe CPUs in inherited affinity")
    return sorted(result)


def _windows(mask=None):
    import ctypes as c

    lib = c.WinDLL("kernel32", use_last_error=True)
    process = c.c_void_p(-1)  # current process pseudo-handle
    if mask is not None and not lib.SetProcessAffinityMask(process, c.c_size_t(mask)):
        raise c.WinError(c.get_last_error())
    current, system = c.c_size_t(), c.c_size_t()
    if not lib.GetProcessAffinityMask(process, c.byref(current), c.byref(system)):
        raise c.WinError(c.get_last_error())
    return {i for i in range(8 * c.sizeof(current)) if current.value & (1 << i)}


def allowed():
    return _windows() if os.name == "nt" else os.sched_getaffinity(0)


def pin():
    cpus = safe_set(allowed())
    if os.name == "nt":
        _windows(sum(1 << i for i in cpus))
    else:
        os.sched_setaffinity(0, cpus)
    if sorted(allowed()) != cpus:
        raise RuntimeError("failed to apply CPU mask")
    # Do not let inherited OpenMP places widen the mask in the L7 loader.
    for name in ("GOMP_CPU_AFFINITY", "KMP_AFFINITY"):
        os.environ.pop(name, None)
    os.environ["OMP_PLACES"] = ",".join(f"{{{i}}}" for i in cpus)
    os.environ["OMP_PROC_BIND"] = "close"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(min(4, len(cpus)))
    return cpus


def check():
    """Short exact-in-FP32 GEMM canary; not a stress test or hardware certification."""
    import numpy as np

    a = np.arange(128**2, dtype=np.int64).reshape(128, 128) % 31 - 15
    ref = a @ a.T
    x = a.astype(np.float32)
    for _ in range(8):
        if not np.array_equal(x @ x.T, ref) or UNSAFE.intersection(allowed()):
            raise RuntimeError("CPU canary failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cpus = pin()
    if args.check:
        check()
    print(
        json.dumps({"affinity": cpus, "canary": "passed" if args.check else "not_run"}),
        file=sys.stderr,
        flush=True,
    )
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if cmd:
        if os.name != "nt":
            os.execvp(cmd[0], cmd)
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
