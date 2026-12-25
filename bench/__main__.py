"""Locked Hy4.1 evaluation. Missing engines are never counted as model passes."""

import argparse
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from .affinity import pin

HERE = Path(__file__).resolve().parent


def options():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""From the repo root (Python >=3.11, NumPy, Jinja2, tokenizers, jsonschema;
CPU torch + Pillow for images; safetensors only for an extracted vision file):
  python -m bench.affinity --check
  python -m bench parity GOLD_DIR --case vit --candidate CANDIDATE_DIR
  python -m bench replay
  python -m bench decode --model MODEL --target engine/target/build/target --case code.fix
  python -m bench needle --model MODEL --length 4096 --export
  python -m bench qa --model MODEL --vit MODEL
  python -m bench wire --endpoint http://127.0.0.1:8000

For live QA/recall add --endpoint; recall also needs --context (prompt + >=32).
The decoder uses oak's two idle checks, GPU lock and 30s watchdog per pair.
Without an endpoint, image/prompt fixture PASS is NOT model correctness.
Exit 0: all selected checks passed, 1: failed, 2: blocked or invalid CLI.""",
    )
    p.add_argument("--out", type=Path, help="new directory (default bench/out/<UTC>)")
    commands = p.add_subparsers(dest="mode", required=True)
    parity = commands.add_parser("parity", help="check L0 <case>.npz files")
    parity.add_argument("directory", type=Path)
    parity.add_argument("--case", choices=("two", "smoke", "a8", "full", "draft", "vit"))
    parity.add_argument("--candidate", type=Path, help="optional same-profile NPZ directory")
    commands.add_parser("replay", help="audit existing L7 six-case ledger, not a new benchmark")
    decode = commands.add_parser("decode", help="oak: guarded paired serial/adaptive target checks")
    decode.add_argument("--target", required=True, type=Path)
    decode.add_argument("--case")
    needle = commands.add_parser("needle", help="construct inputs or test server recall")
    needle.add_argument("--length", type=int, choices=(4096, 32768, 131072))
    needle.add_argument("--depth", type=int, choices=(10, 50, 90))
    needle.add_argument("--context", type=int, help="physical positions, required for live recall")
    needle.add_argument("--export", action="store_true", help="save exact IDs and expected answers")
    qa = commands.add_parser("qa", help="paired RED/BLUE images; answer scoring requires --endpoint")
    qa.add_argument("--vit", type=Path, help="also measure a local CPU tower")
    wire = commands.add_parser("wire", help="raw fixture plus optional live tools round trip")
    for sub in (decode, needle, qa):
        sub.add_argument("--model", type=Path, required=True, help="checkpoint metadata directory")
    for sub in (wire, needle, qa):
        sub.add_argument("--endpoint", help="HTTP(S) base, excluding /v1/chat/completions")
        sub.add_argument("--served-model", default="Hy4.1-flash-INT4")
    args = p.parse_args()
    if args.mode == "needle" and args.endpoint and args.context is None:
        p.error("provide actual --context for live recall")
    return args


class Results:
    def __init__(self, folder, manifest):
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        self.failed = self.blocked = 0
        self.save_manifest(manifest)
        print(folder, file=sys.stderr)

    def save_manifest(self, manifest):
        (self.folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")

    @contextmanager
    def guard(self, case_id, mode, **info):
        from .decode import Mismatch

        row = dict(
            case_id=case_id,
            mode=mode,
            metrics={},
            output_ids_digest=None,
            first_diff=None,
            stop=None,
            error=None,
            state="PASS",
            **info,
        )
        start = perf_counter()
        try:
            yield row
        except (
            FileNotFoundError,
            ModuleNotFoundError,
            BlockingIOError,
            ConnectionError,
            TimeoutError,
        ) as exc:
            row.update(state="BLOCKED", error=type(exc).__name__)
            if isinstance(exc, BlockingIOError):
                row["error"] = str(exc)
            self.blocked += 1
        except (
            ArithmeticError,
            EOFError,
            HTTPException,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            # Do not log raw server replies, arguments, credentials, or command lines.
            error = type(exc).__name__
            if type(exc) in (ValueError, EOFError, ArithmeticError) or isinstance(exc, Mismatch):
                error += ": " + str(exc)[:240]
            row.update(state="FAIL", error=error)
            if isinstance(exc, Mismatch):
                row["first_diff"] = exc.index
            self.failed += 1
        else:
            if mode == "setup":
                return  # A successful preflight is not an extra passing case.
        row["elapsed_s"] = perf_counter() - start
        with (self.folder / "results.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(case_id, mode, row["state"], row["error"] or "", flush=True)

    def record(self, case_id, mode, run, **info):
        with self.guard(case_id, mode, **info) as row:
            metrics = run()
            json.dumps(metrics, allow_nan=False)
            row.update(
                metrics=metrics,
                stop=metrics.get("stop"),
                output_ids_digest=metrics.get("output_ids_digest"),
            )
            if metrics.get("correct") is False:
                raise ValueError("incorrect answer or non-stop finish")
        return row["metrics"] if row["state"] == "PASS" else None


def run(args, out):
    from . import decode, parity, probes
    from .prompts import DEPTHS, LENGTHS, Codec, cases, digest
    from .wire import Client

    if args.mode == "parity":
        for key in [args.case] if args.case else parity.GOLD:
            name = key + ".npz"
            path = args.candidate / name if args.candidate else None
            out.record(key, "parity", partial(parity.check, key, args.directory / name, path))
        return
    client = Client(args.endpoint, args.served_model) if getattr(args, "endpoint", None) else None
    if args.mode == "wire":
        out.record("hy4.bytes", "raw", probes.raw_wire)
        if client:
            out.record("hy4.live", "sse", lambda: probes.wire_case(client))
        return
    codec = Codec(args.model) if hasattr(args, "model") else None
    if args.mode == "qa":
        tower = None
        if args.vit:
            from engine.vision.tower import Tower, reader

            tower = Tower(reader(args.vit))
        pair = []
        for swap, name in enumerate(("RED", "BLUE")):
            stats = out.record(
                name,
                "qa" if client else "image_fixture",
                partial(probes.image_case, codec, swap, tower=tower, client=client),
            )
            if stats:
                pair.append(stats)
        if len(pair) == 2:
            a, b = pair
            out.record(
                "swap",
                "image_identity",
                lambda: {
                    "correct": (
                        a["image_sha256"] != b["image_sha256"]
                        and a["input_digest"] == b["input_digest"]
                        and (not tower or a["feature_sha256"] != b["feature_sha256"])
                    )
                },
            )
        return
    if args.mode == "needle":
        target = (out.folder / "inputs.jsonl").open("x") if args.export else nullcontext()
        with target as export:
            for length in [args.length] if args.length else LENGTHS:
                for depth in [args.depth] if args.depth else DEPTHS:
                    context = length + 32 if args.context is None else args.context
                    out.record(
                        f"needle.{length}.{depth}",
                        "recall" if client else "prompt_fixture",
                        partial(
                            probes.retrieval, codec, length, depth, context, export=export, client=client
                        ),
                    )
        return

    results = {}
    if args.mode == "replay":
        for name, metrics in decode.replay():
            results[name] = out.record(name, "ledger_replay", lambda metrics=metrics: metrics)
    else:

        def skipped():
            raise BlockingIOError("aborted after earlier model failure")

        for name, ids, cap in cases(codec):
            if args.case and args.case != name:
                continue
            # Do not launch more model loads after a failed guard/watchdog.
            job = (
                skipped
                if out.failed or out.blocked
                else partial(decode.live, args.target, args.model, ids, cap)
            )
            results[name] = out.record(
                name, "paired", job, input_digest=digest(ids), prompt_tokens=len(ids), cap=cap
            )
    if not results:
        raise ValueError("unknown case")
    by_domain = {}
    for key, metrics in results.items():
        if metrics:
            by_domain.setdefault(key.split(".")[0], []).append(metrics)
    good = [m for m in results.values() if m]
    summary = {
        "total": decode.aggregate(good),
        "completed": [k for k in results if results[k]],
        "partial": bool(out.failed or out.blocked),
        "by_domain": {key: decode.aggregate(group) for key, group in by_domain.items()},
    }
    (out.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["total"]))


def main():
    args = options()
    cpus = pin()
    from .prompts import CASES, FILES, SEED

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    git = subprocess.run(
        ["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    manifest = {
        "mode": args.mode,
        "utc": stamp,
        "revision": git.stdout.strip() or None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "affinity": cpus,
        "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
        "served_model": getattr(args, "served_model", None) if getattr(args, "endpoint", None) else None,
        "seed": SEED,
        "effort": ["high", "no_think"] if args.mode == "wire" else "no_think",
        "temperature": 0,
        "expected_checkpoint": FILES,
        "cases_sha256": sha256(CASES.read_text(encoding="utf8").encode()).hexdigest(),
        "live_http": bool(getattr(args, "endpoint", None)),
        "context": getattr(args, "context", None),
        "graph": os.environ.get("HY4_GRAPH") == "1",
    }
    out = Results(args.out or HERE / "out" / stamp, manifest)
    with out.guard(args.mode, "setup"):
        if args.mode == "decode":
            if not args.target.is_file():
                raise BlockingIOError("missing target executable")
            manifest.update(
                engine_sha256=sha256(args.target.read_bytes()).hexdigest(),
                paired_order="serial,adaptive",
                prefix="fresh",
                watchdog_s=30,
            )
            if "HY4_RANKS" in os.environ:
                ranks = Path(os.environ["HY4_RANKS"])
                manifest["ranks_sha256"] = sha256(ranks.read_bytes()).hexdigest()
            out.save_manifest(manifest)
        run(args, out)
    return 1 if out.failed else 2 if out.blocked else 0


if __name__ == "__main__":
    sys.exit(main())
