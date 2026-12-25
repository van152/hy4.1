"""Offline CPU regression gate; no SSH, GPU, downloads or publication.

Run python -m bench.offline_gate [--no-write] from the repository root.
Needs Python >=3.11, NumPy, Pillow, CPU torch, safetensors, openai, anthropic,
engine/server/requirements.txt,
pwsh 7.2+, Bash (Git Bash or HY4_TEST_BASH on Windows), and an AVX2/FMA
host with a GCC-compatible C++17 driver (CXX, or
c++/g++/clang++/zig c++ on PATH). On Linux, HY4_TEST_OAK=1 also runs the
compiled affinity/loader fixtures that require oak's exact SMT/L3 topology.
HY4_MODEL / HY4_TEST_MODEL and HY4_VIT optionally enable local checkpoint tests.
HY4_TEST_TENSORS, HY4_TEST_ORDER and HY4_TEST_EXPERTS select the audited L24
manifest, rank order and W4/HYCB pairs instead of synthetic loader fixtures.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import affinity
else:
    import affinity

ROOT = Path(__file__).resolve().parents[1]
LANE = "L28-final-unification-v3"
LEDGER = ROOT / "control" / "ledger" / (LANE + ".json")
HOTSET = ROOT / "tracks" / "hotset"
PYTHON = [sys.executable, "-B"]
SUITES = (
    "bench.test_ab_runner", "engine.kernels.test_a70r_pack",
    "bench.test_suite", "bench.test_wire", "bench.test_offline_gate",
    "engine.server.test_codec", "engine.server.test_http",
    "engine/target/test_compare.py", "engine.vision.test_vision",
    "engine.vision.test_hip", "engine/kernels/cold_mixedbit.test.py",
    "control.test_recovery", "control.test_recovery_guard",
)
# Do not turn an import error, skipped class or newly skipped local test green.
EXTERNAL = {
    **{f"bench.test_suite.RealTokenizerTests.test_{name}": "HY4_MODEL"
       for name in ("locked", "needles", "qa_template", "stale_cache")},
    "engine.server.test_codec.CodecTests.test_real_template": "HY4_TEST_MODEL",
    "engine.server.test_http.HTTPTests.test_native_cpu_turns": "HY4_TEST_MODEL",
    "engine.server.test_http.HTTPTests.test_native_vision": "HY4_TEST_MODEL",
    "engine.vision.test_vision.Vision.test_oracle": "HY4_VIT",
    "engine.vision.test_hip.Native.test_small": "HY4_VIT",
    "engine.vision.test_hip.Native.test_rect": "HY4_VIT",
    "engine.vision.test_hip.Native.test_full_device": "HY4_VIT_DEVICE",
}
MOE = "engine/kernels/moe_avx2.cpp"
HYCB = "engine/kernels/cold_mixedbit.cpp engine/kernels/cold_mixedbit.pack.cc"
# Explicit list: a deleted source or test must fail, not disappear from discovery.
CPP = {
    "affinity": ("engine/core/cpu_affinity.test.cc", "allowed=", " places="),
    "loader": (f"engine/core/tier_loader.test.cc {HYCB} {MOE}", "budget PASS ceiling=61203283968",
               "A0 server 4096 fp32 dry charge=61194545376", "mixedbit PASS workers=",
               "m=1..8 bulk=17 bitwise hot=0,511 cold=1,510 cache faults=4"),
    "greedy": ("engine/target/test_greedy.cpp", "CPU greedy key vs host PASS"),
    "overlap": ("engine/target/tests/overlap.cpp engine/target/routing.cpp engine/target/memory.cpp "
                "engine/runtime/engram.cpp engine/kernels/cold_mixedbit.cpp",
                "A0+B25 head return, 41 layers x K1..8 overlap, AIO and failure drain PASS"),
    "profiles": ("engine/target/test_profiles.cpp", "98 profile pairs, chain, rollback and fail-stop PASS"),
    "morph": ("engine/core/morph.test.cc", "loader A0/B25 original slices, epochs, pressure, rollback, poison PASS"),
    "engram": ("engine/core/engram.test.cc engine/runtime/engram.cpp", "Engram PASS"),
    "decode": ("engine/target/test_decode.cpp", "L9->L10 44 handoffs PASS",
               "cascade 64 cases, 28 rollback cases, 224 first-round rows pruned PASS",
               "rollback, worker PASS"),
    "kv": ("engine/target/test_kv.cpp", "full-touch legs A0=164 B25=86 PASS", "Q8 rows="),
    "hybrid": ("engine/runtime/bench_hybrid.cpp", "hybrid greedy CPU checks PASS"),
    "mixedbit": (f"engine/kernels/cold_mixedbit.test.cc {HYCB} {MOE}",
                 *(f"m={m} mixed scalar + W4, F32/QDQ exact" for m in range(1, 9)),
                 "frozen CPU/GPU routing PASS", "PASS HYCB 2379008/3649536"),
    "prefill": (f"engine/prefill/check.cpp {MOE}", "schedules=162", "AVX2 m=1..8 decode+grouped exact"),
    "hotset": ("tracks/hotset/simulate.cpp", "policy k layer domain start blocks gpu0 gpu1 ram fills"),
}
LIBS = {"hycb": HYCB, "vit_replay": "engine/vision/test_replay.cpp"}


def compiler():
    explicit = os.getenv("CXX")
    if explicit:
        driver = explicit.removesuffix(" c++")
        return [driver, "c++"] if Path(driver).stem.lower() == "zig" else [driver]
    for name in ("c++", "g++", "clang++", "zig"):
        if shutil.which(name):
            return [name, "c++"] if name == "zig" else [name]
    if importlib.util.find_spec("ziglang"):
        return [*PYTHON, "-m", "ziglang", "c++"]
    raise FileNotFoundError("set CXX to a C++17 driver or zig")


def run(cmd, *, cwd=ROOT, suite=False, **kwargs):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=600, check=False,
                            encoding="utf-8", errors="replace", **kwargs)
    if result.returncode and not suite:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{Path(cmd[0]).name} exit {result.returncode}: {detail[-500:]}")
    return result


def python_suite(name, lib=None):
    args = [name] if name.endswith(".py") else ["-m", "unittest", name]
    if lib is not None:
        args.append(lib)
    result = run([*PYTHON, *args, "-v"], suite=True)
    log = result.stderr
    skipped = re.findall(r"^\w+ \(([\w.]+)\) \.\.\. skipped ", log, re.MULTILINE)
    for case in skipped:
        if case not in EXTERNAL or os.getenv(EXTERNAL[case]):
            raise ValueError(f"unexpected skip: {case}")
    stats = {"skipped_external": {case: EXTERNAL[case] for case in skipped}} if skipped else {}
    if result.returncode:
        errors = re.findall(r"^(?:ERROR|FAIL|\w+Error): .+$", log, re.MULTILINE)
        reason = "; ".join(dict.fromkeys(errors)) or log.strip().split("\n")[-1]
        return {**stats, "status": "FAIL", "error": f"exit {result.returncode}: {reason[:400]}"}
    if name == "engine.server.test_http" and not re.search(r"^test_native_profile \(", log, re.MULTILINE):
        raise ValueError("missing native --profile code loopback")
    summary = re.search(r"^Ran (\d+) tests? in [^\n]+\s+OK(?: \(skipped=(\d+)\))?\s*\Z", log, re.MULTILINE)
    if not summary or int(summary[2] or 0) != len(skipped) or int(summary[1]) <= len(skipped):
        raise ValueError("missing or incomplete unittest result")
    return {"passed": int(summary[1]) - len(skipped), **stats}


def powershell():
    log = run(["pwsh", "-NoProfile", "-NonInteractive", "-File", "control/test_recovery.ps1"],
              env=dict(os.environ, HY4_OFFLINE_GATE_ACTIVE="1", HY4_OFFLINE_PYTHON=sys.executable)).stdout
    cases = re.findall(r"^PASS (\S+)$", log, re.MULTILINE)
    expected = ("plan dirty-plan branch origin wrong dirty gate red partial manifest ssh empty no-H "
                "extra stale moved dry dirty-late push missing verify extras success "
                "w16-split w16-miss w16-ok").split()
    if cases != expected:
        raise ValueError("missing or duplicate recovery verdicts")
    return {"passed": len(cases)}


def domain_profiles(work):
    # Git autocrlf affects .order on Windows. Validate the original IDs and
    # separators, normalizing ONLY checkout line endings in a private copy.
    for name in ("domain_profiles.py", "analyze.py", "routes.npz"):
        shutil.copyfile(HOTSET / name, work / name)
    orders = work / "profiles"
    orders.mkdir()
    for path in (HOTSET / "profiles").glob("*.order"):
        (orders / path.name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    result = json.loads(run([*PYTHON, work / "domain_profiles.py", "--metrics"]).stdout)
    hits = result["cases"]["l5"]["hits"]
    if (result["ids_per_order"] != 20992 or len(result["sha256"]) != 8 or
            (hits["global"]["code"], hits["code"]["code"]) != (73371, 109378)):
        raise ValueError("L5 profile coverage or held-out hits changed")
    return {"orders": len(result["sha256"]), "ids_per_order": result["ids_per_order"],
            "code_hits": hits["code"]["code"]}


def memory_envelope():
    doc = ROOT / "docs/research/R2-wave15-memory-envelope.md"
    # Use the actual Wave 15 solver and its assertions, not a second planner.
    _, block = doc.read_text(encoding="utf-8").split("```python\n# wave15_solver\n")
    source, end, _ = block.partition("\n```")
    if not end:
        raise ValueError("unterminated Wave 15 solver")
    result = json.loads(run([*PYTHON, "-"], input=source).stdout)
    guard = result["guard"]
    if (len(result["test"]) != 8 or guard["len"] != 64 or
            guard["worst"][-1] != 44285140064 or guard["max_panel"] != 3399424):
        raise ValueError("Wave 15 envelope changed")
    return {"cases": guard["len"], "host_limit_bytes": 57 << 30,
            "worst_mixed_bytes": guard["worst"][-1], "max_panel_bytes": guard["max_panel"]}


def oak_only(name):
    return (sys.platform.startswith("linux") and name in ("cpp:affinity", "cpp:loader")
            and os.getenv("HY4_TEST_OAK", "0") == "0")


def loader_result(output):
    if output.count("policies=5 PASS") != 5 or output.count("rejected and drained ") != 7:
        raise ValueError("incomplete loader policy/drain coverage")
    source = "audited" if os.getenv("HY4_TEST_TENSORS") else "fixture"
    teacher = bool(os.getenv("HY4_TEST_EXPERTS"))
    if f"teacher={int(teacher)} m=1..8" not in output:
        raise ValueError("unexpected mixedbit teacher")
    expected = {(t, n, kv, vit) for t in ("A0", "B25") for n in (4096, 32768, 131072)
                for kv in ("bf16", "q8_0", "fp32") if n == 4096 or kv != "fp32" for vit in (0, 1)}
    rows = re.findall(rf"^{source} (A0|B25) (\d+) (\w+) extra_vit=([01]) slots=[\d,]+ "
                      r"charge=(\d+) slack=(\d+) saved=(\d+) w4=\S+$", output, re.MULTILINE)
    static = re.findall(r"^HYCB static code PASS (A0|B25) (\d+) (bf16|q8_0)$", output, re.MULTILINE)
    if len(static) != 12 or {(t, int(n), kv, 0) for t, n, kv in static} != {
            key for key in expected if key[2] != "fp32" and not key[3]}:
        raise ValueError("incomplete mixedbit profile coverage")
    savings, slack = [], []
    for topology, n, kv, vit, charge, free, saved in rows:
        key = topology, int(n), kv, int(vit)
        if key not in expected or int(charge) + int(free) != 57 << 30 or int(free) <= 0:
            raise ValueError(f"invalid admission: {key}")
        expected.remove(key)
        if kv != "fp32" and vit == "0":
            savings.append(int(saved))
            slack.append(int(free))
    if expected:
        raise ValueError(f"incomplete admission: {sorted(expected)}")
    return dict(source=source, teacher=teacher, admission=len(savings), with_controls=len(rows),
                static_code=len(static),
                saved_bytes=[min(savings), max(savings)], min_slack_bytes=min(slack))


def native(work, name, sources, *markers):
    shared = name in LIBS
    suffix = (".dll" if os.name == "nt" else ".so") if shared else (".exe" if os.name == "nt" else "")
    binary = work / (("test_decode" if name == "decode" else name) + suffix)
    flags = ["-std=c++17", "-O2", "-mavx2", "-mfma", "-ffp-contract=off", "-pthread"]
    if name == "loader":
        flags.append("-DHY4_TEST_MIXEDBIT")
    elif name == "overlap":
        flags += ["-Iengine/target/tests/mock", "-Iengine/target"]
    if shared:
        flags += ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
    run([*compiler(), *flags, *sources.split(), "-o", binary])
    if not binary.is_file():
        raise FileNotFoundError(f"compiler did not produce {binary.name}")
    if shared:
        return  # ABI + execution are checked in the dependent Python suites.
    if oak_only("cpp:" + name):
        return {"status": "SKIP_EXTERNAL", "reason": "compiled; run on oak Linux with HY4_TEST_OAK=1"}
    if name in ("loader", "profiles", "morph"):
        env = os.environ.copy()
        if name == "loader":
            for key in ("HY4_TEST_TENSORS", "HY4_TEST_ORDER", "HY4_TEST_EXPERTS"):
                if key in env:
                    env[key] = str(Path(env[key]).resolve())
            env.update(HY4_COLD_FORMAT="mixedbit", HY4_COLD_CACHE="cache")
        output = run([binary, HOTSET / "profiles.bin"], env=env, cwd=work).stdout
    elif name == "hotset":
        run([*PYTHON, HOTSET / "analyze.py"], cwd=work)
        output = run([binary], cwd=work).stdout
        (work / "build/sim.tsv").write_text(output, encoding="utf-8")
        dispatch = json.loads(run([*PYTHON, HOTSET / "report.py"], cwd=work).stdout)["dispatch"]
        if len(dispatch) != 14:
            raise ValueError("incomplete hotset replay")
    elif name == "prefill":
        trace = "from engine.prefill.bench import trace; import sys; trace(sys.argv[1])"
        output = run([*PYTHON, "-c", trace, binary]).stdout
        if output.count('"trace":') != 5:
            raise ValueError("incomplete prefill trace")
    else:
        output = run([binary]).stdout
    for marker in markers:
        if marker not in output:
            raise ValueError(f"missing {marker}")
    if name == "loader":
        return loader_result(output)
    if name == "profiles":
        rows = run([*PYTHON, HOTSET / "profiles.py", "--check", binary]).stdout.splitlines()
        _, _, _, profile, extra = map(json.loads, rows)
        code = profile["domains"]["code"]
        if (profile["topology"] != "A0" or profile["slots"] != [1265, 4339] or
                (code["hits"]["code"], code["routes"], extra["extra_owner_maps"]) != (112306, 156128, 112)):
            raise ValueError("profile ownership or code coverage changed")
        return dict(extra, code_hits=code["hits"]["code"], code_routes=code["routes"])


def verify(work, checks):
    def check(name, fn, *args):
        try:
            checks[name] = {"status": "PASS", **(fn(*args) or {})}
        except Exception as exc:  # noqa: BLE001 - each check must leave a failed verdict
            checks[name] = {"status": "FAIL", "error": str(exc)}
        if "error" in checks[name]:
            checks[name]["error"] = checks[name]["error"].replace(str(work), "<build>").replace(str(ROOT), "<repo>")
        detail = checks[name].get("error", "")
        print(f"{name}: {checks[name]['status']} {detail}".rstrip(), file=sys.stderr, flush=True)

    affinity.pin()
    affinity.check()
    checks["cpu_canary"] = {"status": "PASS"}
    # Assertions are part of both replay oracles. Never inherit a GPU selector,
    # arbitrary worker binary, or prebuilt replay library from a live environment.
    for key in ("PYTHONOPTIMIZE", "HY4_VIT_DEVICE", "HY4_REPLAY_MATH", "HY4_LOAD_TRACE",
                "HY4_EXPERT_PROFILE", "HY4_EXPERT_MAP", "HY4_EXPERT_ORDER", "HY4_BASE_SLOTS",
                "HY4_REINVEST", "HY4_RANKS", "HY4_LOAD_SYNC", "HY4_COLD", "HY4_COLD_FORMAT", "HY4_COLD_CACHE"):
        os.environ.pop(key, None)
    dll = ".dll" if os.name == "nt" else ".so"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHON_COLORS="0",
                      HF_HUB_OFFLINE="1", NO_PROXY="*", no_proxy="*",
                      HY4_TEST_CPU=str(work / ("test_decode.exe" if os.name == "nt" else "test_decode")),
                      HY4_VIT_REPLAY=str(work / ("vit_replay" + dll)))
    os.environ["HY4_TEST_SDK"] = "1"
    check("powershell", powershell)
    check("domain_profiles", domain_profiles, work)
    check("memory_envelope", memory_envelope)
    for name, spec in CPP.items():
        check("cpp:" + name, native, work, name, *spec)
    for name, sources in LIBS.items():
        check("build:" + name, native, work, name, sources)
    for suite in SUITES:
        lib = work / ("hycb" + dll) if suite.endswith("mixedbit.test.py") else None
        check("python:" + suite, python_suite, suite, lib)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-write", action="store_true", help="print JSON without updating the ledger")
    args = parser.parse_args(argv)
    if os.getenv("HY4_OFFLINE_GATE_ACTIVE"):
        parser.error("recursive offline gate: mock python in control/test_recovery.ps1")
    checks = {}
    try:
        with tempfile.TemporaryDirectory(prefix="build-offline-", dir=ROOT) as folder:
            verify(Path(folder), checks)
    except Exception as exc:  # noqa: BLE001 - preserve the failure ledger on setup/cleanup errors
        checks["setup"] = {"status": "FAIL", "error": str(exc)}
    required = {"cpu_canary", "powershell", "domain_profiles", "memory_envelope",
                *("cpp:" + name for name in CPP), *("build:" + name for name in LIBS),
                *("python:" + name for name in SUITES)}
    if missing := required - checks.keys():
        checks["missing"] = {"status": "FAIL", "required": sorted(missing)}
    passed = all(check["status"] == "PASS" or (check["status"] == "SKIP_EXTERNAL" and oak_only(name))
                 for name, check in checks.items())
    totals = {
        "checks_passed": sum(c["status"] == "PASS" for c in checks.values()),
        "python_passed": sum(c.get("passed", 0) for k, c in checks.items() if k.startswith("python:")),
        "powershell_passed": checks.get("powershell", {}).get("passed", 0),
        "skipped_external": sum(len(c.get("skipped_external", {})) + (c["status"] == "SKIP_EXTERNAL")
                                for c in checks.values()),
    }
    result = {"lane": LANE, "status": "PASS" if passed else "FAIL",
              "scope": "offline CPU/mock only; no GPU, SSH or release certification",
              "totals": totals, "checks": checks}
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if not args.no_write:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=LEDGER.parent) as folder:
            temp = Path(folder) / LEDGER.name
            temp.write_bytes(data.encode("utf-8"))
            temp.replace(LEDGER)
    sys.stdout.write(data)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
