"""Real recovery verdicts against CPU-only native-shaped captures."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from control.verify_recovery import GIB, HYCB, MIB, VOCAB, VRAM, W4, check, matrix


def telemetry(topology="A0", cascade=0, chunk=0, beam=1, swap=0, feature=""):
    slots = [1300, 4299, 15393] if topology == "A0" else [2777, 2355, 15860]
    fixed = [11126001252, 0] if topology == "A0" else [5124006312, 6001994940]
    host = slots[2]*(HYCB if feature == "mixedbit" else W4)
    arena = (host+4095)//4096*4096
    charge = arena + (4*GIB if topology == "A0" else 5*GIB//2) + 512*MIB
    load = dict(load_s=12.0, topology=topology, cores=9, host_limit=57*GIB, host_charge=charge,
                host_arena=arena, host_slack=57*GIB-charge, overlap=0,
                greedy=feature if feature in ("check", "device") else "host",
                cold_format="mixedbit" if feature == "mixedbit" else "w4",
                lc_beam=beam, leaf_swap=swap, vram_cascade=cascade, chunk=chunk,
                full_prefill=True, vision=True, kv="fp32", async_load=1, ring_slots=8,
                load_jobs=24000, load_spans=45000, ranked=0, capacity=512, mla_bytes=42*512*2304,
                kv_credit=0, expert_slots=slots,
                payload_bytes=[fixed[0]+slots[0]*W4, fixed[1]+slots[1]*W4, host])
    if topology == "B25":
        load["slot_cap"] = slots[:2]
    if feature == "code":
        load.update(profile="code", profile_epoch=0, ring_slots=7)
    return [load, dict(vram_peak_bytes=[15*GIB, 15*GIB], min_available_bytes=2*GIB,
                       maxrss_KiB=(arena+256*MIB)//1024, samples=8)]


def paired(topology="A0", cascade=0, chunk=0, beam=1, swap=0, width=8, cases=None, feature=""):
    load, peak = telemetry(topology, cascade, chunk, beam, swap, feature)
    panel = HYCB if feature == "mixedbit" else W4
    # Default swap pair reproduces W16: 7+1, then a correct main at slot 0.
    if cases is None:
        cases = ("hit", "matched") if swap else ("main", "main")
    commits = [dict(dead=1, pruned=1, miss0=1, hit1=3).get(case, 2) for case in cases]
    count = sum(commits)
    tokens = [*range(10, 10+count), 120025]
    serial = dict(mode="serial", tokens=tokens, rounds=count, decoded=count,
                  prefill_us=90, wall_us=400, cold_bytes=count*panel, bulk_rows=11 if chunk else 0,
                  bulk_chunks=4 if chunk else 0, screen_rounds=0, screen_us=0, screen_d2h_bytes=0,
                  pruned_rows=0, cpu_us=3, sync_us=2, waits=4, copy_bytes=count*MIB, data_legs=4,
                  tok_s=count*2500, AL=1)
    rows = []
    tail = "0000:25:00.0" if topology == "A0" else "0000:2f:00.0"
    progress = seq = 0
    epoch = 10
    for i, (case, commit) in enumerate(zip(cases, commits)):
        slot = {"main": -1, "hit": 0, "hit1": 1, "matched": 0,
                "dead": 1, "miss": 1, "miss0": 0, "pruned": 0}[case]
        hit = int(case in ("hit", "hit1"))
        proposed = width-int(slot >= 0)
        cut = proposed-1 if case == "pruned" else int(cascade and i == len(cases)-1)
        main = proposed-cut
        pos, anchor = 11+progress, tokens[progress]
        emitted = tokens[progress+1:progress+1+commit]
        draft = [90, 91, 92, 93, 94, 95, 96]
        accepted = commit-hit-1
        draft[:accepted] = emitted[:accepted]
        sibling = emitted[slot] if hit else 80 if slot >= 0 else -1
        argmax = emitted[:accepted+1]+[21]*(main-accepted-1)
        seq += 1
        epoch += 1+cascade
        calls = [dict(append_id=seq, role="main", target_tail_bdf=tail, pos=pos, rows=main,
                      epoch=epoch, status="ok", ids=[anchor, *draft[:main-1]], argmax=argmax)]
        epoch += int(accepted+1 < main)
        target = argmax[:]
        if hit:
            seq += 1
            epoch += 1
            calls.append(dict(append_id=seq, role="sibling", target_tail_bdf=tail, pos=pos+slot+1,
                              rows=1, epoch=epoch, status="ok", ids=[sibling], argmax=[emitted[-1]]))
            target.insert(slot+1, emitted[-1])
        row = dict(pos=pos, anchor=anchor, budget=width, proposed_rows=proposed, width=main+hit,
                   pruned_rows=cut, screen_us=3*cascade, beam=beam, draft=draft, confidence=[.1]*7,
                   target=target, commit=commit, appends=calls, leaf_slot=slot, sibling=sibling,
                   leaf_hit=hit, cold_bytes=panel, copy_bytes=(main+hit)*MIB, copies=4, data_legs=2,
                   head_bytes=(main+hit)*VOCAB*4,
                   suffix_order=0, shared=0, agreement=0, price=.01, forecast_bytes=10,
                   draft_us=4, draft_readback_us=1, verify_us=20, round_us=50, cpu_us=1, waits=2,
                   sync_us=1, aio_us=0)
        if beam > 1:
            row["greedy"] = draft[:]
        rows.append(row)
        progress += commit
    n = len(rows)
    spec = dict(serial, mode="cascade" if cascade else "full", rounds=n, screen_rounds=n*cascade,
                screen_d2h_bytes=4*n*cascade, pruned_rows=sum(r["pruned_rows"] for r in rows),
                cold_bytes=panel*n, copy_bytes=sum(r["copy_bytes"] for r in rows),
                data_legs=2*n, waits=2*n, screen_us=3*n*cascade,
                AL=count/n)
    return [load, dict(fusion="post"), serial, *rows, spec, dict(matched=len(tokens)), peak]


def exercise(feature=""):
    load, peak = telemetry(feature=feature)
    head = 8 if feature == "device" else VOCAB*4 + (8 if feature == "check" else 0)
    k1 = dict(mode="decode_k1", tokens=8, top1=list(range(8)), calls_us=[1]*8,
              wall_us=8, tok_s=1000000, waits=3, cold_bytes=W4, copy_bytes=8*MIB, data_legs=2,
              head_bytes=8*head, copies=4, graph_launches=0, host_wait_us=1, aio_wait_us=0,
              cpu_us=1, graph_build_us=0)
    k8 = dict(k1, mode="verify_k8", calls_us=[8])
    replay = dict(top1_matches=8)
    if feature != "device":
        replay.update(replay_max=.001, replay_mean=.0001)
    events = [load, k1, k8, replay, peak]
    if feature:
        events.insert(1, dict(k1, mode="prefill", tokens=5, top1=[0]*5, calls_us=[1], head_bytes=5*head))
    return events


def parity():
    events = exercise()
    metric = dict(n=50, max_abs=.001, mean_abs=.0001, rel_l2=1e-5)
    for name in ("streams", "collapsed", "hidden", "L1.engram_features", "L1.engram_delta", "engram_rows"):
        events.append({name: 4 if name == "engram_rows" else metric})
    for layer in range(3):
        keys = ["q", "kv_cache", "attn_out", "streams"]
        if layer < 2:
            keys += ["index_q", "index_token", "index_k"]
        if layer:
            keys += ["merged", "shared", "route_ids", "route_weights"]
        for name in keys:
            events.append({f"L{layer}.{name}": 80 if name == "route_ids" else metric})
    for key, n in (("logits", 5), ("incremental", 5), ("verify_vs_greedy", 8)):
        events.append({key: dict(metric, top1=n, top5_ordered=n, top5_set=n, n=n*120832,
                                 top5_hits=n*5, last_top5=[0, 1, 2, 3, 4], last_values=[5, 4, 3, 2, 1])})
    return events


class Recovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, events, tag="fixture"):
        path = self.root / (tag + ".jsonl")
        path.write_text("".join(json.dumps(e)+"\n" for e in events), encoding="utf-8")
        return path

    def verify(self, events, mode="check8", topology="A0", cascade=0, chunk=0, beam=1, swap=0, feature=""):
        return check(self.write(events), mode, 9, topology, cascade, chunk, beam, swap,
                     "post", 11, 17, feature)

    def test_cap_and_telemetry(self):
        for t in ("A0", "B25"):
            self.verify(paired(t), topology=t)
            for index, bad in [(0, dict(cores=10)), (0, dict(host_limit=57*GIB+1)),
                               (0, dict(host_charge=57*GIB+1)), (0, dict(host_charge=3*GIB)),
                               (0, dict(load_s=float("nan"))), (0, dict(kv="q8_0")),
                               (0, dict(lc_beam=2)), (0, dict(leaf_swap=1)), (0, dict(async_load=True)),
                               (0, dict(load_spans=12)), (0, dict(full_prefill=False)),
                               (0, dict(vision=False)), (-1, dict(samples=0)),
                               (-1, dict(vram_peak_bytes=[1])), (-1, dict(vram_peak_bytes=[1]*2)),
                               (-1, dict(vram_peak_bytes=[10**15]*2)),
                               (-1, dict(vram_peak_bytes=[VRAM[0]-768*MIB+1, 15*GIB])),
                               (-1, dict(vram_peak_bytes=[15*GIB, VRAM[1]])),
                               (-1, dict(maxrss_KiB=57*GIB//1024+1)), (-1, dict(maxrss_KiB=1)),
                               (-1, dict(min_available_bytes=61*GIB)), (-1, dict(min_available_bytes=2*GIB-1))]:
                events = paired(t)
                events[index].update(bad)
                with self.subTest(t=t, bad=bad), self.assertRaises(ValueError):
                    self.verify(events, topology=t)

    def test_schema_and_partial_nan(self):
        for garbage in ('{"matched":5,"matched":5}', '[]', 'null', 'launcher', '', '{"matched":true}',
                        '{"matched":5,"ignored":1e999}', '{"matched":5,"ignored":1}'):
            path = self.write(paired())
            path.write_text(path.read_text().replace('{"matched": 5}', garbage))
            with self.subTest(garbage=garbage), self.assertRaises(ValueError):
                check(path, "check8", 9, "A0", 0, 0, 1, 0, "post", 11, 17)
        for key in ("confidence", "draft", "target"):
            for bad in (float("nan"), float("inf"), -float("inf"), False, "NaN"):
                events = paired()
                events[3][key][-1] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    self.verify(events)
        for ev in (paired()[:-1], paired()+telemetry(), paired()[::-1]):
            with self.assertRaises(ValueError):
                self.verify(ev)
        for field in ("beam", "budget", "leaf_hit", "proposed_rows", "target"):
            ev = paired()
            del ev[3][field]
            with self.assertRaises(ValueError):
                self.verify(ev)

    def test_single_main_k8(self):
        for width in (3, 7):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "K8"):
                self.verify(paired(width=width, cases=["main"]*3))
        # A suffix K8 and a smaller true draft do not jointly prove DFly K8.
        ev = paired(width=7)
        ev[3] = paired()[3]
        ev[5]["copy_bytes"] = ev[3]["copy_bytes"]+ev[4]["copy_bytes"]
        ev[3]["suffix"] = ev[3].pop("draft")
        del ev[3]["confidence"]
        with self.assertRaisesRegex(ValueError, "K8"):
            self.verify(ev)

    def test_w16_split_width(self):
        # Isolate width even with a qualifying miss as well as the original zero-miss pair.
        for cases in (None, ("hit", "miss0", "matched")):
            ev = paired(beam=2, swap=1, cases=cases)
            self.assertEqual(ev[3]["width"], 8)
            self.assertEqual([r["appends"][0]["rows"] for r in ev[3:-3]], [7]*(len(ev)-6))
            with self.subTest(cases=cases), self.assertRaisesRegex(ValueError, "single main DFly K8"):
                self.verify(ev, beam=2, swap=1)
        # Keep the original capture format as a separate no-legacy-fallback case.
        legacy = paired(beam=2, swap=1)
        for row in legacy[3:5]:
            del row["appends"]
        with self.assertRaisesRegex(ValueError, "appends"):
            self.verify(legacy, beam=2, swap=1)

    def test_leaf_coverage(self):
        for beam, hit, miss in ((2, "hit", "miss"), (4, "hit1", "miss0")):
            ev = paired(beam=beam, swap=1, cases=("main", hit, miss, "main"))
            stats = self.verify(ev, beam=beam, swap=1)
            self.assertEqual((stats["max_width"], stats["swaps"], stats["hits"],
                              stats["eligible_misses"]), (8, 2, 1, 1))
        for cases in (("main", "main"), ("main", "miss0", "main")):
            ev = paired(beam=2, swap=1, cases=cases)
            with self.subTest(cases=cases), self.assertRaisesRegex(ValueError, "reachable hit"):
                self.verify(ev, beam=2, swap=1)
        # Every case below has a real K8 and a hit. "miss" at the final slot is EOS.
        for case in ("main", "matched", "dead", "pruned", "miss"):
            cascade = int(case == "pruned")
            ev = paired(beam=2, swap=1, cascade=cascade, cases=("main", "hit", case))
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "eligible miss"):
                self.verify(ev, beam=2, swap=1, cascade=cascade)

    def test_append_receipts(self):
        def fixture():
            return paired(beam=2, swap=1, cases=("main", "hit", "miss", "main"))

        for index, call, bad in [
            (3, 0, dict(rows=7)), (3, 0, dict(append_id=True)), (3, 0, dict(status="failed")),
            (3, 0, dict(target_tail_bdf="0000:2f:00.0")), (4, 0, dict(append_id=1)),
            (4, 0, dict(epoch=11)), (4, 0, dict(ids=[12]*7)), (4, 0, dict(argmax=[13]*7)),
            (4, 1, dict(role="main")), (4, 1, dict(pos=13)), (4, 1, dict(epoch=14)),
            (4, 1, dict(ids=[90])), (4, 1, dict(argmax=[False])), (4, 1, dict(argmax=[99])),
            (5, 0, dict(rows=8)), (5, 0, dict(extra=0)),
        ]:
            ev = fixture()
            ev[index]["appends"][call].update(bad)
            with self.subTest(index=index, call=call, bad=bad), self.assertRaises(ValueError):
                self.verify(ev, beam=2, swap=1)
        for index in (4, 5):
            ev = fixture()
            ev[index]["appends"] = ev[4]["appends"][:1] if index == 4 else ev[4]["appends"]
            with self.assertRaisesRegex(ValueError, "missing or extra append"):
                self.verify(ev, beam=2, swap=1)
        for index, sibling in ((4, 99), (5, 16)):
            ev = fixture()
            ev[index]["sibling"] = sibling
            with self.assertRaisesRegex(ValueError, "sibling"):
                self.verify(ev, beam=2, swap=1)

    def test_cascade(self):
        self.assertEqual(self.verify(paired("B25", 1, 3), "check8", "B25", 1, 3)["pruned"], 1)
        for index, bad in [(0, dict(topology="A0")), (0, dict(chunk=0)), (0, dict(vram_cascade=0)),
                           (1, dict(fusion="pre")), (2, dict(tokens=[7, 2, 3, 120025])),
                           (2, dict(bulk_chunks=0)), (5, dict(bulk_rows=10)),
                           (3, dict(beam=4)), (4, dict(pruned_rows=0)), (5, dict(mode="full")),
                           (5, dict(screen_d2h_bytes=4)), (5, dict(screen_rounds=0)),
                           (5, dict(pruned_rows=0)), (6, dict(matched=3))]:
            events = paired("B25", 1, 3)
            events[index].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify(events, "check8", "B25", 1, 3)

    def test_no_screen_or_proposal(self):
        events = paired()
        events[5]["screen_d2h_bytes"] = 4
        with self.assertRaisesRegex(ValueError, "screen"):
            self.verify(events)
        events = paired()
        for r in events[3:5]:
            r["suffix"] = r.pop("draft")
            del r["confidence"]
        with self.assertRaisesRegex(ValueError, "proposal"):
            self.verify(events)

    def test_order_only(self):
        self.verify(parity(), "parity")
        for i in range(-3, 0):
            for bad in (dict(top5_ordered=0), dict(top5_set=4), dict(top1=True),
                        dict(last_values=[5, 3, 4, 2, 1]), dict(last_top5=[1, 2, 3, 4, 4])):
                events = parity()
                next(iter(events[i].values())).update(bad)
                with self.subTest(i=i, bad=bad), self.assertRaises(ValueError):
                    self.verify(events, "parity")
        with self.assertRaises(ValueError):
            self.verify(parity()[:-1], "parity")

    def test_wrappers(self):
        # Copy the entry points verbatim, redirect only the fixed oak prefix.
        # Fake scope, telemetry, lock and safe exec: never touch a real device.
        repo = Path(__file__).resolve().parents[1]
        root = self.root / "test checkout"
        def put(path, text):
            f = root / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8", newline="\n")
            f.chmod(0o755)
        for name in ("bin/hy4-engine", "bin/hy4-server", "control/launch.sh", "control/oak_scope.sh"):
            src = (repo / name).read_text(encoding="utf-8")
            put(name, src.replace("/mnt/z/aiproject/qwen4-infra2", '"$root/mock"'))
        put("model dir/config.json", "{}")
        put("model dir/model.safetensors.index.json", "{}")
        put("mock/cache/gpu_lock.py", "")
        put("engine/core/gpu_idle.sh", r"""
idle() { echo idle; [[ ! -v STOP_IDLE ]]; }
scope_ok() { [[ $1 == 0-8,12-20 ]]; }
export -f scope_ok
taskset() { [[ $1 == -c && $2 == 0-8,12-20 ]] || exit 99; shift 2; "$@"; }
""")
        put("mock/rocm102/bin/python3", """#!/usr/bin/env bash
set -eu
[[ $1 == */cache/gpu_lock.py && $2 == --owner && $3 == L28-final-unification-v3 ]]
[[ $4 == -- && $5 == timeout && $6 == 30s ]]
echo lock
shift 6
exec "$@"
""")
        bash = os.environ.get("HY4_TEST_BASH")
        if not bash:
            bash = Path(shutil.which("git")).parents[1] / "bin/bash.exe" if os.name == "nt" else "bash"
        def invoke(app, *args, status=0, **extra):
            env = dict(os.environ, PYTHON="mock-python", HY4_SAFE_CORES="9")
            for key in ("HY4_EXPERT_PROFILE", "HY4_EXPERT_MAP", "HY4_EXPERT_ORDER", "HY4_RANKS",
                        "HY4_COLD_FORMAT", "HY4_COLD", "HY4_COLD_CACHE"):
                env.pop(key, None)
            env.update(extra)
            p = subprocess.run([bash, "bin/hy4-" + app, *args], cwd=root, env=env,
                               capture_output=True, text=True, timeout=15)
            self.assertEqual(p.returncode, status, p.stderr)
            return p.stdout.splitlines()
        invoke("engine", "model dir", "check", "1", "120120", status=2)
        invoke("server", "--port", "65536", status=2)
        invoke("server", "--model", "model dir", status=78)
        invoke("server", "--profile", "unknown", status=2)
        invoke("server", "--allow-profile-morph", status=2)
        invoke("server", "--profile=code", "--profile", "zh", status=2)
        invoke("server", "--profile", "code", status=2, HY4_COLD_FORMAT="mixedbit")
        mixed = dict(HY4_COLD_FORMAT="mixedbit", HY4_COLD_CACHE="cache")
        invoke("server", "--profile", "code", "--allow-profile-morph", status=2, **mixed)
        invoke("engine", "model dir", "check", "1", "0", status=2, HY4_COLD="stream", **mixed)
        for policy in ("HY4_EXPERT_MAP", "HY4_EXPERT_ORDER", "HY4_RANKS"):
            invoke("engine", "--profile", "zh", "model dir", "serve", "128",
                   status=2, **{policy: "conflict"})
        put("engine/target/build/target", "#!/usr/bin/env bash\nexit 99\n")
        put("engine/target/build/safe", """#!/usr/bin/env bash
printf '%s\\n' "$@"
""")
        self.assertEqual(invoke("server", "--model", "model dir", status=75, STOP_IDLE="1"), ["idle"])
        a = invoke("engine", "model dir", "check", "3", "0", "802")
        self.assertEqual(a[:3], ["idle", "lock", "idle"])
        self.assertTrue(a[3].endswith("/engine/target/build/target"))
        self.assertEqual(a[4:], ["model dir", "check", "3", "0", "802"])
        b = invoke("server", "--model", "model dir")
        self.assertEqual(b[:7], ["idle", "lock", "idle", "mock-python", "-m", "engine.server", "--model"])
        self.assertTrue(b[7].endswith("/model dir"))
        self.assertEqual(b[8:], ["--target", a[3], "--port", "8080", "--capacity", "4096"])
        self.assertEqual(invoke("engine", "--profile=code_zh", *a[4:], HY4_EXPERT_PROFILE="en"),
                         a[:4] + ["--profile", "code_zh"] + a[4:])
        self.assertEqual(invoke("server", "--profile", "code", "--model", "model dir"),
                         b + ["--profile", "code"])
        self.assertEqual(invoke("server", "--profile", "code", "--model", "model dir", **mixed),
                         b + ["--profile", "code"])
        self.assertEqual(invoke("server", "--model", "model dir", "--allow-profile-morph",
                                HY4_EXPERT_PROFILE="zh"),
                         b + ["--profile", "zh", "--allow-profile-morph"])

    def test_prefill_order_and_partial_nan(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        import numpy as np

        from engine.prefill.bench import compare

        gold = np.array([[4, 3, 2.99999, 2, 1, 0]], dtype="<f4")
        for key in ("cpu", "ragged", "split", "stream"):
            gold.tofile(self.root/(key+".f32"))
        with redirect_stdout(StringIO()), patch.object(sys, "path", sys.path[:]):
            compare(self.root, {"logits": gold})
            # Same argmax and Top-5 set, error < 1e-2. Only order changed.
            gold[:, [0, 2, 1, 3, 4, 5]].tofile(self.root/"stream.f32")
            with self.assertRaisesRegex(ValueError, "stream failed"):
                compare(self.root, {"logits": gold})
            bad = gold.copy()
            bad[0, -1] = np.nan
            bad.tofile(self.root/"stream.f32")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                compare(self.root, {"logits": gold})

    def test_l28_required_telemetry(self):
        for field in ("greedy", "overlap", "host_slack", "cold_format", "host_arena"):
            events = paired()
            del events[0][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.verify(events)
        for bad in (dict(greedy="device"), dict(overlap=False), dict(host_slack=0),
                    dict(cold_format="mixedbit"), dict(host_arena=1), dict(ring_slots=7)):
            events = paired()
            events[0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify(events)
        for make, mode, index in ((paired, "check8", 3), (parity, "parity", 2)):
            events = make()
            events[index]["head_bytes"] -= 1
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "head_bytes"):
                self.verify(events, mode)
            del events[index]["head_bytes"]
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "head_bytes"):
                self.verify(events, mode)

    def test_opt_in_needs_evidence(self):
        for feature in ("check", "device"):
            events = exercise(feature)
            self.verify(events, "speed", feature=feature)
            for index in (1, 2, 3):
                events = exercise(feature)
                del events[index]["head_bytes"]
                with self.subTest(feature=feature, index=index), self.assertRaisesRegex(ValueError, "head_bytes"):
                    self.verify(events, "speed", feature=feature)
            events[3]["head_bytes"] = 4
            with self.assertRaisesRegex(ValueError, "head_bytes"):
                self.verify(events, "speed", feature=feature)
        for feature in ("code", "mixedbit"):
            with self.assertRaises(ValueError):
                self.verify(paired(), feature=feature)
        stats = self.verify(paired(feature="code"), feature="code")
        self.assertEqual(stats["ring_slots"], 7)
        for bad in (dict(ring_slots=8), dict(profile="zh"), dict(profile_epoch=1)):
            events = paired(feature="code")
            events[0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify(events, feature="code")

    def test_mixedbit_arena_and_jobs(self):
        events = paired(feature="mixedbit")
        host = events[0]["payload_bytes"][2]
        self.assertEqual(events[0]["host_arena"], host+768)
        self.verify(events, feature="mixedbit")
        for bad in (dict(host_arena=host), dict(host_arena=host+768+4096),
                    dict(load_jobs=events[0]["expert_slots"][2]), dict(ring_slots=7)):
            events = paired(feature="mixedbit")
            events[0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify(events, feature="mixedbit")
        events = paired()
        events[0].update(cold_format="mixedbit")
        with self.assertRaises(ValueError):
            self.verify(events, feature="mixedbit")
        events = paired(feature="mixedbit")
        events[2]["cold_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "mixedbit jobs"):
            self.verify(events, feature="mixedbit")
        events = paired(feature="mixedbit")
        events[3]["cold_bytes"] += 1
        events[4]["cold_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "per-round"):
            self.verify(events, feature="mixedbit")

    def test_matrix_cli(self):
        self.write(paired(), "post1")
        for topology in ("A0", "B25"):
            for c in (0, 1):
                self.write(paired(topology, c, 3), f"{topology}-c{c}")
        out = subprocess.check_output([sys.executable, "-m", "control.verify_recovery",
                                       self.root, "9", "matrix"], text=True)
        self.assertEqual(len(json.loads(out)["output"]), 64)
        events = paired("B25", 1, 3)
        events[2]["tokens"][0] = events[5]["tokens"][0] = events[3]["anchor"] = 4
        events[3]["appends"][0]["ids"][0] = 4
        path = self.write(events, "B25-c1")
        with self.assertRaisesRegex(ValueError, "divergence"):
            matrix(self.root, 9)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            matrix(self.root, 9)


if __name__ == "__main__":
    unittest.main()
