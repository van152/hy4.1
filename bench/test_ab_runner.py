"""Synthetic evidence only. python -B -m unittest bench.test_ab_runner"""

import contextlib
import copy
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if __package__:
    from . import ab_runner as ab
else:
    import ab_runner as ab

G = ab.GIB
HASH = "d" * 64


def config(preset="topology", multi=False, n=None):
    n = n if n is not None else 25 if multi else 16
    cases = []
    for i in range(2 * (n + 6)):
        d = ab.DOMAINS[(i // 2 - 4) % 5] if multi else "code"
        cases.append({"id": f"request-{i}", "domain": d, "ids": [i] + list(range(47))})
    return {
        "preset": preset,
        "seed": 27,
        "blocks": n,
        "mode": "speed",
        "domain": "all" if multi else "code",
        "boot": "test-boot",
        "scope": "synthetic",
        "oid": "f" * 40,
        "artifacts_sha256": HASH,
        "slots": [1000, 4000],
        "owners": [HASH, "c" * 64 if preset in ("topology", "profile") else HASH],
        "deadline_ns": 1800 * ab.NS,
        "cases": cases,
    }


def p0(plan):
    return {
        "plan_sha256": plan["sha256"],
        "start_ns": ab.NS,
        "evidence_sha256": HASH,
        "ras": True,
        "idle": True,
        "cpu_9c_240": True,
        "affinity": True,
        "scope_ready": True,
        "artifacts": True,
        "supervised": True,
    }


def memory():
    gpu = {
        "total": 16 * G,
        "used": G,
        "hip_free": 15 * G,
        "planned": 13 * G,
        "allocated_peak": 12 * G,
        "physical_peak": 14 * G,
        "ready_min_free": 2 * G,
    }
    return {
        "controllers_complete": True,
        "peak_crosschecked": True,
        "swap": 0,
        "events": 0,
        "configured": 57 * G,
        "limit": 57 * G,
        "charge": 55 * G,
        "peak": 54 * G,
        "mem_available": 4 * G,
        "ancestors": [{"current": 2 * G, "increment": 54 * G, "max": 57 * G}],
        "gpus": [gpu, gpu.copy()],
    }


def adapter(task, speed=1.2):
    """Virtual reload clock and normal decode trace, never touches a device."""
    start = task["slot_start_ns"]
    decode = task["decode_at_ns"] or start + 200_000_000
    actual = task["expected"]
    b = task["arm"] == "B"
    # Linear additive thermal drift within each block.
    us = 600000 / (speed if b else 1) + 5000 * task["slot"]
    width = 4 if actual["draft"] else 1
    rounds = [
        {
            "anchor": 5,
            "proposed": [5] * (width - 1),
            "target": [5] * width,
            "commit": width,
            "m": width,
            "h": 0,
            "paid": actual["draft"],
            "beam": actual["beam"],
            "cold_bytes": 80 if b else 100,
            "head_bytes": width * (8 if actual["greedy"] == "device" else 483328),
        }
        for _ in range(16 // width)
    ]
    mem = memory()
    mem.update(
        dsa_rows=[32768] * 12,
        kv_bytes=(544 if actual["kv"] == "q8_0" else 1024) * 12 * 32768,
        panel_bytes=2379008 if actual["cold"] == "HYCB" else 3649536,
    )
    mem["arena_bytes"] = mem["panel_bytes"] * 15992
    r = {
        "healthy": True,
        "drained": True,
        "ready": True,
        "reset": True,
        "normal": True,
        "settled": True,
        "warmed": True,
        "path_verified": True,
        "actual": actual,
        "boot": "test-boot",
        "task_sha256": ab.digest(ab.dumps(task).encode()),
        "memory": mem,
        "thermal": {
            "exclusive": True,
            "unthrottled": True,
            "io_accounted": True,
            "external_cores": 0.1,
            "external_MB_s": 1,
            "psi_full_pct": 0.1,
            "temps": [55, 65, 70],
            "clocks": [3500] * 9 + [1800] * 2,
        },
        "output_ids": [5] * 17,
        "stop": "length",
        "rounds": rounds,
        "itg_us": [us / len(rounds)] * len(rounds),
        "decode_start_ns": decode,
        "decode_us": us,
        "load_us": 100000,
        "ttft_us": 80000,
        "teacher_total": 1000,
        "teacher_hits": 700 if b else 490,
    }
    return {
        "task": task,
        "started_ns": start,
        "finished_ns": decode + math.ceil(us * 1000) + 10_000_000,
        "exit_code": 0,
        "result": r,
    }


def transcript(plan, speed=1.2):
    rows = [p0(plan)]

    def collect(task):
        rows.append(adapter(task, speed=speed))
        return rows[-1]

    ab.campaign(plan, rows[0], collect)
    return rows


def raw(rows):
    return ("\n".join(map(ab.dumps, rows)) + "\n").encode()


def needles(n):
    for cap in (32768, 131072):
        for depth in (10, 50, 90):
            for variant in ("positive", "changed", "absent"):
                absent = variant == "absent"
                for j in range(n):
                    answer = "NOT_FOUND" if absent else f"key-{j}"
                    yield {
                        "cap": cap,
                        "depth": depth,
                        "variant": variant,
                        "tokens": cap - 32,
                        "id": f"base-{j}",
                        "offset": None if absent else round((cap - 32) * depth / 100),
                        "a": answer,
                        "b": answer,
                        "gold": answer,
                        "old": "old",
                    }


def docs():
    return {
        domain: [
            {
                "id": f"{domain}-{i}",
                "rows": 256,
                "top1": 256,
                "ordered_top5": 256,
                "linf": 0.001,
                "l2": 0.0001,
                "nll_a": 512.0,
                "nll_b": 512.0,
            }
            for i in range(40)
        ]
        for domain in ab.DOMAINS
    }


def evidence(plan):
    n = 16 * len(plan["schedule"])
    count = {7: 300, 8: 200}.get(plan["gate"], 600)
    return {
        "plan_sha256": plan["sha256"],
        "docs": docs(),
        "needles": list(needles(count)),
        "shadow": {"rows": n, "top1": n, "ordered_top5": n, "linf": 0.001, "l2": 0.0001},
    }


def review(plan, log, q):
    return dict(
        plan_sha256=plan["sha256"],
        legs_sha256=ab.digest(log),
        quality_sha256=ab.digest(q),
        healthy=True,
        drained=True,
        lock_returned=True,
        scope_empty=True,
        independent=True,
        same_scope_reference=True,
        blind_disjoint=True,
        shadow_all_branches=True,
        small_gold_top1=True,
        deterministic_replay=True,
        rollback_eos=True,
        actual_paths=True,
        negative_controls=True,
        p0_to_h=True,
        fixed_n_once=True,
        no_long_correlation=True,
        reviewer="independent-fixture",
        evidence_sha256=HASH,
        rollback="A",
        sealed_ns=1700 * ab.NS,
        **dict.fromkeys(ab.PATH_CHECKS[plan["config"]["preset"]], True),
    )


class Statistics(unittest.TestCase):
    def test_linear_thermal_drift(self):
        plan = ab.make_plan(config())
        rows = transcript(plan, speed=1)
        blocks, _ = ab.replay(plan, raw(rows))
        self.assertEqual({r["bit"] for r in plan["schedule"] if r["phase"] == "score"}, {0, 1})
        times = (1.12, 1.08, 1.04, 1.0)
        self.assertGreater(sum(times[:2]) / sum(times[2:]), 1.05)
        a = ab.totals(blocks[4:-2], "A", "decode_us")
        b = ab.totals(blocks[4:-2], "B", "decode_us")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ab.sign_test(a - b, 17003), 1.0)
        stats = ab.paired_bootstrap([(32, x, 32, y) for x, y in zip(a, b)], draws=1000)
        self.assertEqual((stats["lower"], stats["upper"]), (1.0, 1.0))

    def test_ratio_not_mean_and_cycles(self):
        rows = [(32, 2.0, 32, 1.0), (32, 10.0, 32, 11.0)] * 8
        self.assertEqual(ab.paired_bootstrap(rows, draws=1000)["point"], 1)
        primary, temporal = ab.resamples(25, True, 17007, 250)
        np.testing.assert_array_equal(primary % 5, np.tile(np.repeat(np.arange(5), 5), (250, 1)))
        self.assertTrue((np.diff(temporal.reshape(-1, 5), axis=1) == 1).all())
        _, pairs = ab.resamples(16, False, 17003, 100)
        self.assertTrue((np.diff(pairs.reshape(-1, 2), axis=1) % 16 == 1).all())
        self.assertEqual(ab.sign_test(np.ones(16), 17003), 1 / 65536)
        self.assertLess(ab.sign_test(np.ones(25), 17003), ab.ALPHA)
        self.assertEqual(ab.quantile(list(range(100)), 0.95), 94)
        events = [np.arange(1, 20), np.array([100])]
        np.testing.assert_array_equal(ab.tail(events, np.array([[1, 1], [0, 2]])), [19, 100])

    def test_bootstrap_domains_and_interleaving(self):
        for preset in ab.PRESETS:
            multi = preset != "profile"
            plan = ab.make_plan(config(preset, multi))
            rows = transcript(plan)
            blocks, grid = ab.replay(plan, raw(rows))
            self.assertEqual(grid["stride_s"], 3)
            self.assertEqual(len(blocks[4:-2]), 25 if multi else 16)
            self.assertEqual(ab.coverage(blocks[4:-2], "B")["commits"], 800 if multi else 512)
            for i in range(0, len(rows) - 1, 4):
                tasks = [r["task"] for r in rows[i + 1 : i + 5]]
                self.assertIn("".join(t["label"] for t in tasks), ("ABBA", "BAAB"))
                self.assertEqual([t["case"] for t in tasks], [i // 2, i // 2, i // 2 + 1, i // 2 + 1])
        with self.assertRaises(ab.Verdict):
            ab.make_plan(config("profile", True))

    def test_undersampling_and_replay(self):
        for multi, n in [(False, 14), (False, 17), (True, 20), (True, 26)]:
            with self.assertRaisesRegex(ab.Verdict, "fixed n"):
                ab.make_plan(config(multi=multi, n=n))
        c = config()
        c["cases"][4]["ids"] = c["cases"][0]["ids"]
        with self.assertRaises(ab.Verdict):
            ab.make_plan(c)
        plan = ab.make_plan(config())
        rows = transcript(plan)
        for bad in (rows[:-1], rows + [rows[-1]], rows[:4] + rows[3:], [rows[0], rows[2], rows[1]]):
            with self.assertRaises(ab.Verdict):
                ab.replay(plan, raw(bad))
        with self.assertRaises(ab.Verdict):
            ab.loads('{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            ab.loads('{"a":NaN}')


class Gates(unittest.TestCase):
    def test_top_order_and_nll(self):
        x = np.zeros((2, ab.VOCAB))
        y = x.copy()
        x[0, :5] = [5, 4, 3.9999, 2, 1]
        y[0, :5] = [5, 3.9999, 4, 2, 1]
        y[1, 1] = -0.0
        stats = ab.logit_stats(x, y, [1, 5])
        self.assertEqual((stats["top1"], stats["ordered_top5"]), (2, 1))
        self.assertAlmostEqual(stats["nll_b"] - stats["nll_a"], 0.0001)
        with self.assertRaisesRegex(ab.Verdict, "ordered"):
            ab.check_logits(stats, "lossless")
        y[-1, -1] = -np.inf
        with self.assertRaisesRegex(ab.Verdict, "nonfinite"):
            ab.logit_stats(x, y)

    def test_ppl_and_top_limits(self):
        for kind, shift in [("lossless", -0.0011), ("kv", 0.0051), ("hycb", 0.01)]:
            rows = docs()
            for doc in rows["code"]:
                doc["nll_b"] += shift * 256
            with self.assertRaisesRegex(ab.Verdict, "PPL"):
                ab.doc_gate(rows, kind, 17008, set())
        rows = docs()
        for doc in rows["code"]:
            doc["ordered_top5"] = 237
        with self.assertRaisesRegex(ab.Verdict, "ordered"):
            ab.doc_gate(rows, "hycb", 17008, set())
        with self.assertRaisesRegex(ab.Verdict, "duplicate"):
            ab.doc_gate(docs(), "kv", 17007, {"code-3"})

    def test_needles(self):
        self.assertGreater(ab.cp_upper(1, 600), 0.01)
        self.assertLess(ab.cp_upper(0, 600), 0.01)
        self.assertAlmostEqual(ab.cp_upper(0, 200), 1 - ab.ALPHA ** (1 / 200))
        rows = list(needles(200))
        self.assertEqual(len(ab.needle_gate(rows, "hycb")), 18)
        with self.assertRaisesRegex(ab.Verdict, "insufficient"):
            ab.needle_gate(rows[:-1], "hycb")
        rows[0]["b"] = "KEY-0"
        rows[1]["a"] = "miss"  # a B-only win must not cancel a loss
        with self.assertRaisesRegex(ab.Verdict, "recall"):
            ab.needle_gate(rows, "hycb")
        rows[200]["b"] = "old"
        with self.assertRaisesRegex(ab.Verdict, "stale"):
            ab.needle_gate(rows, "hycb")

    def test_host_and_vram(self):
        plan = ab.make_plan(config())
        ab.memory_gate(memory(), plan, "B")
        for key, value in (
            ("peak", 0),
            ("charge", 57 * G + 1),
            ("configured", 57 * G + 1),
            ("swap", 1),
            ("events", 1),
            ("mem_available", 2 * G - 1),
        ):
            with self.assertRaises(ab.Verdict):
                ab.memory_gate(dict(memory(), **{key: value}), plan, "B")
        m = memory()
        m["ancestors"][0]["current"] = 4 * G
        with self.assertRaisesRegex(ab.Verdict, "ancestor"):
            ab.memory_gate(m, plan, "A")
        for field, value in [("ready_min_free", 768 * 2**20 - 1), ("hip_free", 13 * G), ("physical_peak", 0)]:
            m = memory()
            m["gpus"][1][field] = value
            with self.assertRaisesRegex(ab.Verdict, "device"):
                ab.memory_gate(m, plan, "A")

    def test_memory_endpoint(self):
        for preset in ("kv", "hycb"):
            plan = ab.make_plan(dict(config(preset), mode="memory"))
            rows = transcript(plan)
            b = next(x["result"] for x in rows[1:] if x["task"]["arm"] == "B")
            if preset == "kv":
                b["memory"]["kv_bytes"] += 1
            else:
                b["memory"]["peak"] = 56 * G + 1
            with self.assertRaises(ab.Verdict):
                ab.replay(plan, raw(rows))

    def test_grid_and_aa(self):
        plan = ab.make_plan(config("greedy"))
        rows = transcript(plan)
        blocks, _ = ab.replay(plan, raw(rows))
        for block in blocks[2:4]:
            for result in block["B"]:
                result["decode_us"] *= 1.02
        with self.assertRaisesRegex(ab.Verdict, "sham"):
            ab.aa_gate(blocks, plan["gate"])
        rows[19]["result"]["decode_start_ns"] -= 100_000_001
        with self.assertRaisesRegex(ab.Verdict, "decode grid"):
            ab.replay(plan, raw(rows))
        c = config()
        c["deadline_ns"] = 220 * ab.NS
        with self.assertRaisesRegex(ab.Verdict, "pilot budget"):
            transcript(ab.make_plan(c))

    def test_readback_and_commit(self):
        plan = ab.make_plan(config("lc4"))
        # JSON round trip prevents test records sharing objects with the frozen plan.
        rows = json.loads(json.dumps(transcript(plan)))
        result = rows[31]["result"]
        result["actual"]["beam"] = 2
        with self.assertRaisesRegex(ab.Verdict, "readback"):
            ab.replay(plan, raw(rows))
        result["actual"]["beam"] = rows[31]["task"]["expected"]["beam"]
        result["rounds"][0]["proposed"][0] = 8
        with self.assertRaisesRegex(ab.Verdict, "prefix"):
            ab.replay(plan, raw(rows))

    def test_fail_closed(self):
        plan = ab.make_plan(config())
        rows = transcript(plan)
        q = evidence(plan)
        q["shadow"]["ordered_top5"] -= 1
        blob = ab.dumps(q).encode()

        def status(records, **kwargs):
            log = raw(records)
            h = dict(review(plan, log, blob), **kwargs)
            return ab.score(plan, log, blob, h)["status"]

        self.assertEqual(status(rows), "REJECT")
        self.assertEqual(status(rows[:-1]), "HOLD")
        self.assertEqual(status(rows, drained=False), "STOP")
        self.assertEqual(status(rows, same_scope_reference=False), "BLOCKED")
        self.assertEqual(status(rows, quality_sha256="b" * 64), "REJECT")
        for field, value, expected in (
            ("decode_start_ns", 0, "REJECT"),
            ("drained", False, "STOP"),
            ("path_verified", False, "BLOCKED"),
        ):
            bad = copy.deepcopy(rows)
            bad[43]["result"][field] = value
            self.assertEqual(status(bad), expected)
        rows[20]["result"]["thermal"]["temps"][0] += 3.1
        self.assertEqual(status(rows), "HOLD")


class CLI(unittest.TestCase):
    def test_process_boundary(self):
        task = {"slot_start_ns": time.monotonic_ns(), "cutoff_ns": time.monotonic_ns() + 5 * ab.NS}
        row = ab.invoke(
            task, [sys.executable, "-B", "-c", "import json,sys; print(json.dumps(json.load(sys.stdin)))"]
        )
        self.assertEqual(row["result"], task)
        self.assertEqual(row["exit_code"], 0)

    def test_plan_run_score(self):
        def cli(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = ab.main(list(map(str, args)))
            self.assertEqual(code, 0, out.getvalue()[:300])
            return json.loads(out.getvalue())

        with tempfile.TemporaryDirectory(dir=".") as tmp:
            cfg, frozen, pre, log, quality, h = [Path(tmp) / k for k in "abcdef"]
            cfg.write_bytes(ab.dumps(config()).encode())
            plan = cli("plan", cfg)
            frozen.write_bytes(ab.dumps(plan).encode())
            pre.write_bytes(ab.dumps(p0(plan)).encode())
            with mock.patch.object(ab, "invoke", side_effect=lambda task, cmd: adapter(task)) as run:
                result = cli("run", frozen, pre, log, "--", "synthetic")
            self.assertEqual(run.call_count, 88)
            self.assertEqual(result["status"], "HOLD")
            quality.write_bytes(ab.dumps(evidence(plan)).encode())
            h.write_bytes(ab.dumps(review(plan, log.read_bytes(), quality.read_bytes())).encode())
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "bench.ab_runner", "score", frozen, log, quality, h],
                capture_output=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, (proc.stdout[:300], proc.stderr))
            result = json.loads(proc.stdout)
            self.assertEqual(result["status"], "PROMOTE")
            self.assertEqual(result["draws"], 100000)
            self.assertEqual(result["coverage"]["B"]["commits"], 512)
            self.assertAlmostEqual(result["performance"]["speed"]["lower"], 607500 / 507500)
            self.assertEqual(result["performance"]["sign_p"], 1 / 65536)


if __name__ == "__main__":
    unittest.main()
