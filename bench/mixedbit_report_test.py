"""Offline contract tests: python -m unittest bench.mixedbit_report_test."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import ab_runner, mixedbit_gate, mixedbit_report as report


class Fixture:
    """In-memory stand-in for a run directory; never emit mock evidence."""
    def __init__(self, mixed, mode, cap=512):
        self.mode = mode
        self.owner = bytes(1190) + bytes([1])*4120 + bytes([255])*15682
        payload = 15682*(2379008 if mixed else 3649536)
        reserve = 2*report.GIB + (168*2**20 if mode == "long" else 0)
        self.start = dict(mode=mode, mixed=int(mixed), slots=[1190, 4120, 15682],
                          w4_bytes=15682*3649536, payload=payload, arena=payload,
                          profile="global", topology="A0", kv="q8_0", cap=cap,
                          kv_bytes=report.KV_BYTES[cap], chunk=128 if mode == "long" else 0,
                          host_reserve=reserve, host_charge=payload+reserve+512*2**20)
        self.end = dict(samples=20, maxrss_KiB=payload//1024, min_available_bytes=3*report.GIB)
        self.extra = []
        self.data = {}
        self.events = {}
        for d, ids in IDS.items():
            if mode == "long" and d != "zh":
                continue
            row = self.events[d] = dict(domain=d, input=ids.copy(), jobs=50)
            if mode == "screen":
                self.data[d+".f32"] = np.zeros((48, 16), "<f4")
                for n in ("p24", "p48"):
                    row[n] = dict(first=3, rows=8, anchor=0)
            elif mode == "long":
                row.update(chunks=1, bulk_rows=24, long=dict(ids=list(range(5)), jobs=10, us=1000))
            else:
                for k in ("k1", "k8", "full", "online"):
                    row[k] = dict(us=500000, rows=16, jobs=30, rounds=16 if k == "k1" else 4,
                                  first=1 if k == "k1" else 4, ids=[1]*17)

    def __truediv__(self, key):
        if key == self.mode+".jsonl":
            lines = [self.start, *self.extra, *self.events.values(), self.end]
            raw = "\n".join(map(json.dumps, lines)).encode()
        elif key == self.mode+".i8":
            raw = self.owner
        else:
            raw = self.data[key].tobytes()

        class File:
            def read_bytes(self):
                return raw

        return File()


IDS = {d: [i]*49 for i, d in enumerate(("code", "zh", "math", "en"))}


class TestReport(unittest.TestCase):
    def setUp(self):
        for module in (report, mixedbit_gate, ab_runner):
            self.enterContext(patch.object(module, "VOCAB", 16))

    def test_screen(self):
        a, b = Fixture(False, "screen"), Fixture(True, "screen")
        self.assertFalse(report.screen([a], [b], IDS)["screen_reject"])
        b.events["zh"]["p24"]["first"] = 2
        self.assertTrue(report.screen([a], [b], IDS)["screen_reject"])
        b.events["zh"]["p24"]["first"] = 3
        b.data["zh.f32"][3, 12] = .001
        result = report.screen([a], [b], IDS)
        self.assertTrue(result["screen_reject"])
        self.assertEqual(result["domains"]["zh"]["ordered_equal"], 47)
        self.assertEqual(result["total"]["top1_equal"], 191)

    def test_speed(self):
        a, b = Fixture(False, "speed"), Fixture(True, "speed")
        r = report.paired(report.speed([a], IDS), report.speed([b], IDS))
        self.assertEqual(r["candidate"]["rates"]["k8"], 32)
        self.assertEqual(r["candidate"]["al"], [4, 4])
        self.assertGreater(r["charge_saved_gib"], 15)
        b.events["code"]["full"]["ids"][0] = 2
        with self.assertRaises(ValueError):
            report.speed([b], IDS)

    def test_owner_and_input(self):
        a, b = Fixture(False, "screen"), Fixture(True, "screen")
        b.owner = b.owner[::-1]
        with self.assertRaisesRegex(ValueError, "unmatched"):
            report.screen([a], [b], IDS)
        b.events["en"]["input"][1] += 1
        with self.assertRaisesRegex(ValueError, "prompt"):
            report.runs([b], "screen", IDS)
        del b.events["en"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.runs([b], "screen", IDS)

    def test_capacity_and_residual_charge(self):
        for n in (32768, 131072):
            b = Fixture(True, "long", n)
            before = report.capacity(b, IDS, n)["runs"][0]["net_floor_gib"]
            b.extra.append(dict(refine_charge=2704*2**20, load_bound_s=4))
            with self.assertRaisesRegex(ValueError, "budget"):
                report.capacity(b, IDS, n)
            b.start["host_charge"] += 2704*2**20
            b.events["zh"].update(cumulative_reads=5, hits=0, bytes=40960)
            after = report.capacity(b, IDS, n)["runs"][0]["net_floor_gib"]
            self.assertAlmostEqual(before-after, 2704/1024)
            b.end["maxrss_KiB"] = 58*2**20
            with self.assertRaisesRegex(ValueError, "budget"):
                report.capacity(b, IDS, n)
