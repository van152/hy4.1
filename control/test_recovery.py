"""Real recovery verdicts against CPU-only native-shaped captures."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from control.verify_recovery import GIB, HYCB, MIB, VRAM, W4, check, matrix


def telemetry(topology="A0", cascade=0, chunk=0, beam=1, swap=0):
    slots = [1300, 4100, 15592] if topology == "A0" else [2750, 2500, 15742]
    load = dict(load_s=12.0, topology=topology, cores=9, host_limit=57*GIB, host_charge=57*GIB,
                lc_beam=beam, leaf_swap=swap, vram_cascade=cascade, chunk=chunk,
                full_prefill=True, vision=True, kv="fp32", async_load=1, ring_slots=8,
                load_jobs=13, load_spans=29, ranked=0, capacity=512, mla_bytes=42*512*2304,
                kv_credit=0, expert_slots=slots, payload_bytes=[14*GIB, 14*GIB, slots[2]*W4])
    if topology == "B25":
        load["slot_cap"] = slots[:2]
    return [load, dict(vram_peak_bytes=[15*GIB, 15*GIB], min_available_bytes=2*GIB,
                       maxrss_KiB=54*GIB//1024, samples=8)]


def paired(topology="A0", cascade=0, chunk=0, beam=1, swap=0, hit=True, width=8):
    load, peak = telemetry(topology, cascade, chunk, beam, swap)
    serial = dict(mode="serial", tokens=[10, 11, 12, 13, 120025], rounds=4, decoded=4,
                  prefill_us=90, wall_us=400, cold_bytes=42, bulk_rows=11 if chunk else 0,
                  bulk_chunks=4 if chunk else 0, screen_rounds=0, screen_us=0, screen_d2h_bytes=0,
                  pruned_rows=0, cpu_us=3, sync_us=2, waits=4, copy_bytes=24, data_legs=4,
                  tok_s=10000, AL=1)
    spec = dict(serial, mode="cascade" if cascade else "full", rounds=2, screen_rounds=2*cascade,
                screen_d2h_bytes=8*cascade, pruned_rows=cascade, screen_us=6*cascade, AL=2)
    rows = []
    for i in range(2):
        live = bool(not i and swap and hit)
        cut = i*cascade
        n = width-swap+int(live)-cut
        draft = [90 if live else 11+2*i, 91, 92, 93, 94, 95, 96]
        row = dict(pos=11+2*i, anchor=10+2*i, budget=width, proposed_rows=width-swap, width=n,
                   pruned_rows=cut, screen_us=3*cascade, beam=beam, draft=draft, confidence=[.1]*7,
                   target=serial["tokens"][2*i+1:2*i+3]+[21]*(n-2), commit=2,
                   leaf_slot=0 if swap else -1, sibling=(11 if live else 80) if swap else -1,
                   leaf_hit=int(live), cold_bytes=21, copy_bytes=12, copies=1, data_legs=2,
                   suffix_order=0, shared=0, agreement=0, price=.01, forecast_bytes=10,
                   draft_us=4, draft_readback_us=1, verify_us=20, round_us=50, cpu_us=1, waits=2,
                   sync_us=1, aio_us=0)
        if beam > 1:
            row["greedy"] = draft[:]
        rows.append(row)
    return [load, dict(fusion="post"), serial, *rows, spec, dict(matched=5), peak]


def exercise():
    load, peak = telemetry()
    k1 = dict(mode="decode_k1", tokens=8, top1=list(range(8)), calls_us=[1]*8,
              wall_us=8, tok_s=1000000, waits=3, cold_bytes=10, copy_bytes=20, data_legs=2,
              copies=2, graph_launches=0, host_wait_us=1, aio_wait_us=0, cpu_us=1, graph_build_us=0)
    k8 = dict(k1, mode="verify_k8", calls_us=[8])
    return [load, k1, k8, dict(top1_matches=8, replay_max=.001, replay_mean=.0001), peak]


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

    def test_width_and_real_leaf(self):
        for width in (3, 7):
            with self.assertRaisesRegex(ValueError, "K8"):
                self.verify(paired(width=width))
        stats = self.verify(paired(beam=2, swap=1), beam=2, swap=1)
        self.assertEqual((stats["max_width"], stats["swaps"], stats["hits"]), (8, 2, 1))
        # Include a genuine K8 non-swap round to isolate the hit check.
        for n in (1, 2):
            ev = paired(beam=2, swap=1, hit=False)
            ev[3:3+n] = paired(beam=2)[3:3+n]
            with self.assertRaisesRegex(ValueError, "leaf swap"):
                self.verify(ev, beam=2, swap=1)
        ev = paired(beam=2, swap=1)
        ev[3]["sibling"] = 99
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

    def test_opt_in_needs_evidence(self):
        for feature in ("check", "device"):
            events = exercise()
            events[0].update(greedy=feature, overlap=0, host_slack=0)
            events.insert(1, dict(events[1], mode="prefill", tokens=5, top1=[0]*5, calls_us=[1]))
            with self.assertRaisesRegex(ValueError, "head_bytes"):
                self.verify(events, "speed", feature=feature)
            for row in events[1:4]:
                row["head_bytes"] = row["tokens"]*(8+(120832*4 if feature == "check" else 0))
            self.verify(events, "speed", feature=feature)
            events[3]["head_bytes"] = 4
            with self.assertRaisesRegex(ValueError, "head_bytes"):
                self.verify(events, "speed", feature=feature)
        for feature in ("code", "mixedbit"):
            with self.assertRaises(ValueError):
                self.verify(paired(), feature=feature)
        events = paired()
        events[0].update(profile="code", profile_epoch=0)
        self.verify(events, feature="code")
        events = paired()
        events[0].update(cold_format="mixedbit")
        with self.assertRaises(ValueError):
            self.verify(events, feature="mixedbit")
        events[0]["payload_bytes"][2] = events[0]["expert_slots"][2]*HYCB
        events[0].update(host_arena=events[0]["payload_bytes"][2], load_jobs=20000, load_spans=30000)
        with self.assertRaisesRegex(ValueError, "mixedbit jobs"):
            self.verify(events, feature="mixedbit")
        events[2]["cold_bytes"] = events[5]["cold_bytes"] = 2*HYCB
        events[3]["cold_bytes"] = events[4]["cold_bytes"] = HYCB
        self.verify(events, feature="mixedbit")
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
        path = self.write(events, "B25-c1")
        with self.assertRaisesRegex(ValueError, "divergence"):
            matrix(self.root, 9)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            matrix(self.root, 9)


if __name__ == "__main__":
    unittest.main()
