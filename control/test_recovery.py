"""Offline recovery gates: no SSH, locks, model files or devices required."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench.test_suite import sample
from control.verify_recovery import GIB, check, matrix


def telemetry(topology="A0", cascade=0, chunk=0):
    return [
        dict(load_s=12.0, topology=topology, cores=9, host_limit=57*GIB, host_charge=57*GIB,
             lc_beam=1, leaf_swap=0, vram_cascade=cascade, chunk=chunk,
             full_prefill=True, vision=True, kv="fp32", async_load=1, ring_slots=8,
             load_jobs=13, load_spans=29),
        dict(vram_peak_bytes=[13*GIB, 14*GIB], min_available_bytes=2*GIB, samples=8),
    ]


def paired(topology="A0", cascade=0, chunk=0):
    load, peak = telemetry(topology, cascade, chunk)
    serial, row, last, spec, matched = sample()
    for run in (serial, spec):
        run.update(bulk_rows=11 if chunk else 0, bulk_chunks=4 if chunk else 0)
    for r in (row, last):
        r["pos"] += 1
        r.update(proposed_rows=r["width"], pruned_rows=0, screen_us=0, beam=1)
    spec.update(mode="cascade" if cascade else "full", screen_rounds=cascade,
                screen_d2h_bytes=4*cascade, pruned_rows=0)
    if cascade:
        row.update(width=2, target=row["target"][:2], budget=3, pruned_rows=1, screen_us=5)
        spec["pruned_rows"] = 1
    return [load, dict(fusion="post"), serial, row, last, spec, matched, peak]


class Recovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, events, tag="fixture"):
        path = self.root / (tag + ".jsonl")
        path.write_text("launcher\n" + "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        return path

    def verify(self, events, mode="check8", topology="A0", cascade=0, chunk=0):
        return check(self.write(events), mode, 9, topology, cascade, chunk, 1, 0, "post", 11, 17)

    def test_cap_and_telemetry(self):
        for t in ("A0", "B25"):
            self.verify(paired(t), topology=t)
            for index, bad in [(0, dict(cores=10)), (0, dict(host_limit=57*GIB+1)),
                               (0, dict(host_charge=57*GIB+1)), (0, dict(host_charge=0)),
                               (0, dict(load_s=float("nan"))), (0, dict(kv="q8_0")),
                               (0, dict(lc_beam=2)), (0, dict(leaf_swap=1)),
                               (0, dict(async_load=0)), (0, dict(load_spans=12)),
                               (0, dict(full_prefill=False)), (0, dict(vision=False)),
                               (-1, dict(samples=0)), (-1, dict(vram_peak_bytes=[1])),
                               (-1, dict(min_available_bytes=2*GIB-1))]:
                events = paired(t)
                events[index].update(bad)
                with self.subTest(t=t, bad=bad), self.assertRaises(ValueError):
                    self.verify(events, topology=t)
        for events in (paired()[:-1], paired()+telemetry()):
            with self.assertRaises(ValueError):
                self.verify(events)

    def test_cascade(self):
        good = paired("B25", 1, 3)
        self.assertEqual(self.verify(good, "check8", "B25", 1, 3)["pruned"], 1)
        for index, bad in [(0, dict(topology="A0")), (0, dict(chunk=0)), (0, dict(vram_cascade=0)),
                           (1, dict(fusion="pre")), (2, dict(tokens=[7, 2, 3, 120025])),
                           (2, dict(bulk_chunks=0)), (5, dict(bulk_rows=10)),
                           (3, dict(beam=4)), (3, dict(pruned_rows=0)), (5, dict(mode="full")),
                           (5, dict(screen_d2h_bytes=8)), (5, dict(screen_rounds=0)),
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
        events[3]["suffix"] = events[3].pop("draft")[:2]
        with self.assertRaisesRegex(ValueError, "proposal"):
            self.verify(events)

    def test_order_only(self):
        events = telemetry("B25") + [dict(top1_matches=8, replay_max=0.001)]
        for key, n in (("logits", 5), ("incremental", 5), ("verify_vs_greedy", 8)):
            events.append({key: dict(top1=n, top5_ordered=n, top5_set=n, n=n*120832,
                                     max_abs=0.001, rel_l2=1e-5)})
        self.verify(events, "parity", "B25")
        for i in range(3, 6):
            m = next(iter(events[i].values()))
            m["top5_ordered"] -= 1
            with self.assertRaisesRegex(ValueError, "ordered"):
                self.verify(events, "parity", "B25")
            m["top5_ordered"] += 1
        with self.assertRaises(ValueError):
            self.verify(events[:-1], "parity", "B25")

    def test_smoke_launcher(self):
        # Feed the actual SSH function a fake locked command. No sysfs reads:
        # stop immediately after validation at the second kernel-log fence.
        program = Path(__file__).with_name("recover_oak.sh").read_text(encoding="utf-8")
        bash = os.environ.get("HY4_TEST_BASH")
        if not bash:
            git = shutil.which("git")
            bash = Path(git).parents[1] / "bin/bash.exe" if os.name == "nt" and git else "bash"
        subprocess.run([bash, "-n"], input=program.encode(), check=True)
        smoke = program[program.index("smoke() {"):]
        harness = r"""
kernel_log() {
    if [[ $1 == *.after ]]; then exit 0; fi
}
pinned() {
    if [[ $1 == bash ]]; then
        [[ $2 == engine/target/run.sh && $3 == check8 && $4 == 17 ]]
        printf '%s\n' "$FIXTURE"
        return "$STATUS"
    fi
    [[ $1 == "$py" && $2 == -m && $3 == control.verify_recovery ]]
    "$@"
}
cores=9
HY4_PRE_NORM=0 HY4_LC_BEAM=1 HY4_LC_LEAF_SWAP=0
HY4_TOPOLOGY=B25 HY4_VRAM_CASCADE=1 HY4_CHUNK=3 smoke gated check8 17 48 25 3477 341 269 8778 299 12749 2472 32 25
exit 99
"""
        for status, topology, expected in [(0, "B25", 0), (75, "B25", 75), (0, "A0", 1)]:
            fixture = "\n".join(map(json.dumps, paired(topology, 1, 3)))
            env = dict(os.environ, run=self.root.as_posix(), py=Path(sys.executable).as_posix(),
                       FIXTURE=fixture, STATUS=str(status))
            proc = subprocess.run([bash, "-seu", "-o", "pipefail"], input=(smoke+harness).encode(),
                                  env=env, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, expected, proc.stderr)
            if expected == 0:
                self.assertEqual(json.loads((self.root / "gated.metrics").read_bytes())["screens"], 1)
            elif expected == 1:
                self.assertIn(b"wrong topology", proc.stderr)

    def test_matrix_cli(self):
        self.write(paired(), "post1")
        for topology in ("A0", "B25"):
            for c in (0, 1):
                self.write(paired(topology, c, 3), f"{topology}-c{c}")
        out = subprocess.check_output([sys.executable, "-m", "control.verify_recovery",
                                       self.root, "9", "matrix"], text=True)
        self.assertEqual(len(json.loads(out)["output"]), 64)
        events = paired("B25", 1, 3)
        # A local greedy match is not sufficient if the whole cell diverged.
        events[2]["tokens"][0] = events[5]["tokens"][0] = events[3]["anchor"] = 4
        path = self.write(events, "B25-c1")
        with self.assertRaisesRegex(ValueError, "divergence"):
            matrix(self.root, 9)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            matrix(self.root, 9)


if __name__ == "__main__":
    unittest.main()
