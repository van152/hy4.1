"""Host-only tests of benchmark accounting. No model timing is inferred."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from engine.prefill import bench


class Accounting(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, HY4_KV="q8_0", HY4_COLD_FORMAT="w4",
                                     HY4_PREFILL_OVERLAP="0"))
        self.enterContext(patch.object(bench, "emit"))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=bench.HERE)))
        self.args = SimpleNamespace(mode="prefill", batch=2, policy="cpu", audit=False,
                                    segment=21, model=self.work)
        self.load = dict(load_s=2, kv="q8_0", cold_format="w4")
        self.peak = dict(vram_peak_bytes=[2, 3], maxrss_KiB=57 << 20, min_available_bytes=1)

    def launch(self, args, work, mode, batch, lo, hi):
        if hi < 42:
            (work / "out.bin").write_bytes(bytes(3*4*3072*4))
        else:
            if lo:
                self.assertTrue((work / "in.bin").is_file())
            np.zeros(120832, dtype="<f4").tofile(work / "prefill.f32")
        run = dict(run=mode, first=lo, end=hi, n=3, blocks=2, hits=[0, 0, 48*(hi-max(lo, 1))],
                   shared_overlap=0, dsa_ranked=0, swa_evicted=0, init_ms=30, wall_us=250000,
                   io_wait_us=5, router_ready_us=6, moe_path_us=7, cpu_us=4, peer_wait_us=1,
                   cold=0, streamed=0, checked_dsa=0, checked_swa=0, max_mla_abs=0,
                   first_token=0 if hi == 42 else -1, token_at=107)
        return [self.load, run, self.peak]

    def measure(self):
        with patch.object(bench, "launch", self.launch), patch.object(
                bench.time, "perf_counter", side_effect=[100, 108]):
            return bench.execute(self.args, self.work, [1, 2, 3], None, None, None)

    def test_segmented_vs_warm(self):
        result = self.measure()
        self.assertEqual(result["segmented_ttft_s"], 7)
        self.assertEqual(result["process_wall_s"], 8)
        self.assertEqual(result["active_s"], .5)
        self.assertEqual(result["cpu_us"], 8)
        self.assertNotIn("warm_ttft_s", result)
        self.args.segment = 42
        result = self.measure()
        self.assertEqual(result["warm_ttft_s"], .25)
        self.assertNotIn("segmented_ttft_s", result)
        self.args.audit = True
        result = self.measure()
        self.assertNotIn("warm_ttft_s", result)
        self.assertNotIn("segmented_ttft_s", result)

    def test_cold_format(self):
        self.load["cold_format"] = "mixedbit"
        with self.assertRaisesRegex(ValueError, "cold format"):
            self.measure()
        os.environ["HY4_COLD_FORMAT"] = "mixedbit"
        self.assertEqual(self.measure()["cold_format"], "mixedbit")

    def test_require_kv_and_rss(self):
        self.load["kv"] = "bf16"
        with self.assertRaisesRegex(ValueError, "KV"):
            self.measure()
        self.load["kv"] = "q8_0"
        self.peak["maxrss_KiB"] += 1
        with self.assertRaisesRegex(ValueError, "RSS"):
            self.measure()

    def test_only_retry_busy_before_model_output(self):
        def process(returncode, *lines):
            p = MagicMock(returncode=returncode, stdout=lines)
            p.__enter__.return_value = p
            return p

        def launch():
            return bench.launch(self.args, self.work, "prefill", 2, 0, 21)

        with patch.object(subprocess, "Popen") as popen, patch.object(bench.time, "sleep") as sleep:
            popen.side_effect = [process(75), process(0, '{"vram_peak_bytes":[2,3]}')]
            self.assertEqual(launch(), [{"vram_peak_bytes": [2, 3]}])
            sleep.assert_called_once_with(2)
            for failure in [process(124), process(75, '{"load_s":1}')]:
                popen.side_effect = [failure]
                with self.assertRaises(subprocess.CalledProcessError):
                    launch()
            self.assertEqual(sleep.call_count, 1)
