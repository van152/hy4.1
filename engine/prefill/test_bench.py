"""Host-only tests of benchmark accounting. No model timing is inferred."""
import json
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
        self.load = dict(load_s=2, kv="q8_0", cold_format="w4", gpu_experts=[32, 96],
                         host_charge=100, host_limit=57 << 30,
                         gpu_pci=["0000:03:00.0", "0000:0b:00.0"])
        self.peak = dict(vram_peak_bytes=[2, 3], samples=2, maxrss_KiB=57 << 20, min_available_bytes=1)

    def launch(self, args, work, mode, batch, lo, hi, *, snapshot=False):
        if snapshot:
            self.assertEqual((work/"prefill").read_bytes(), b"original")
        if hi < 42:
            (work / "out.bin").write_bytes(bytes(3*4*3072*4))
        else:
            if lo:
                self.assertTrue((work / "in.bin").is_file())
            np.zeros(120832, dtype="<f4").tofile(work / "prefill.f32")
        run = dict(run=mode, first=lo, end=hi, n=3, batch=batch, policy=args.policy,
                   blocks=2, hits=[0, 0, 48*(hi-max(lo, 1))],
                   shared_overlap=0, dsa_ranked=0, swa_evicted=0, init_ms=30, wall_us=250000,
                   io_wait_us=5, router_ready_us=6, moe_path_us=7, cpu_us=4, peer_wait_us=1,
                   cold=0, streamed=0, checked_dsa=0, checked_swa=0, max_mla_abs=0,
                   first_token=0 if hi == 42 else -1,
                   argmax_ns=107_000_000_000 if hi == 42 else 0)
        return [self.load, run, self.peak]

    def measure(self, finish=108):
        with patch.object(bench, "launch", self.launch), patch.object(
                bench.time, "monotonic_ns", side_effect=[100_000_000_000, finish*10**9]):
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

    def test_native_clock_excludes_log_and_file_delay(self):
        result = self.measure(finish=120)
        self.assertEqual(result["segmented_ttft_s"], 7)
        self.assertEqual(result["process_wall_s"], 20)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            self.measure(finish=106)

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

    def test_needle_scoring_uses_full_finite_logits(self):
        # Synthetic 32K records test accounting only, never model recall.
        self.args.mode, self.args.word = "needle", "blue"
        self.args.batch, self.args.segment = 512, 42
        ids = [1]*32768
        ids[6566] = 9629
        tok = SimpleNamespace(decode=lambda tokens: str(tokens[0]))

        def score(prediction, value=1.0):
            def native(*args, **kwargs):
                load, run, peak = self.launch(*args, **kwargs)
                run.update(n=32768, blocks=64, hits=[0, 0, 32768*16*41], first_token=prediction,
                           dsa_ranked=368640, swa_evicted=967680)
                logits = np.zeros(120832, dtype="<f4")
                logits[prediction] = value
                logits.tofile(self.work/"prefill.f32")
                return [load, run, peak]

            with patch.object(bench, "launch", native), patch.object(
                    bench.time, "monotonic_ns", side_effect=[100_000_000_000, 108_000_000_000]):
                return bench.execute(self.args, self.work, ids, 9629, tok, None)

        self.assertEqual(score(9629)["recall_at_1"], 1)
        self.assertEqual(score(7)["recall_at_1"], 0)
        for value in (float("nan"), -1.0):
            with self.assertRaisesRegex(ValueError, "prediction"):
                score(9629, value)

    def test_admission_and_sampling_are_separate(self):
        self.load["host_limit"] += 1
        with self.assertRaisesRegex(ValueError, "admission"):
            self.measure()
        self.load["host_limit"] -= 1
        self.peak["samples"] = 0
        with self.assertRaisesRegex(ValueError, "peak telemetry"):
            self.measure()
        self.peak["samples"] = 1
        self.peak["maxrss_KiB"] = 0
        with self.assertRaisesRegex(ValueError, "RSS"):
            self.measure()

    def checkpoint_run(self, launch, ids=(1, 2, 3)):
        with tempfile.TemporaryDirectory(dir=self.work) as work, patch.object(
                bench, "launch", launch), patch.object(bench, "HERE", self.work), patch.object(
                bench.time, "monotonic_ns", side_effect=[100_000_000_000, 108_000_000_000]):
            return bench.execute(self.args, Path(work), ids, None, None, None, self.work)

    def interrupt(self):
        for name in ("config.json", "model.safetensors.index.json"):
            (self.work/name).write_text("{}")
        (self.work/"build").mkdir()
        (self.work/"build"/"prefill").write_bytes(b"original")
        (self.work/"model.safetensors").write_bytes(b"weights")

        def partial(args, work, mode, batch, lo, hi, *, snapshot):
            self.assertTrue(snapshot)
            if lo:
                (work/"out.bin").write_bytes(b"incomplete")
                raise subprocess.CalledProcessError(124, ["run.sh"])
            return self.launch(args, work, mode, batch, lo, hi, snapshot=snapshot)

        with self.assertRaises(subprocess.CalledProcessError):
            self.checkpoint_run(partial)
        state = json.loads((self.work/"resume.json").read_text())
        self.assertEqual(len(state["intervals"]), 1)
        self.assertEqual(state["intervals"][0][1]["end"], 21)
        self.assertEqual(bench.digest(self.work/"ihc-21.bin"), state["ihc_sha256"])

    def test_resume_keeps_evidence_but_not_ttft(self):
        self.interrupt()
        self.args.segment = 7
        visited = []

        def track(*args, **kwargs):
            visited.append(args[-2:])
            return self.launch(*args, **kwargs)

        result = self.checkpoint_run(track)
        self.assertEqual(visited, [(21, 28), (28, 35), (35, 42)])
        self.assertEqual(result["resume_from_layer"], 21)
        self.assertEqual(result["active_s"], 1)
        self.assertEqual(result["segments"], 4)
        self.assertEqual(result["first_token"], 0)
        self.assertIn("tail_process_s", result)
        for key in ("segmented_ttft_s", "warm_ttft_s", "process_wall_s", "segmented_process_tok_s"):
            self.assertNotIn(key, result)
        self.assertFalse((self.work/"resume.json").exists())
        self.assertFalse((self.work/"prefill").exists())
        self.assertFalse(list(self.work.glob("ihc-*.bin")))
        saved = json.loads((self.work/"result.json").read_text())
        self.assertEqual(saved["result"], result)
        self.assertEqual(len(saved["intervals"]), 4)
        self.assertEqual(bench.digest(self.work/"prefill.f32"), result["logits_sha256"])
        with self.assertRaisesRegex(ValueError, "fresh tag"):
            self.checkpoint_run(MagicMock(side_effect=AssertionError("should not run")))

    def test_checkpoint_rejects_stale_config_and_data(self):
        self.interrupt()
        never = MagicMock(side_effect=AssertionError("should not run"))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.checkpoint_run(never, (1, 2, 4))
        with patch.dict(os.environ, HY4_PREFILL_OVERLAP="1"), self.assertRaisesRegex(ValueError, "changed"):
            self.checkpoint_run(never)
        with patch.dict(os.environ, HY4_COLD_FORMAT="mixedbit"), self.assertRaisesRegex(ValueError, "W4"):
            self.checkpoint_run(never)
        binary = self.work/"prefill"
        binary.chmod(0o700)
        binary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.checkpoint_run(never)
        binary.write_bytes(b"original")
        with (self.work/"ihc-21.bin").open("r+b") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "corrupt iHC"):
            self.checkpoint_run(never)
        never.assert_not_called()

    def test_relink_does_not_replace_snapshot(self):
        self.interrupt()
        (self.work/"build"/"prefill").write_bytes(b"replacement")
        self.assertEqual(self.checkpoint_run(self.launch)["resume_from_layer"], 21)

    def test_replaced_shard_with_matching_size_and_mtime(self):
        self.interrupt()
        shard = self.work/"model.safetensors"
        stat = shard.stat()
        replacement = self.work/"same-size.tmp"
        replacement.write_bytes(b"changed")
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(shard)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.checkpoint_run(MagicMock(side_effect=AssertionError("should not run")))

    def test_swapped_gpu_order(self):
        self.interrupt()
        self.load["gpu_pci"].reverse()
        with self.assertRaisesRegex(ValueError, "PCI"):
            self.checkpoint_run(self.launch)

    def test_interrupted_publication_keeps_prior_prefix(self):
        self.interrupt()
        self.args.segment = 7
        replace = Path.replace

        def interrupt(path, target):
            if target.name == "resume.json":
                raise OSError("interrupted")
            return replace(path, target)

        with patch.object(Path, "replace", interrupt), self.assertRaisesRegex(OSError, "interrupted"):
            self.checkpoint_run(self.launch)
        self.assertEqual(self.checkpoint_run(self.launch)["resume_from_layer"], 21)

    def test_reject_native_policy_or_placement_drift(self):
        self.interrupt()

        def wrong_policy(*args, **kwargs):
            data = self.launch(*args, **kwargs)
            data[1]["policy"] = "split"
            return data

        with self.assertRaisesRegex(ValueError, "batch or policy"):
            self.checkpoint_run(wrong_policy)
        self.load["gpu_experts"] = [31, 96]
        with self.assertRaisesRegex(ValueError, "placement"):
            self.checkpoint_run(self.launch)

    def test_checkpoint_rechecks_prior_telemetry(self):
        self.interrupt()
        path = self.work/"resume.json"
        state = json.loads(path.read_text())
        state["intervals"][0][1]["first"] = 1
        path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "wrong interval"):
            self.checkpoint_run(MagicMock(side_effect=AssertionError("should not run")))

    def test_resume_rejects_broken_timing_and_route_counts(self):
        self.interrupt()
        path = self.work/"resume.json"
        saved = json.loads(path.read_text())
        run = saved["intervals"][0][1]
        never = MagicMock(side_effect=AssertionError("should not run"))
        for key, value, error in [("wall_us", 0, "timing"), ("peer_wait_us", -1, "timing"),
                                  ("hits", [-1, 1, 960], "routes"), ("cold", -3, "routes")]:
            original = run[key]
            run[key] = value
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, error):
                self.checkpoint_run(never)
            run[key] = original
        never.assert_not_called()

    def test_invalid_interval_cannot_replace_checkpoint(self):
        self.interrupt()
        self.args.segment = 7
        original = (self.work/"resume.json").read_bytes()

        def invalid(*args, **kwargs):
            rows = self.launch(*args, **kwargs)
            rows[1]["swa_evicted"] = 1
            return rows

        with self.assertRaisesRegex(ValueError, "eviction count"):
            self.checkpoint_run(invalid)
        self.assertEqual((self.work/"resume.json").read_bytes(), original)
        self.assertEqual(self.checkpoint_run(self.launch)["resume_from_layer"], 21)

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
            popen.side_effect = [process(0, '{"vram_peak_bytes":[2,3]}')]
            bench.launch(self.args, self.work, "prefill", 2, 0, 21, snapshot=True)
            self.assertEqual(popen.call_args.args[0][:3], ["bash", "run.sh", "--snapshot"])
