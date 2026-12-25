"""Exercise verdict handling only; never start a nested gate or write the ledger."""
import json
import os
import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from bench import offline_gate as gate


class OfflineGate(unittest.TestCase):
    @patch.dict(os.environ, {"HY4_VIT": ""})
    @patch.object(gate, "run")
    def test_only_named_external_skips(self, run):
        case = "engine.vision.test_vision.Vision.test_oracle"
        report = (f"test_oracle ({case}) ... skipped 'external'\n"
                  "Ran 2 tests in 0.01s\n\nOK (skipped=1)\n")
        run.return_value = subprocess.CompletedProcess([], 1, "", report)
        failed = gate.python_suite("fixture")
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["skipped_external"], {case: "HY4_VIT"})
        run.return_value.returncode = 0
        self.assertEqual(gate.python_suite("fixture"),
                         {"passed": 1, "skipped_external": {case: "HY4_VIT"}})
        for bad in ("", "Ran 0 tests in 0.01s\n\nOK", report.replace(case, "local.test"),
                    report.replace("Ran 2", "Ran 1"), report.replace("skipped=1", "skipped=2")):
            run.return_value.stderr = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gate.python_suite("fixture")
        run.return_value.stderr = report
        os.environ["HY4_VIT"] = "requested"
        with self.assertRaisesRegex(ValueError, "unexpected skip"):
            gate.python_suite("fixture")

    @patch.dict(os.environ, {}, clear=True)
    def test_loader_matrix_requires_distinct_cases(self):
        header = "policies=5 PASS\n"*5 + "rejected and drained fault\n"*7 + "teacher=0 m=1..8\n"
        rows = []
        for t in ("A0", "B25"):
            for n in (4096, 32768, 131072):
                for kv in ("bf16", "q8_0", "fp32"):
                    if kv == "fp32" and n != 4096:
                        continue
                    if kv != "fp32":
                        rows.append(f"HYCB static code PASS {t} {n} {kv}")
                    for vit in (0, 1):
                        rows.append(f"fixture {t} {n} {kv} extra_vit={vit} slots=1,2,3 "
                                    "charge=44000000000 slack=17203283968 saved=19000000000 w4=reject")
        output = header + "\n".join(rows)
        self.assertEqual(gate.loader_result(output)["admission"], 12)
        for bad in (output.replace("B25 131072", "B25 4096"), output.replace("static code", "unknown"),
                    output.replace("fixture A0 4096 bf16", "fixture A0 32768 bf16"),
                    output.replace("charge=44", "charge=45"), output.replace("teacher=0", "teacher=1")):
            with self.assertRaises(ValueError):
                gate.loader_result(bad)

    @patch.object(gate.subprocess, "run")
    def test_powershell_requires_success_and_evidence(self, run):
        for rc, log in ((1, "PASS fixture"), (0, ""), (0, "PASS fixture"), (0, "PASS a\nPASS a")):
            run.return_value = subprocess.CompletedProcess([], rc, log, "")
            with self.subTest(rc=rc, log=log), self.assertRaises((ValueError, RuntimeError)):
                gate.powershell()
        self.assertEqual(run.call_args.kwargs["env"]["HY4_OFFLINE_GATE_ACTIVE"], "1")

    @patch("sys.platform", "linux")
    @patch.dict(os.environ, {"HY4_TEST_OAK": "0"})
    def test_oak_skip_is_narrow(self):
        self.assertTrue(gate.oak_only("cpp:affinity"))
        self.assertTrue(gate.oak_only("cpp:loader"))
        self.assertFalse(gate.oak_only("cpp:decode"))
        os.environ["HY4_TEST_OAK"] = "1"
        self.assertFalse(gate.oak_only("cpp:loader"))

    @patch.object(gate, "verify")
    def test_failure_is_json_and_no_write(self, verify):
        def incomplete(work, checks):
            checks["cpu_canary"] = {"status": "PASS"}

        for failure in (FileNotFoundError("compiler"), subprocess.TimeoutExpired("pwsh", 5), incomplete):
            verify.side_effect = failure
            output = StringIO()
            with self.subTest(failure=failure), redirect_stdout(output), patch.object(gate, "LEDGER", None):
                self.assertEqual(gate.main(["--no-write"]), 1)
                self.assertEqual(json.loads(output.getvalue())["status"], "FAIL")
