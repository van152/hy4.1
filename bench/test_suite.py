import json
import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import affinity, decode, parity, probes, prompts


class GuardTests(unittest.TestCase):
    def test_preflight(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp).resolve()
            (root / "config.json").write_bytes(b"{}")
            for name, code, state, args in [
                ("binary", 2, "BLOCKED", ["decode", "--model", root, "--target", root / "missing"]),
                ("model", 2, "BLOCKED", ["qa", "--model", root / "missing"]),
                ("drift", 1, "FAIL", ["qa", "--model", root]),
                ("ok", 0, "PASS", ["replay"]),
            ]:
                with self.subTest(name=name):
                    folder = root / name
                    proc = subprocess.run(
                        [sys.executable, "-m", "bench", "--out", folder, *args],
                        cwd=decode.ROOT,
                        check=False,
                        capture_output=True,
                        timeout=30,
                    )
                    self.assertEqual(proc.returncode, code, proc.stderr)
                    self.assertEqual(json.loads((folder / "manifest.json").read_bytes())["mode"], args[0])
                    lines = (folder / "results.jsonl").read_bytes().splitlines()
                    self.assertEqual(len(lines), 1 if code else 6)
                    for line in lines:
                        row = json.loads(line)
                        self.assertEqual(row["state"], state)
                        self.assertEqual(row["mode"], "setup" if code else "ledger_replay")

    def test_affinity(self):
        self.assertEqual(affinity.safe_set({0, 6, 9, 11, 21, 23}), [0, 6])
        with self.assertRaises(RuntimeError):
            affinity.safe_set({9, 11, 21, 23})

    def test_npz(self):
        # Exercise the real NPZ checker with an isolated known-good test manifest.
        self.assertEqual(set(parity.GOLD), {"two", "smoke", "full", "a8", "draft", "vit"})
        x = np.ones((8, 3072), np.float32)
        meta = {key: parity.GOLD["vit"][key] for key in ("profile", "layers", "result", "threads")}
        fake = dict(meta, sha256={"image_features": sha256(x).hexdigest()})
        with tempfile.TemporaryDirectory(dir=".") as tmp, patch.dict(parity.GOLD, vit=fake):
            path = Path(tmp) / "test.npz"
            np.savez(path, metadata=json.dumps(meta), image_features=x)
            self.assertEqual(parity.check("vit", path, path)["hashes"], 1)
            x[0, 0] = 0
            np.savez(path, metadata=json.dumps(meta), image_features=x)
            with self.assertRaisesRegex(ValueError, "hash"):
                parity.check("vit", path)
            np.savez(path, metadata=json.dumps(dict(meta, layers=26)), image_features=x)
            with self.assertRaisesRegex(ValueError, "layers"):
                parity.check("vit", path)

    def test_relative_abs_and_top(self):
        for a, b in [
            ([[1.0, 1.0], [0.0, 0.001]], [[1.0, 1.0], [0.0, 0.0]]),
            ([[2000.0, 1.0]], [[2000.0, 1.011]]),
            ([[np.nan]], [[1.0]]),
            ([[np.inf]], [[1.0]]),
        ]:
            with self.assertRaises(ValueError):
                parity.compare_array("a", np.array(a), np.array(b))
        ref = np.ones((1, 6))
        diff = ref.copy()
        diff[0, 5] += 1e-6
        with self.assertRaisesRegex(ValueError, "top5"):
            parity.compare_array("logits", diff, ref)
        self.assertEqual(parity.compare_array("logits", ref, ref)["last_top5"], list(range(5)))

    def test_routes(self):
        data = {
            "L1.route_ids": np.array([[9, 1]]),
            "L1.route_weights": np.array([[0.3, 0.7]]),
            "L1.expert_out": np.array([[[9.0, 2.0], [3.0, 4.0]]]),
        }
        for key, x in data.items():
            np.testing.assert_array_equal(parity._aligned(data, key), x[:, ::-1])
        with self.assertRaisesRegex(ValueError, "discrete"):
            parity.compare_array("selected", np.array([1, 4]), np.array([1, 5]))


def sample():
    baseline = {
        "mode": "serial",
        "rounds": 3,
        "decoded": 3,
        "tokens": [8, 2, 3, decode.EOS],
        "wall_us": 36000.0,
        "cold_bytes": 99,
        "prefill_us": 8000.0,
    }
    comp = dict(baseline, mode="adaptive", rounds=2, wall_us=20000.0, cold_bytes=180)
    row = {
        "pos": 10,
        "anchor": 8,
        "target": [2, 3, 45],
        "draft": [2, 7, 8, 0, 0, 1, 0],
        "width": 3,
        "commit": 2,
        "cold_bytes": 160,
        "draft_us": 10,
        "round_us": 20,
        "verify_us": 10,
        "sync_us": 1,
    }
    last = {
        "pos": 12,
        "anchor": 3,
        "target": [decode.EOS],
        "width": 1,
        "commit": 1,
        "cold_bytes": 20,
        "draft_us": 0,
        "round_us": 10,
        "verify_us": 5,
        "sync_us": 1,
    }
    return [baseline, row, last, comp, {"matched": 4}]


class DecodeTests(unittest.TestCase):
    def parse(self, rows):
        return decode.parse([json.dumps(r) for r in rows], 10, 4)

    def test_accept_reject_fallback(self):
        result = self.parse(sample())
        self.assertEqual(result["stop"], "eos")
        self.assertEqual(result["dfly"]["trace"][0]["rejected_at"], 1)
        stats = decode.aggregate([result])
        for key, value in {
            "AL": 1.5,
            "acceptance": 0.5,
            "target_only": 1,
            "Q": 2,
            "V_exec": 4,
            "A": 1,
            "C": 3,
            "cold_per_commit": 60,
            "decode_tok_s": 150,
        }.items():
            self.assertEqual(stats[key], value)

    def test_same_budget_tree(self):
        rows = sample()
        tree = rows[1]
        tree.update(beam=2, budget=3, leaf_slot=0, sibling=2, leaf_hit=1,
                    draft=[41, 3, 0, 0, 0, 0, 0])
        row = self.parse(rows)["dfly"]["trace"][0]
        self.assertEqual((row["V_exec"], row["A"], row["C"], row["leaf_hit"]), (3, 1, 2, 1))
        for change in (dict(beam=1), dict(budget=4), dict(sibling=3), dict(leaf_slot=1),
                       dict(leaf_hit=0), dict(sibling=41)):
            with self.assertRaises(ValueError):
                self.parse([rows[0], dict(tree, **change), *rows[2:]])
        # No live sibling: only the primary prefix ran (V-1).
        tree.update(draft=[2, 3, 0, 0, 0, 0, 0], sibling=41, leaf_hit=0,
                    width=2, target=[2, 3])
        self.assertEqual(self.parse(rows)["dfly"]["trace"][0]["Q"], 1)
        tree.pop("draft")
        tree.update(beam=1, budget=2, leaf_slot=-1, sibling=-1, suffix=[2])
        self.assertEqual(self.parse(rows)["dfly"]["trace"][0]["draft_slots"], 0)

    def test_cascade_tree_budget(self):
        rows = sample()
        rows[3].update(mode="cascade", screen_rounds=1, screen_d2h_bytes=4, pruned_rows=1)
        rows[2].update(proposed_rows=1, pruned_rows=0, screen_us=0)
        r = rows[1]
        r.update(width=2, budget=3, target=[2, 3], proposed_rows=3, pruned_rows=1, screen_us=2)
        self.assertEqual(self.parse(rows)["dfly"]["trace"][0]["pruned_rows"], 1)
        # Anchor-only: a matching bonus cannot revive a pruned fork.
        r.update(beam=4, leaf_slot=0, sibling=2, leaf_hit=1, proposed_rows=2,
                 draft=[41, 3, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "sibling"):
            self.parse(rows)
        r.update(width=1, commit=1, target=[2], leaf_hit=0)
        rows[2].update(pos=11, anchor=2, proposed_rows=2, width=2, target=[3, decode.EOS],
                       draft=[3]*7, commit=2)
        rows[3].update(screen_rounds=2, screen_d2h_bytes=8)
        self.assertIsNone(self.parse(rows)["dfly"]["trace"][0]["rejected_at"])
        for i, change in [(1, {"pruned_rows": 0}), (1, {"proposed_rows": 3}),
                          (3, {"screen_d2h_bytes": 0}), (3, {"mode": "full"}),
                          (3, {"pruned_rows": 2}), (1, {"leaf_hit": 1})]:
            broken = [event.copy() for event in rows]
            broken[i].update(change)
            with self.assertRaises(ValueError):
                self.parse(broken)

    def test_bad_trace(self):
        for index, change in [
            (1, {"commit": 3}),
            (1, {"cold_bytes": 0}),
            (1, {"width": 4}),
            (2, {"pos": 14}),
            (2, {"anchor": 4}),
            (3, {"decoded": 2}),
            (3, {"wall_us": -1}),
            (4, {"matched": 5}),
        ]:
            rows = sample()
            rows[index].update(change)
            with self.assertRaises(ValueError):
                self.parse(rows)
        rows = sample()
        rows[3]["tokens"] = [8, 1, 3, decode.EOS]
        with self.assertRaises(decode.Mismatch) as cm:
            self.parse(rows)
        self.assertEqual(cm.exception.index, 1)

    def test_early_eos(self):
        data = {
            "tokens": [decode.EOS],
            "rounds": 0,
            "decoded": 0,
            "cold_bytes": 0,
            "wall_us": 5,
            "prefill_us": 3,
        }
        stats = decode.aggregate([decode.analyze(data, data, [], 8, 128)])
        for k in ("AL", "acceptance", "decode_tok_s"):
            self.assertIsNone(stats[k])
        with self.assertRaises(ValueError):
            decode.analyze(dict(data, tokens=[1]), dict(data, tokens=[1]), [], 8, 128)

    def test_locked_launcher(self):
        from subprocess import CompletedProcess

        ok = CompletedProcess([], 0, "\n".join(map(json.dumps, sample())))
        busy = CompletedProcess([], 75)
        timeout = CompletedProcess([], 124)
        with patch("bench.decode.subprocess.run", return_value=busy) as run:
            with self.assertRaises(BlockingIOError):
                decode.live("target", "model", list(range(10)), 4)
            self.assertEqual(run.call_count, 1)
        with (
            patch("bench.decode.subprocess.run", side_effect=[ok, timeout]),
            self.assertRaises(BlockingIOError),
        ):
            decode.live("target", "model", list(range(10)), 4)
        with patch("bench.decode.subprocess.run", return_value=ok) as run:
            result = decode.live("target", "model", list(range(10)), 4)
            self.assertEqual(result["dfly"]["C"], 3)
            command = run.call_args.args[0]
            self.assertEqual(
                command[:7],
                ["python3", decode.LOCK, "--owner", "L11-vit-and-bench-suite", "--", "timeout", "30s"],
            )
            self.assertIn("idle", command[9])
            self.assertEqual(command[-12:], ["check", "4", *map(str, range(10))])

    def test_historical_ledger(self):
        s = decode.aggregate([r for _, r in decode.replay()])
        self.assertEqual(
            [s[k] for k in ("requests", "rounds", "A", "C", "V_exec", "cold_bytes")],
            [6, 48, 56, 104, 136, 113905668096],
        )
        self.assertAlmostEqual(s["AL"], 104 / 48)


class InputTests(unittest.TestCase):
    def test_qa_pixels(self):
        from engine.vision.image import preprocess

        for swap in (False, True):
            data = probes.png(swap)
            self.assertEqual(data, probes.png(swap))
            img = preprocess(data)
            self.assertEqual(img.shape, (128, 192, 3))
            self.assertEqual(img[64, 48].tolist(), [-1.0, -1.0, 1.0] if swap else [1.0, -1.0, -1.0])
            self.assertTrue(img[64, 144].equal(img[64, 48].flip(0)))

    def test_recall(self):
        n = prompts.Needle([], [], "BA1", 3)
        self.assertTrue(n.correct("\n BA1 "))
        for text in ("BA1.", "ba1", "answer: BA1", "", "BA1 BA1"):
            self.assertFalse(n.correct(text))
        with self.assertRaises(BlockingIOError):
            probes.retrieval(None, 131072, 50, 131072)


@unittest.skipUnless(os.environ.get("HY4_MODEL"), "set HY4_MODEL to pinned metadata directory")
class RealTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = prompts.Codec(os.environ["HY4_MODEL"])

    def test_locked(self):
        cases = list(prompts.cases(self.codec))
        self.assertEqual(len({name for name, _, _ in cases}), 12)
        for domain in ("code", "math", "zh", "en"):
            sizes = [len(ids) for name, ids, _ in cases if name.startswith(domain + ".")]
            self.assertEqual(len(sizes), 3)
            self.assertLess(min(sizes), 1024)
            self.assertGreaterEqual(max(sizes), 1024)
        for token, index in [
            ("</think:opensource>", 120030),
            ("<tool_calls:opensource>", 120035),
            ("<arg_value:opensource>", 120042),
        ]:
            self.assertEqual(self.codec.encode(token), [index])

    def test_needles(self):
        for length in prompts.LENGTHS:
            for depth in prompts.DEPTHS:
                with self.subTest(length=length, depth=depth):
                    n = prompts.needle(self.codec, length, depth)
                    self.assertEqual(len(n.ids), length)
                    self.assertEqual(n.ids, self.codec.encode(self.codec.render(n.messages)))
                    self.assertLessEqual(abs(n.offset / length - depth / 100), 0.01)
                    self.assertEqual(n.messages[0]["content"].count(n.expected), 1)
                    changed = prompts.needle(self.codec, length, depth, changed=True)
                    self.assertEqual(sum(x != y for x, y in zip(n.ids, changed.ids, strict=True)), 1)
                    absent = prompts.needle(self.codec, length, depth, absent=True)
                    self.assertNotIn(n.expected, absent.messages[0]["content"])
                    self.assertEqual(len(absent.ids), length)
                    self.assertTrue(absent.correct("NOT_FOUND"))

    def test_stale_cache(self):
        from unittest.mock import Mock

        from bench.wire import Choice

        client = Mock()
        counts = {"prompt_tokens": 4096, "prompt_tokens_details": {"cached_tokens": 4096}}
        client.chat.return_value = Choice(content="not a code", finish="stop"), counts, {}
        with self.assertRaisesRegex(ValueError, "overhit"):
            probes.retrieval(self.codec, 4096, 10, 4128, client=client)
        self.assertEqual(client.chat.call_count, 3)
        slots = probes.image_case(self.codec, True)["prompt_tokens"]
        counts = {"prompt_tokens": slots, "prompt_tokens_details": {"cached_tokens": slots}}
        client.chat.return_value = Choice(content="BLUE", finish="stop"), counts, {}
        with self.assertRaisesRegex(ValueError, "stale prefix"):
            probes.image_case(self.codec, True, client=client)

    def test_qa_template(self):
        a, b = (probes.image_case(self.codec, swap) for swap in (False, True))
        self.assertEqual(a["input_digest"], b["input_digest"])
        self.assertNotEqual(a["image_sha256"], b["image_sha256"])
        self.assertEqual((a["features"], a["delta"]), (28, -21))
