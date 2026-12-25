"""Controlled captures for the actual compare() gates, without a checkpoint."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from compare import compare, metrics


class Parity(unittest.TestCase):
    def test_order_only(self):
        # Swapping ranks 2/3 preserves top-1, set, and both error tolerances.
        row = np.array([4, 3, 2.99999, 2, 1, 0], dtype="<f4")
        ref = {"ids": np.arange(5, dtype="<i4"), "logits": np.tile(row, (5, 1)),
               "L1.engram_rows": np.array([1], dtype="<i8")}
        for key in ("streams", "collapsed", "hidden", "L1.engram_features", "L1.engram_delta"):
            ref[key] = row
        for layer in range(3):
            p = f"L{layer}."
            for key in ("q", "kv_cache", "attn_out", "streams", "index_q", "index_token",
                        "merged", "shared"):
                ref[p + key] = row
            ref[p + "index_k"] = row[None]
            ref[p + "route_ids"] = np.arange(6, dtype="<i4")[None]
            ref[p + "route_weights"] = row[None]

        build = Path(__file__).parent / "build"
        build.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=build) as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            fixture = root / "fixture.npz"
            np.savez(fixture, **ref)
            for key, data in ref.items():
                data.tofile(root / (key + ".bin"))
            ref["logits"].tofile(root / "incremental.bin")
            for key in ("verify", "greedy"):
                np.tile(row, (8, 1)).tofile(root / (key + ".bin"))
            with patch.object(Path, "read_text", return_value='{"full":{"sha256":{}}}'):
                compare(root, fixture)
                ref["logits"][:, [0, 2, 1, 3, 4, 5]].tofile(root / "logits.bin")
                with self.assertRaisesRegex(ValueError, "logits: failed logits check"):
                    compare(root, fixture)
            stats = json.loads((root / "comparison.json").read_text())["logits"]
            self.assertEqual((stats["top1"], stats["top5_set"], stats["top5_ordered"]), (5, 5, 0))
            self.assertLess(stats["max_abs"], .01)
            self.assertLess(stats["rel_l2"], 5e-4)

    def test_nonfinite_and_ties(self):
        row = np.ones((1, 6))
        self.assertEqual(metrics(row, row, True)["last_top5"], list(range(5)))
        for bad in (np.inf, -np.inf, np.nan):
            partial = row.copy()
            partial[0, -1] = bad
            for a, b in ((partial, row), (row, partial)):
                with self.assertRaises(ValueError):
                    metrics(a, b, True)


if __name__ == "__main__":
    unittest.main()
