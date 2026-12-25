import hashlib
import json
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .image import END, PAD, START, Plan, patchify, preprocess
from .tower import Tower, attention, reader


class Vision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_slots(self):
        for h, w, count in [(64, 96, 8), (128, 192, 28), (512, 768, 400), (2048, 2048, 4160)]:
            plan = Plan.resize(h, w)
            self.assertEqual(plan.grid_thw, (1, h // 16, w // 16))
            ids = [7, START, PAD, END, 8]
            slots = plan.expand(ids, capacity=count + 4)
            self.assertEqual(slots.ids, [7, START] + [PAD] * count + [END, 8])
            with self.assertRaises(ValueError):
                plan.expand(ids, capacity=count + 4, reserve=1)
        slots = Plan(64, 96).expand(ids, capacity=12)
        np.testing.assert_array_equal(
            slots.positions[[2, 9, 10, 11]], [[2, 2, 2], [2, 3, 5], [6, 6, 6], [7, 7, 7]]
        )
        self.assertEqual(slots.delta, -4)
        base = torch.zeros(12, 3072)
        slots.scatter(base, torch.ones(8, 3072))
        self.assertEqual(base.sum(), 8 * 3072)
        self.assertEqual(base[1].sum() + base[10].sum(), 0)
        with self.assertRaises(ValueError):
            slots.scatter(base, torch.ones(6, 3072))
        for bad in ([7], [PAD, START, END], [START, PAD, PAD, END]):
            with self.assertRaises(ValueError):
                Plan(64, 96).expand(bad, capacity=50)

    def test_resize_and_patches(self):
        self.assertEqual(Plan.resize(80, 112), Plan(64, 128))
        self.assertEqual(Plan.resize(16, 16), Plan(64, 64))
        self.assertEqual(Plan.resize(4096, 2048), Plan(2880, 1440))
        for size in [(0, 3), (32, 6432)]:
            with self.assertRaises(ValueError):
                Plan.resize(*size)
        rgb = np.zeros((64, 96, 3), dtype=np.uint8)
        rgb[16:32, 32:48, 0] = 255
        buf = BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        _, patches = patchify(preprocess(buf.getvalue()))
        self.assertEqual(patches.shape, (24, 3, 16, 16))
        self.assertEqual(patches[8, 0].min(), 1)
        self.assertEqual((patches > 0).sum(), 256)
        self.assertEqual(patches[8, 1].max(), -1)
        buf = BytesIO()
        Image.new("L", (40, 50), 127).save(buf, format="PNG")
        self.assertEqual(preprocess(buf.getvalue()).shape, (96, 64, 3))
        with self.assertRaises(OSError):
            preprocess(b"not an image")
        for x in [
            torch.zeros(64, 63, 3),
            torch.ones(64, 32, 3) * float("nan"),
            torch.ones(64, 32, 3) * 2,
            torch.ones(3, 64, 64),
        ]:
            with self.assertRaises(ValueError):
                patchify(x)

    def test_online_attention(self):
        rng = torch.Generator().manual_seed(11)
        for n in (24, 257, 1031):
            q, k, v = torch.randn(3, 16, n, 72, generator=rng)
            k[:, -1] *= 10  # late max changes the denominator across K tiles
            y = attention(q, k, v)
            scores = (q @ k.transpose(-1, -2)) * 72**-0.5
            ref = ((scores - scores.amax(-1, True)).softmax(-1) @ v).transpose(0, 1).flatten(1)
            torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-5 if n > 256 else 0)
            if n == 24:
                self.assertTrue(torch.equal(y, ref))

    @unittest.skipUnless(os.environ.get("HY4_VIT"), "set HY4_VIT to INT4 directory or vit.safetensors")
    def test_oracle(self):
        self.compare_oracle(64, 96, exact=True)
        self.compare_oracle(256, 288, exact=False)

    def compare_oracle(self, h, w, exact):
        # Use the unmodified oracle implementation, including its patch and RMS routines.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oracle"))
        try:
            from extensions import vision
            from weights import Weights
        finally:
            sys.path.pop(0)
        load = reader(os.environ["HY4_VIT"])
        seen = {}

        def read(key):
            self.assertNotIn(key, seen)
            raw = load(key)
            seen[key] = raw.nbytes
            return raw

        class Checkpoint:
            raw = staticmethod(load)
            entries = frozenset(
                f"vit.layers.{i}.{p}.bias"
                for i in range(27)
                for p in ["self_attn." + c + "_proj" for c in "qkvo"]
                + ["mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
            )

        rgb = np.linspace(-1, 1, h * w * 3, dtype=np.float32).reshape(h, w, 3)
        got, ref = {}, {}
        with tempfile.TemporaryDirectory(dir=".") as folder, torch.inference_mode():
            path = Path(folder) / "rgb.npy"
            np.save(path, rgb)
            vision(Weights(Checkpoint()), ref, path)
            features = Tower(read).encode(torch.from_numpy(rgb), trace=got)
        self.assertEqual((len(seen), sum(seen.values())), (441, 933258720))
        self.assertEqual(ref.keys(), got.keys())
        plan = Plan(h, w)
        self.assertEqual(features.shape, (plan.rows, 3072))
        self.assertTrue(features[plan.merged[1] - 1 :: plan.merged[1]].eq(features[-1]).all())
        stats = {}
        for key, expected in ref.items():
            diff = (got[key] - expected).double()
            maximum = diff.abs().max().item()
            rel = (diff.norm(dim=-1) / expected.double().norm(dim=-1).clamp_min(1e-12)).max().item()
            stats[key] = [maximum, rel]
            self.assertLessEqual(maximum, 0 if exact else 0.01, key)
            self.assertLessEqual(rel, 0 if exact else 2e-4, key)
        print(
            json.dumps(
                {
                    "size": [h, w],
                    "tensors": len(seen),
                    "max_abs_rel": stats,
                    "sha256": hashlib.sha256(features.numpy()).hexdigest(),
                }
            )
        )
