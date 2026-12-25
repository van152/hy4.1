"""python engine/kernels/cold_mixedbit.test.py build/hycb.so"""
from pathlib import Path
import contextlib
import io
import json
import struct
import tempfile
from unittest import mock
import sys
from types import SimpleNamespace
import unittest

import numpy as np

import cold_mixedbit as c

LIB = Path(sys.argv.pop(1))


class Tests(unittest.TestCase):
    def test_abi(self):
        codec = c.Codec(LIB)
        rng = np.random.default_rng(421)
        parts = []
        teacher = []
        for size in (3072, 1536):
            codes = rng.integers(0, 16, (size, 1536), dtype=np.uint8)
            parts.extend(((codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes(),
                          np.full((size, 12), 0x3c00, dtype="<u2").tobytes()))
            teacher.append((codes.astype(np.float32)-8)/128)
        raw = b"".join(parts)
        identity, _ = codec.pack(raw, 41, 511, "identity")
        for down in (0, 1):
            np.testing.assert_array_equal(teacher[down], codec.expand(identity, 41, 511, down))
        with self.assertRaises(ValueError):
            codec.expand(identity[:-1], 41, 511, True)
        with self.assertRaises(ValueError):
            codec.pack(raw, 1, 1, "example", np.zeros(128))
        args = SimpleNamespace(mode="example", price=0.)
        panel, report = c.fit(codec, raw, 41, 511, args, None)
        self.assertEqual(len(panel), 2379008)
        self.assertEqual(report["counts"], [922, 461, 153, 921, 460, 155])
        self.assertTrue(all(x > 0 for x in report["proxy"]))
        x = rng.normal(size=(2, 1536))
        gu = x @ teacher[0].T
        y = c.activation(gu)[0] @ teacher[1].T
        sample = (np.array([[.25], [.75]]), x, gu, y)
        args = SimpleNamespace(mode="calibrated", price=10., max_relative=1e-8)
        fallback, report = c.fit(codec, raw, 41, 511, args, sample)
        self.assertGreater(report["candidate_relative"], args.max_relative)
        self.assertEqual(fallback, identity)

    def test_grid(self):
        # Identical rows make the fixed bank assignment independent of the
        # error ranking. Exhaust the candidate grid independently for each g.
        codec = c.Codec(LIB)
        groups = np.resize(np.arange(16, dtype=np.uint8), (12, 128))
        groups[1] = 8
        groups[2] = np.resize(np.array([2, 6, 7, 9, 10, 14], np.uint8), 128)
        scales = np.array([0x3f80, 0x3f80, 0x3f80, 0x3f81, 0x3f83, 0x3f85,
                           0x3f87, 0x3f89, 0xbf80, 0x3fff, 0x3eab, 0], dtype="<u2")
        row = (groups[:, ::2] | (groups[:, 1::2] << 4)).tobytes()
        raw = b"".join(row*n + scales.tobytes()*n for n in (3072, 1536))
        panel, _ = codec.pack(raw, 1, 0, "example")

        def bf16(bits):
            return float(struct.unpack("<f", struct.pack("<I", int(bits) << 16))[0])

        for bits in (2, 3):
            _, codes, sc, zp = struct.unpack_from("<4I", panel, 68+32*(bits-2))
            for g, scale in enumerate(scales):
                w = (groups[g].astype(float)-8)*bf16(scale)
                if np.any(w):
                    candidates = []
                    for ratio in (.5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8):
                        num, = struct.unpack("<I", struct.pack("<f", abs(bf16(scale))*ratio))
                        s = round(num/65536)
                        for z in range(1 << bits):
                            values = np.clip(z+np.rint(w/bf16(s)), 0, (1 << bits)-1)
                            err = np.sum(((values-z)*bf16(s)-w)**2)
                            candidates.append((err, s, z, values.astype(int).tolist()))
                    _, s, z, values = min(candidates)
                else:
                    s, z = 0, 1 << (bits-1)
                    values = [z]*128
                self.assertEqual(struct.unpack_from("<H", panel, sc+2*g)[0], s)
                self.assertEqual(panel[zp+g], z)
                packet = sum(v << (i*bits) for i, v in enumerate(values))
                start = codes+16*bits*g
                self.assertEqual(panel[start:start+16*bits], packet.to_bytes(16*bits, "little"))

    def test_watchdog(self):
        argv = ["tool", "screen", "panels", "--teacher", "full.npz"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(c.subprocess, "run") as run:
            run.side_effect = c.subprocess.TimeoutExpired("screen", 60)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(c.main(), 124)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["timeout"], 60)
            self.assertEqual(run.call_args.args[0][2], "_candidate")

    def test_oracle_adapter(self):
        # Real DLL and files, fake only the unavailable Torch + L0 checkpoint.
        # A new cold route must not silently fall back to the teacher.
        codec = c.Codec(LIB)
        raw = bytes(3649536)
        logits = np.zeros((5, 120832), dtype=np.float32)
        golden = {"sha256": {"logits": c.digest(logits.tobytes())}}

        class Weights:
            def __init__(self, ckpt):
                self.hot = 0

            def expert(self, name, e, x):
                self.hot += 1
                return x

        def forward(args, w, out):
            self.assertEqual(args.layers, 42)
            x = np.zeros((1, 1536), dtype=np.float32)
            name = "model.layers.1.mlp.experts."
            w.expert(name+"gate_up_proj", 0, x)
            self.assertEqual(w.hot, 1)
            for projection, width in (("gate_up", 3072), ("down", 1536)):
                y = w.expert(name+projection+"_proj", 511, x)
                self.assertEqual(y.shape, (1, width))
            self.assertEqual(w.hot, 1)
            out["logits"] = SimpleNamespace(contiguous=lambda: SimpleNamespace(numpy=lambda: logits))

        torch = mock.MagicMock()
        torch.from_numpy.side_effect = lambda x: x
        torch.nn.functional.linear.side_effect = lambda x, w: x @ w.T
        run = SimpleNamespace(run_text=forward, memory_guard=lambda: None, verify=mock.Mock())
        ckpt = SimpleNamespace(summary={"manifest_sha256": "fixture"})
        with tempfile.TemporaryDirectory(dir=LIB.parent) as tmp, \
                mock.patch.dict(sys.modules, {"torch": torch, "run": run,
                                             "weights": SimpleNamespace(Weights=Weights)}), \
                mock.patch.object(c, "Checkpoint", return_value=ckpt), \
                mock.patch.object(c, "raw_expert", return_value=raw), \
                mock.patch.object(c, "GOLD", golden), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            teacher = root/"full.npz"
            np.savez(teacher, logits=logits, metadata="{}")
            manifest = dict(ranks=[list(range(512))]*41, gpu=[1, 510], mode="example",
                            checkpoint="fixture", panels={})
            for layer in range(1, 42):
                panel, _ = codec.pack(raw, layer, 511, "example")
                name = c.key(layer, 511)
                manifest["panels"][name] = dict(bytes=len(panel), sha256=c.digest(panel))
                (root/(name+".hycb")).write_bytes(panel)
            (root/"manifest.json").write_text(json.dumps(manifest))
            args = SimpleNamespace(action="identity", teacher=teacher, model=root, lib=LIB, directory=root)
            self.assertEqual(c.evaluate(args), 0)
            args.action = "_candidate"
            self.assertEqual(c.evaluate(args), 0)
            path = root/"01-511.hycb"
            path.write_bytes(panel)  # valid bytes from a different layer
            with self.assertRaises(ValueError):
                c.evaluate(args)

    def test_screen(self):
        a = np.zeros((5, 120832), dtype=np.float32)
        a[:, 1] = 3
        self.assertFalse(c.metrics(a, a)["reject"])
        b = a.copy()
        b[-1, 2] = 4
        r = c.metrics(a, b)
        self.assertTrue(r["reject"])
        self.assertEqual(r["mean_delta_nll"], 0)
        self.assertEqual(r["top1_flips"], 1)
        b = a.copy()
        b[1, c.IDS[2]] = -.05
        r = c.metrics(a, b)
        self.assertTrue(r["reject"])
        self.assertEqual(r["top1_flips"], 0)
        self.assertAlmostEqual(r["mean_delta_nll"], .0125, places=6)
        b[1, c.IDS[2]] = -.03
        self.assertFalse(c.metrics(a, b)["reject"])
        b[0, 0] = np.inf
        with self.assertRaises(ValueError):
            c.metrics(a, b)

    def test_owners(self):
        ranks = np.tile(np.arange(511, -1, -1), (41, 1))
        owner = c.placement(ranks, [30, 100])
        self.assertEqual(np.sum(owner == -1), 41*382)
        self.assertEqual(np.sum(owner == 0), 41*30)
        self.assertEqual(np.sum(owner == 1), 41*100)
        ranks[0, 1] = ranks[0, 0]
        with self.assertRaises(ValueError):
            c.placement(ranks, [30, 100])


if __name__ == "__main__":
    unittest.main()
