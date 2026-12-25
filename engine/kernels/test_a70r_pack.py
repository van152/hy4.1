"""python -B -m unittest engine.kernels.test_a70r_pack"""

import io
import itertools
import math
import os
import struct
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if __package__:
    from . import a70r_pack as a
else:
    import a70r_pack as a


def decode(panel):
    """Independent LE bit reader; reconstruct checkpoint order (including GU pairs)."""
    n = a.N
    out = np.empty((3, n, n), np.float32)
    widths = np.zeros((2, n), np.int32)
    for i in range(6):
        count, bits, down, ids, codes, scales, zeros = struct.unpack_from("<HBB4I", panel, 64 + 32 * i)
        assert (bits, down) == (2 + i % 3, i // 3)
        if not count:
            assert ids == codes == scales == zeros == 0
            continue
        rows = np.frombuffer(panel, "<u2", count, ids)
        assert (rows[1:] > rows[:-1]).all() and not widths[down, rows].any()
        widths[down, rows] = bits
        g = count * (2 - down) * 12
        buf = np.frombuffer(panel, "u1", g * bits * 16, codes)
        digits = np.unpackbits(buf, bitorder="little").reshape(g, 128, bits)
        q = digits @ (1 << np.arange(bits, dtype="u1"))
        s = np.frombuffer(panel, "<u2", g, scales).astype("<u4") << 16
        z = np.frombuffer(panel, "u1", g, zeros)[:, None] if bits < 4 else 8
        values = (q.astype(np.float32) - z) * s.view("<f4")[:, None]
        out[2 * down : 2 + down, rows] = values.reshape(count, 2 - down, n).transpose(1, 0, 2)
    assert widths.min() >= 2
    return out, widths


class Allocation(unittest.TestCase):
    def test_byte_math(self):
        self.assertEqual(a.panel_size(a.EXAMPLE), 2379008)
        self.assertEqual(a.panel_size(a.IDENTITY), 3655936)
        self.assertEqual(a.panel_size((1536, 0, 0, 0, 1536, 0)), 2236672)
        for mode, expected in [("A65", [2596096, 2187520, 2052352]), ("A70R", [2453248, 2126080, 1997056])]:
            self.assertEqual([a.panel_size(a.quota(mode, l, True)) for l in (37, 36, 32)], expected)
            self.assertEqual(a.quota(mode, 10, False), a.IDENTITY)
        with self.assertRaises(ValueError):
            a.quota("A70R", 0, True)

    def test_exact_six_l5_layouts(self):
        plans = list(a.l5_plans())
        expected = [33870019328, 33828625664, 33639181568, 33602488064, 34676761856, 34652109056]
        for layout, size in zip(plans, expected, strict=True):
            r = layout["A70R"]
            self.assertEqual(r["unseen"], 115)
            self.assertEqual(r["arena_bytes"], size)
            self.assertEqual(r["ratio"], (20992 - sum(layout["slots"])) * 3649536 / size)
            self.assertTrue(r["meets_170"])
        owner = np.full((41, 512), -1)
        self.assertFalse(a.budget(owner, np.zeros_like(owner))["meets_170"])
        owner[24, 42] = 0
        with self.assertRaises(ValueError):
            a.check_owner(owner, "B25")

    def test_optimum_against_exhaustive(self):
        rng = np.random.default_rng(27)
        for counts in [(2, 2, 2), (0, 4, 2), (4, 2, 0), (0, 0, 6)]:
            for _ in range(8):
                costs = rng.integers(0, 100, (3, 6))
                costs[2] = 0
                widths = a.allocate(*costs[:2], counts, pairs=True)
                target = np.repeat([0, 1, 2], counts)
                actual = costs[widths - 2, np.arange(6)].sum()
                self.assertEqual(
                    actual, min(costs[p, np.arange(6)].sum() for p in set(itertools.permutations(target)))
                )
                np.testing.assert_array_equal(np.sort(widths), target + 2)

    def test_round_trip_and_integrity(self):
        rng = np.random.default_rng(17)
        n = a.N
        codes = rng.integers(0, 16, (3, n, n), dtype=np.uint8)
        codes[0, 7, :128] = 8
        packed = codes[:, :, ::2] | (codes[:, :, 1::2] << 4)
        scales = rng.integers(0x3B80, 0x3C80, (3, n, 12), dtype="<u2")
        scales[1, 8, 4] = 0
        scales[2, 9, 2] = 0xBC00
        raw = b"".join(x.tobytes() for x in (packed[:2], scales[:2], packed[2], scales[2]))
        teacher = (codes.astype(np.float32) - 8) * np.repeat(
            (scales.astype("<u4") << 16).view("<f4"), 128, axis=2
        )
        identity, _ = a.pack_panel(raw, 1, 3, "A70R")
        recovered, widths = decode(identity)
        self.assertTrue((widths == 4).all())
        np.testing.assert_array_equal(recovered, teacher)
        for d in (0, 1):
            co, sc = struct.unpack_from("<II", identity, 72 + 32 * (2 + 3 * d))
            for arr, offset in ((packed, co), (scales, sc)):
                expected = arr[2].tobytes() if d else arr[:2].transpose(1, 0, 2).tobytes()
                self.assertEqual(identity[offset : offset + len(expected)], expected)
        x = rng.normal(size=(2, n))
        gu = x @ teacher[:2].reshape(2 * n, n).T
        sample = (np.array([[0.4], [0.8]]), x, gu, a.cm.activation(gu)[0] @ teacher[2].T)
        panel, proxy = a.pack_panel(raw, 1, 3, "A70R", sample)
        self.assertEqual(len(panel), 2453248)
        mixed, widths = decode(panel)
        np.testing.assert_array_equal(
            [np.bincount(v, minlength=5)[2:] for v in widths], [[1152, 288, 96], [0, 1344, 192]]
        )
        for i in range(3):
            keep = widths[i // 2] == 4
            np.testing.assert_array_equal(mixed[i, keep], teacher[i, keep])
        importance = a.cm.sensitivity(sample, teacher[2]).reshape(3, n, n)
        errors = (importance * (mixed - teacher.astype(float)) ** 2).sum(axis=(1, 2))
        np.testing.assert_allclose(proxy, [errors[0] + errors[1], errors[2]], rtol=1e-10)
        if os.environ.get("HYCB_LIB"):
            codec = a.cm.Codec(Path(os.environ["HYCB_LIB"]))
            self.assertEqual(identity, codec.pack(raw, 1, 3, "identity")[0])
            np.testing.assert_array_equal(codec.expand(panel, 1, 3, False), mixed[:2].reshape(-1, n))
            np.testing.assert_array_equal(codec.expand(panel, 1, 3, True), mixed[2])
        info = {"offset": 0, "length": len(panel), "sha256": a.cm.digest(panel)}
        for payload, expert in ((panel, 2), (panel[:-1], 3), (panel[:-1] + bytes([panel[-1] ^ 1]), 3)):
            with self.assertRaises(ValueError):
                a.read_panel(io.BytesIO(payload), info, 1, expert, a.quota("A70R", 1, True))


class Screening(unittest.TestCase):
    def test_rejection(self):
        teacher = np.zeros((5, 120832), np.float32)
        candidate = teacher.copy()
        self.assertFalse(a.cm.metrics(teacher, candidate)["reject"])
        candidate[4, 1] = 1
        self.assertTrue(a.cm.metrics(teacher, candidate)["reject"])
        candidate[:] = 0
        candidate[0, a.cm.IDS[1]] = -0.1
        m = a.cm.metrics(teacher, candidate)
        self.assertEqual(m["top1_flips"], 0)
        self.assertGreater(m["mean_delta_nll"], math.log(1.01))
        self.assertTrue(m["reject"])
        candidate[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            a.cm.metrics(teacher, candidate)

    def test_directory_and_unseen_policy(self):
        owner = np.zeros((41, 512), dtype=np.int8)
        owner[0, 3] = owner[31, 0] = -1
        visits = np.zeros_like(owner)
        visits[31, 0] = 1
        panels = {
            "01-003": {"train_count": 0, "offset": 0, "length": 3655936},
            "32-000": {"train_count": 1, "offset": 3655936, "length": 1997056},
        }
        cfg = {
            "abi": "HYCB-v1",
            "owner": owner.tolist(),
            "owner_sha256": a.cm.digest(owner.tobytes()),
            "topology": "A0",
            "mode": "A70R",
            "panels": panels,
            "hot_sha256": ["a" * 64] * 41,
            "checkpoint": "test",
            "training": ["b" * 64],
            "budget": a.budget(owner, visits),
        }
        slab = io.BytesIO(bytes(3655936 + 1997056))
        a.preflight(cfg, owner, slab, "test", "A0")
        for info, patch in [
            (panels["01-003"], {"train_count": 1}),
            (panels["32-000"], {"offset": 0}),
            (panels, {"01-001": panels["01-003"]}),
        ]:
            with mock.patch.dict(info, patch), self.assertRaises(ValueError):
                a.preflight(cfg, owner, slab, "test", "A0")
        slab.truncate(3655936 + 1997055)
        with self.assertRaises(ValueError):
            a.preflight(cfg, owner, slab, "test", "A0")

    def test_screen_result_and_drain(self):
        import json

        good = {
            "identity": False,
            "scope": "reject-only",
            "logits": 604160,
            "ids": a.cm.IDS,
            "cold_touches": 4,
            "mixed_touches": 3,
            "top1_flips": 0,
            "mean_delta_nll": 0.0,
            "delta_nll_by_token": [0.0] * 4,
            "reject": False,
            "identity_sha256": "f" * 64,
        }
        for change in [
            {"mixed_touches": 0},
            {"top1_flips": 1},
            {"logits": 604159},
            {"mean_delta_nll": 0.1},
            {"identity": True},
        ]:
            with self.assertRaises(ValueError):
                a.verify_result(dict(good, **change), 0)
        with (
            mock.patch.object(a.os, "name", "posix"),
            mock.patch.object(a.os, "sched_getaffinity", return_value=set(range(4)), create=True),
            mock.patch.object(a.os, "killpg", create=True) as kill,
            mock.patch.object(a.signal, "SIGKILL", 9, create=True),
            mock.patch.object(a.subprocess, "Popen") as popen,
        ):
            popen.return_value.communicate.return_value = (json.dumps(good).encode(), None)
            popen.return_value.returncode = 0
            self.assertEqual(a.screen(["out"])[0], 124)
            kill.side_effect = ProcessLookupError
            code, result = a.screen(["out"])
            self.assertEqual((code, result["status"]), (0, "NOT_REJECTED"))

    def test_deadline_never_passes(self):
        with (
            mock.patch.object(a.os, "name", "posix"),
            mock.patch.object(a.os, "sched_getaffinity", return_value=set(range(4)), create=True),
            mock.patch.object(a.os, "killpg", create=True) as kill,
            mock.patch.object(a.signal, "SIGKILL", 9, create=True),
            mock.patch.object(a.subprocess, "Popen") as popen,
        ):
            popen.return_value.communicate.side_effect = subprocess.TimeoutExpired("child", 58)
            code, result = a.screen(["out"])
            self.assertEqual((code, result["status"]), (124, "UNVERIFIED"))
            self.assertLessEqual(popen.return_value.communicate.call_args_list[0].kwargs["timeout"], 58)
            self.assertEqual(kill.call_count, 2)


if __name__ == "__main__":
    unittest.main()
