"""Run with python -m unittest engine.server.vision_test; no GPU or model needed."""
import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from engine.server import vision
from engine.vision import image


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.cpu, self.hip = Mock(), Mock()
        self.reader = Mock()
        self.device = b"AMD Radeon RX 9070 XT"

        def device_name(buf, size, device):
            self.assertEqual(device, 0)
            buf.value = self.device
            return 0

        self.hip.return_value.device = 0
        self.hip.return_value.lib.hipDeviceGetName.side_effect = device_name
        self.enterContext(patch.dict(sys.modules, {
            "engine.vision.tower": SimpleNamespace(Tower=self.cpu, reader=self.reader),
            "engine.vision.hip": SimpleNamespace(HipTower=self.hip),
        }))
        self.enterContext(patch.dict(os.environ, HY4_SERVER_STATS="1"))
        os.environ.pop("HY4_VIT_BACKEND", None)
        self.log = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.pixels = np.zeros((64, 96, 3), dtype=np.float32)
        self.enterContext(patch.object(image, "preprocess", return_value=self.pixels))
        self.chat = SimpleNamespace(image=b"image", limit=1)
        self.codec = SimpleNamespace(directory="model", encode=lambda _: [image.START, image.PAD, image.END])
        self.features = np.ones((3072, 8), dtype=np.float64).T
        self.cpu.return_value.encode.return_value = self.features
        self.hip.return_value.encode.return_value = self.features

    def prepare(self, cancelled=lambda: False, capacity=11):
        return vision.prepare(self.chat, self.codec, capacity, None, cancelled)

    def test_auto_hip(self):
        prompt = self.prepare()
        self.hip.assert_called_once_with(self.reader.return_value, device=0, precision="fp16x2")
        self.cpu.assert_not_called()
        self.assertEqual(prompt.grid, (2, 4))
        self.assertEqual(prompt.features.dtype, np.dtype("<f4"))
        self.assertTrue(prompt.features.flags.c_contiguous)
        self.assertIn("backend=hip:0:fp16x2 rows=8", self.log.getvalue())

    def test_alternate_device_does_not_claim_fp16x2(self):
        self.device = b"AMD Radeon VII"
        self.prepare()
        self.assertIn("backend=hip:0:fp32", self.log.getvalue())
        self.device = b"unknown"
        self.prepare()
        self.assertIn("backend=hip:0:requested-fp16x2", self.log.getvalue())
        os.environ["HY4_VIT_BACKEND"] = "hip"
        with self.assertRaisesRegex(RuntimeError, "HIP vision unavailable"):
            self.prepare()
        self.assertEqual(self.hip.return_value.encode.call_count, 2)
        self.cpu.assert_not_called()

    def test_missing_library_and_reserve(self):
        self.hip.side_effect = OSError("no library")
        self.prepare()
        self.hip.side_effect = None
        self.hip.return_value.encode.side_effect = RuntimeError("ViT VRAM reserve")
        self.prepare()
        self.assertEqual(self.cpu.call_count, 2)
        os.environ["HY4_VIT_BACKEND"] = "hip"
        with self.assertRaisesRegex(RuntimeError, "HIP vision unavailable"):
            self.prepare()
        self.assertEqual(self.cpu.call_count, 2)

    def test_cpu_and_config(self):
        os.environ["HY4_VIT_BACKEND"] = "cpu"
        self.prepare()
        self.hip.assert_not_called()
        self.cpu.assert_called_once()
        os.environ["HY4_VIT_BACKEND"] = "invalid"
        with self.assertRaisesRegex(RuntimeError, "HY4_VIT_BACKEND"):
            self.prepare()

    def test_cancel_and_invalid_features_never_retry(self):
        encode = self.hip.return_value.encode
        for exc, error in [(InterruptedError(), ConnectionError), (ArithmeticError(), ArithmeticError),
                           (KeyError(), RuntimeError)]:
            encode.side_effect = exc
            with self.assertRaises(error):
                self.prepare()
        encode.side_effect = OSError()
        with self.assertRaises(ConnectionError):
            self.prepare(Mock(side_effect=[False, True]))
        encode.side_effect = None
        for bad in [np.full((8, 3072), np.nan), np.zeros((7, 3072))]:
            encode.return_value = bad
            with self.assertRaisesRegex(RuntimeError, "Invalid vision output"):
                self.prepare()
        self.cpu.assert_not_called()

    def test_admission_before_encoding(self):
        with self.assertRaises(vision.Invalid):
            self.prepare(capacity=10)
        with self.assertRaises(ConnectionError):
            self.prepare(lambda: True)
        self.chat.image = None
        self.assertNotIsInstance(self.prepare(), vision.ImagePrompt)
        self.reader.assert_not_called()
