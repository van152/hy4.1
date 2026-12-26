"""Set HY4_VIT and HY4_VIT_REPLAY for the bit-exact host schedule test.
HY4_REPLAY_MATH=fp16x2 additionally models operand rounding instead of exact
FP32. For device math use run.sh under gpu_lock. All modes keep L11 gates.
HY4_VIT_TIMING=1 adds encode_ms to parity results outside strict recovery.
"""
import ctypes as c
import hashlib
import json
import math
import os
import unittest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .hip import HipTower, _Grid, _Read, _Request
from .image import START, PAD, END, Plan
from .tower import Tower, reader

_KERNEL = c.CFUNCTYPE(c.c_int, c.c_char_p, *([c.c_void_p]*4), c.c_int, c.c_int, c.c_int)


def view(address, *shape, dtype=torch.float32):
    buf = (c.c_ubyte * (math.prod(shape)*dtype.itemsize)).from_address(address)
    return torch.frombuffer(buf, dtype=dtype).view(*shape)


def weight(address, *shape):
    return view(address, *shape, dtype=torch.bfloat16).float()


def mixed_mm(a, b, mode, weight=False):
    # Operand-rounding model, not an emulator of the WMMA summation tree.
    dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    ah = a.to(dtype).float()
    if mode == "fp16x2" and weight:
        bh = (b*256).half().float()/256
    else:
        bh = b.to(dtype).float()
    dot = ah @ bh
    if mode == "fp16x2":
        al = ((a-ah)*4096).half().float()
        low = al @ bh
        if not weight:
            low += ah @ ((b-bh)*4096).half().float()
        dot.add_(low, alpha=1/4096)
    return dot


def mixed_sdpa(q, k, v, mode):
    step = 32 if mode == "fp16x2" else 64
    peak = q.new_full((*q.shape[:2], 1), -torch.inf)
    mass, acc = torch.zeros_like(peak), torch.zeros_like(q)
    for i in range(0, k.shape[1], step):
        sl = slice(i, i+step)
        score = mixed_mm(q, k[:, sl].transpose(1, 2), mode) * (72**-.5)
        hi = torch.maximum(peak, score.amax(-1, keepdim=True))
        factor, p = (peak-hi).exp(), (score-hi).exp()
        mass = mass * factor + p.sum(-1, keepdim=True)
        acc = acc * factor + mixed_mm(p, v[:, sl], mode)
        peak = hi
    return acc/mass


def cpu_kernel(grid, op, x, a, b, y, m, k, n, mode="fp32"):
    # Replay the native operator stream with L11's CPU primitive choices.
    # No Tower, attention helper, input reader or tensor names in this adapter.
    if op == b"pos":
        table = weight(a, 16385, 1152)[1:].T.view(1, 1152, 128, 128)
        pos = F.interpolate(table, scale_factor=((m+.1)/128, (k+.1)/128),
                            mode="bilinear", align_corners=False)
        view(y, m*k, 1152).add_(pos.flatten(2)[0].T)
    elif op == b"norm":
        rows, scale = view(x, m, k), weight(a, k)
        if b:
            result = F.layer_norm(rows, (k,), scale, weight(b, k))
        else:
            result = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True)+1e-5) * scale
        view(y, m, k).copy_(result)
    elif op == b"sdpa":
        q = view(x, m, 16, 72).transpose(0, 1)
        keys = view(a, k, 16, 72).transpose(0, 1)
        values = view(b, k, 16, 72).transpose(0, 1)
        dst = view(y, m, 16, 72)
        if mode != "fp32":
            dst.copy_(mixed_sdpa(q, keys, values, mode).transpose(0, 1))
            return
        for i in range(0, m, 256):
            scores = (q[:, i:i+256] @ keys.transpose(1, 2)) * (72**-.5)
            scores -= scores.amax(-1, keepdim=True)
            if k <= 256:
                out = scores.softmax(-1) @ values
            else:
                p = scores.exp()
                acc = torch.zeros_like(q[:, i:i+256])
                out = acc.baddbmm_(p, values).div_(p.sum(-1, keepdim=True))
            dst[i:i+256].copy_(out.transpose(0, 1))
    else:
        rows, matrix, bias = view(x, m, k), weight(a, n, k), weight(b, n)
        if k == 768 and mode in ("fp32", "fp16x2"):
            result = F.conv2d(rows.view(m, 3, 16, 16), matrix.view(n, 3, 16, 16), bias, 16).flatten(1)
        elif mode != "fp32":
            result = mixed_mm(rows, matrix.T, mode, weight=True) + bias
        elif k == 4608:
            # Reconstruct the original NHWC-backed convolution geometry from
            # the native OIHW gather; batching windows changes CPU reductions.
            h, w = grid.h//2, grid.w//2
            side = 2 if n == 4608 else 1
            data = rows.view(h, w, -1, side, side).permute(0, 3, 1, 4, 2)
            data = data.reshape(1, h*side, w*side, -1).permute(0, 3, 1, 2)
            conv = F.conv2d(data, matrix.view(n, -1, side, side), bias, side)
            # Keep channels-last 4D through GELU: Torch selects a different
            # CPU implementation after flattening, changing low bits.
            if op == b"gelu":
                conv = F.gelu(conv)
            view(y, m, n).copy_(conv.permute(0, 2, 3, 1).reshape(m, n))
            return
        elif 4304 in (k, n):
            # L11 splits just the MLP projections at 256 rows.
            result = torch.cat([F.linear(r, matrix, bias) for r in rows.split(256)])
        else:
            result = F.linear(rows, matrix, bias)
        dest = view(y, m, n)
        if op == b"add":
            dest.add_(result)
        else:
            dest.copy_(F.gelu(result) if op == b"gelu" else result)


class Replay(HipTower):
    def _invoke(self, request):
        errors = []

        @_KERNEL
        def kernel(*args):
            try:
                cpu_kernel(request.grid, *args, mode=self.precision)
                return 0
            except BaseException as exc:
                errors.append(exc)
                return 1

        fn = self.lib.hy4_vit_replay
        fn.argtypes = [c.POINTER(_Request), _KERNEL]
        fn.restype = c.c_int
        if fn(c.byref(request), kernel):
            raise errors[0] if errors else RuntimeError("host replay failed")


class Compensation(unittest.TestCase):
    def test_small_bf16_weights(self):
        # These real BF16 exponents include a tie at half's smallest subnormal.
        w = torch.tensor([[2.0**-25, -2.0**-26, 1.125]], dtype=torch.bfloat16).float()
        x = torch.ones(1, 1)
        self.assertFalse(torch.equal(x @ w.half().float(), w))
        self.assertTrue(torch.equal(mixed_mm(x, w, "fp16x2", weight=True), w))


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        if "HY4_VIT_DEVICE" in os.environ:
            cls.encoder = HipTower(None, int(os.environ["HY4_VIT_DEVICE"]),
                                   precision=os.environ.get("HY4_VIT_MATH", "fp32"))
        elif "HY4_VIT_REPLAY" in os.environ:
            cls.encoder = Replay(None, library=os.environ["HY4_VIT_REPLAY"],
                                 precision=os.environ.get("HY4_REPLAY_MATH", "fp32"))
        else:
            raise unittest.SkipTest("set HY4_VIT_DEVICE under lock or set HY4_VIT_REPLAY")

    def test_budget(self):
        plan = Plan(2048, 2048)
        size = self.encoder.workspace(plan)
        self.assertEqual(plan.grid_thw, (1, 128, 128))
        self.assertEqual(plan.rows, 4160)
        self.assertEqual(len(plan.expand([START, PAD, END], capacity=4162).ids), 4162)
        self.assertGreater(size, 0)
        self.assertLessEqual(size, 350 << 20)
        for h in range(1, 4097):
            w = 4096//h
            self.assertLessEqual(self.encoder.workspace(Plan(h*32, w*32)), size)
            self.assertEqual(self.encoder.lib.hy4_vit_bytes(2*h, 2*w+2), 0)
        for h, w in [(0, 2), (2, 1), (127, 128), (2**31-2, 2**31-2)]:
            self.assertEqual(self.encoder.lib.hy4_vit_bytes(h, w), 0)
        print("workspace_bytes", size)

    def test_full_schedule(self):
        if not isinstance(self.encoder, Replay):
            self.skipTest("2K address audit uses the CPU replay library")
        plan = Plan(2048, 2048)
        limit = self.encoder.workspace(plan)
        base, flops, tensors, payload, attention = None, 0, 0, 0, 0
        residual, normalized, norms = None, None, 0
        patches = torch.zeros(16384, 768)
        features = torch.empty(4160, 3072)
        errors = []

        @_Read
        def read(_, name, dims, rank, dst):
            nonlocal tensors, payload
            tensors += 1
            payload += math.prod(dims[:rank])*2
            if name == b"vit.perceive.image_newline":
                view(dst, 3072, dtype=torch.bfloat16).fill_(-1)
            return 0  # C++ staging buffers are zero-initialized

        def check(address, size):
            if address < base or address+size > base+limit:
                errors.append((address-base, size))

        @_KERNEL
        def audit(op, x, a, b, y, m, k, n):
            nonlocal base, flops, attention, residual, normalized, norms
            if base is None:
                base = a  # patch weights start at offset zero
            if op == b"sdpa":
                # Q must come from the current residual tile, even when
                # the first tile reuses the last K/V normalization.
                if normalized != (residual+(attention%8)*2048*1152*4, y):
                    errors.append(("stale query tile", attention))
                attention += 1
                flops += 4*m*k*1152
                check(x, m*1152*4)
                check(y, m*1152*4)
                check(a, k*1152*4)
                check(b, k*1152*4)
            elif op == b"pos":
                residual = x
                check(x, m*k*1152*4)
                check(a, 16385*1152*2)
            elif op == b"norm":
                normalized = (x, y)
                norms += 1
                check(x, m*k*4)
                check(y, m*k*4)
                check(a, k*2)
                if b:
                    check(b, k*2)
            else:
                flops += 2*m*k*n
                check(x, m*k*4)
                check(y, m*n*4)
                check(a, k*n*2)
                check(b, n*2)
                if n == 3072:
                    view(y, m, n)[:, 0].copy_(torch.arange(m))
            return 0

        req = _Request(_Grid(128, 128), patches.data_ptr(), features.data_ptr(), read, None)
        fn = self.encoder.lib.hy4_vit_replay
        fn.argtypes = [c.POINTER(_Request), _KERNEL]
        self.assertEqual(fn(c.byref(req), audit), 0)
        self.assertEqual(errors, [])
        self.assertEqual((tensors, payload), (441, 933258720))
        self.assertEqual((attention, flops), (27*8, 47186523979776))
        self.assertEqual(norms, 27*(3*8-1)+1)
        rows = features.view(64, 65, 3072)
        self.assertTrue((rows[:, -1] == -1).all())
        self.assertTrue(torch.equal(rows[:, :-1, 0].reshape(-1), torch.arange(4096)))

    @unittest.skipUnless("HY4_VIT_DEVICE" in os.environ, "guarded HIP run only")
    def test_full_device(self):
        # A cold single encode. Sysfs samples include runtime/context overhead
        # and other clients. They are not an allocator high-water mark.
        plan = Plan(2048, 2048)
        pixels = torch.from_numpy(np.linspace(-1, 1, 2048*2048*3, dtype=np.float32).reshape(2048, 2048, 3))
        files = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
        self.assertGreaterEqual(len(files), 2)

        def used():
            return [int(f.read_text()) for f in files]

        read = reader(os.environ["HY4_VIT"])
        samples = []

        def tracked(name):
            if name.endswith("input_layernorm.weight") or name == "vit.perceive.image_newline":
                samples.append(used())
            return read(name)

        self.encoder.read = tracked
        before = used()
        start = perf_counter()
        features = self.encoder.encode(pixels)
        elapsed = perf_counter()-start
        after = used()
        self.assertEqual(features.shape, (4160, 3072))
        self.assertEqual(len(samples), 28)
        self.assertTrue((features[64::65] == read("vit.perceive.image_newline").float()).all())
        print(json.dumps(dict(device=self.encoder.device, precision=self.encoder.precision, encode_ms=elapsed*1000,
                              workspace=self.encoder.workspace(plan), cards=[str(f) for f in files],
                              before=before, sampled_max=list(map(max, zip(*samples))), after=after,
                              sha256=hashlib.sha256(features.numpy()).hexdigest())), flush=True)

    def test_fail_closed(self):
        pixels = torch.zeros(64, 96, 3)
        self.encoder.read = lambda name: torch.zeros(1)
        with self.assertRaises(ValueError):
            self.encoder.encode(pixels)
        with self.assertRaises(InterruptedError):
            self.encoder.encode(pixels, cancelled=lambda: True)

    def compare(self, h, w):
        if not os.environ.get("HY4_VIT"):
            self.skipTest("set HY4_VIT to real checkpoint")
        pixels = torch.from_numpy(np.linspace(-1, 1, h*w*3, dtype=np.float32).reshape(h, w, 3))
        read = reader(os.environ["HY4_VIT"])
        plan = Plan(h, w)
        ref, got, counts = {}, {}, {}

        def tracked(name):
            self.assertNotIn(name, counts)
            raw = read(name)
            counts[name] = raw.nbytes
            return raw

        self.encoder.read = tracked
        reference = os.environ.get("HY4_VIT_REFERENCE")
        if reference:
            # run.sh computes the L11 oracle *before* the 30 s GPU lease.
            with np.load(reference, allow_pickle=False) as data:
                info = json.loads(data["metadata"].item())
                self.assertIsNone(info["hip_device"])
                self.assertEqual(info["layers"], 27)
                self.assertEqual(info["profile"], "f32")
                self.assertEqual(info["shape"], [plan.rows, 3072])
                ref.update((key, torch.from_numpy(data[key])) for key in data.files if key != "metadata")
                expected = ref["image_features"]
                self.assertEqual(expected.dtype, torch.float32)
                self.assertEqual(list(expected.shape), info["shape"])
                self.assertEqual(hashlib.sha256(expected.numpy()).hexdigest(), info["sha256"])
        else:
            if h*w > 1024*16**2:
                self.fail("prepare large CPU fixture before taking GPU lock")
            Tower(read).encode(pixels, trace=ref)
        trace = got if h*w <= 1024*16**2 else None
        start = perf_counter()
        features = self.encoder.encode(pixels, trace=trace)
        encode_ms = (perf_counter()-start)*1000
        got["image_features"] = features
        self.assertEqual((len(counts), sum(counts.values())), (441, 933258720))
        self.assertEqual(ref.keys(), got.keys())
        self.assertEqual(features.shape, (plan.rows, 3072))
        cols = plan.merged[1]
        newline = read("vit.perceive.image_newline").float()
        self.assertTrue((features[cols-1::cols] == newline).all())
        stats = {}
        for key, expected in ref.items():
            self.assertEqual(got[key].shape, expected.shape, key)
            diff = got[key].double()-expected
            rel = diff.norm(dim=-1) / expected.double().norm(dim=-1).clamp_min(1e-12)
            stats[key] = [diff.abs().max().item(), rel.max().item()]
        # Recovery validates the exact set of receipt fields.
        result = dict(size=[h, w], backend=type(self.encoder).__name__,
                      precision=self.encoder.precision, errors=stats,
                      sha256=hashlib.sha256(features.numpy()).hexdigest())
        if os.environ.get("HY4_VIT_TIMING") == "1":
            result["encode_ms"] = encode_ms
        print(json.dumps(result), flush=True)
        for key, (maximum, relative) in stats.items():
            if ((isinstance(self.encoder, Replay) and self.encoder.precision == "fp32")
                    or os.environ.get("HY4_VIT_EXACT") == "1"
                    or key == "vision_patches"):
                self.assertTrue(torch.equal(ref[key], got[key]), key)
            self.assertLessEqual(maximum, 1e-2, key)
            self.assertLessEqual(relative, 2e-4, key)

    def test_small(self):
        self.compare(64, 96)

    def test_rect(self):
        self.compare(256, 288)

    @unittest.skipUnless("HY4_VIT_DEVICE" in os.environ and "HY4_VIT_SIZE" in os.environ,
                         "prepare a matching large CPU reference outside the GPU lease")
    def test_large(self):
        size = int(os.environ["HY4_VIT_SIZE"])
        self.assertIn(size, (1024, 2048))
        self.compare(size, size)
