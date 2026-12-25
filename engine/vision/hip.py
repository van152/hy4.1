"""Single-image HIP adapter. Loading the library does not allocate the arena."""
import ctypes as c
from pathlib import Path

import torch

from .image import patchify
from .tower import DIM, OUT


_Read = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_char_p, c.POINTER(c.c_int), c.c_int, c.c_void_p)


class _Grid(c.Structure):
    _fields_ = [("h", c.c_int), ("w", c.c_int)]


class _Request(c.Structure):
    _fields_ = [
        ("grid", _Grid), ("patches", c.c_void_p), ("features", c.c_void_p),
        ("read", _Read), ("context", c.c_void_p), ("trace", c.c_void_p * 3),
    ]


PRECISIONS = ("fp32", "bf16", "fp16", "fp16x2")


class HipTower:
    """Native HIP encoder. FP32 is the conservative default.

    On gfx1201 fp16x2 uses two FP16 parts for fidelity. Single-component
    fp16/bf16 are approximate speed experiments, not L11-parity modes.
    On gfx906 explicit fp16 uses DOT2; all other requests fall back to FP32.
    """

    def __init__(self, read, device=0, library=None, *, precision="fp32"):
        if precision not in PRECISIONS:
            raise ValueError("invalid ViT precision")
        self.precision = precision
        if device not in (0, 1):
            raise ValueError("expected HIP device 0 or 1")
        self.read, self.device = read, device
        path = library or Path(__file__).with_name("build") / "libhy4_vit.so"
        self.lib = c.CDLL(str(Path(path).resolve()))
        self.lib.hy4_vit_bytes.argtypes = [c.c_int, c.c_int]
        self.lib.hy4_vit_bytes.restype = c.c_size_t

    def workspace(self, plan):
        return self.lib.hy4_vit_bytes(*plan.grid_thw[1:])

    def _invoke(self, request):
        fn = self.lib.hy4_vit_encode_ex
        fn.argtypes = [c.c_int, c.c_int, c.POINTER(_Request), c.c_char_p, c.c_size_t]
        fn.restype = c.c_int
        error = c.create_string_buffer(512)
        if fn(self.device, PRECISIONS.index(self.precision), c.byref(request), error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))

    @torch.inference_mode()
    def encode(self, pixels, *, trace=None, cancelled=None):
        plan, patches = patchify(pixels)
        patches = patches.contiguous()
        _, h, w = plan.grid_thw
        if not 0 < self.workspace(plan) <= 350 << 20:
            raise ValueError("invalid ViT workspace")
        stages = {}
        if trace is not None:
            if h*w > 1024:
                raise ValueError("diagnostic trace limited to 1024 patches")
            for key in ("vision_embed", "V0.streams", "V26.streams"):
                stages[key] = pixels.new_empty((h*w, DIM))
        output = pixels.new_empty((plan.rows, OUT))
        errors = []

        @_Read
        def read(_, key, dims, rank, dst):
            try:
                if cancelled and cancelled():
                    raise InterruptedError("vision cancelled")
                name = key.decode("ascii")
                raw = self.read(name)
                if (raw.dtype != torch.bfloat16 or raw.device.type != "cpu"
                        or list(raw.shape) != dims[:rank]):
                    raise ValueError("unexpected BF16 tensor: " + name)
                raw = raw.contiguous()
                c.memmove(dst, raw.data_ptr(), raw.nbytes)
                return 0
            except BaseException as exc:
                errors.append(exc)
                return 1

        buffers = (c.c_void_p * 3)(*(v.data_ptr() for v in stages.values()))
        req = _Request(_Grid(h, w), patches.data_ptr(), output.data_ptr(), read, None, buffers)
        try:
            self._invoke(req)
        except RuntimeError:
            if errors:
                raise errors[0] from None
            raise
        if not torch.isfinite(output).all():
            raise ArithmeticError("invalid vision output")
        if trace is not None:
            trace.update(vision_patches=patches, **stages, image_features=output)
        return output
