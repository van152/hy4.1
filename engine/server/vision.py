"""One static image, never fetch a client-provided path or URL."""
import base64
import binascii
import os
import struct
import sys
import time
from io import BytesIO

from .codec import Invalid, fields, require


def image_bytes(part):
    fields(part, "type image_url")
    obj = part.get("image_url")
    fields(obj, "url detail")
    url = obj.get("url")
    require(obj.get("detail", "auto") == "auto" and isinstance(url, str),
            "Expected data URL with detail=auto")
    header, _, encoded = url.partition(",")
    formats = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
    require(header in formats and encoded, "Expected inline PNG or JPEG")
    try:
        from PIL import Image
        from engine.vision.image import MAX_BYTES, MAX_DECODED_PIXELS, Plan
    except ImportError as exc:
        raise RuntimeError("Vision dependencies unavailable") from exc
    require(len(encoded) <= 4*((MAX_BYTES+2)//3), "Image too large")
    try:
        data = base64.b64decode(encoded, validate=True)
        require(0 < len(data) <= MAX_BYTES and base64.b64encode(data).decode() == encoded,
                "Invalid image encoding")
        with Image.open(BytesIO(data), formats=(formats[header],)) as img:
            require(img.width*img.height <= MAX_DECODED_PIXELS and
                    getattr(img, "n_frames", 1) == 1, "Oversize or animated image")
            Plan.resize(img.height, img.width)
            img.verify()
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError, binascii.Error) as exc:
        raise Invalid("Invalid inline image") from exc
    return data


class ImagePrompt(list):
    """Word IDs with a contiguous CPU FP32 payload for the private pipe."""

    def __init__(self, slots, plan, features):
        super().__init__(slots.ids)
        self.start = slots.span.start
        self.grid = plan.merged
        self.features = features


def warmup():
    """Import the CPU preprocessing stack before listen, without reserving VRAM."""
    try:
        import torch
        from PIL import Image
        from engine.vision import image
    except (ImportError, OSError):
        # Vision dependencies remain optional for text requests.
        return


def _hip_backend(tower, strict):
    # The same fp16x2 request runs as FP32 on gfx906. Do not report requested
    # precision as observed precision if the device order is unknown.
    import ctypes as c

    try:
        get_name = tower.lib.hipDeviceGetName
        get_name.argtypes = [c.c_char_p, c.c_int, c.c_int]
        get_name.restype = c.c_int
        name = c.create_string_buffer(256)
        if get_name(name, len(name), tower.device) == 0:
            if b"9070 XT" in name.value or b"gfx1201" in name.value:
                return "hip:0:fp16x2"
            if not strict and (b"Radeon VII" in name.value or b"gfx906" in name.value):
                return "hip:0:fp32"
    except (AttributeError, OSError):
        pass
    if strict:
        raise RuntimeError("Cannot confirm FP16x2 device")
    return "hip:0:requested-fp16x2"


def _encode(directory, pixels, cancelled):
    from engine.vision.tower import Tower, reader

    mode = os.getenv("HY4_VIT_BACKEND", "auto")
    if mode not in ("auto", "hip", "cpu"):
        raise RuntimeError("HY4_VIT_BACKEND: auto | hip | cpu")
    read = reader(directory)
    if mode != "cpu":
        try:
            from engine.vision.hip import HipTower
            tower = HipTower(read, device=0, precision="fp16x2")
            backend = _hip_backend(tower, mode == "hip")
            return tower.encode(pixels, cancelled=cancelled), backend
        except InterruptedError:
            raise
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            if mode == "hip":
                raise RuntimeError("HIP vision unavailable") from exc
            if cancelled():
                raise InterruptedError("vision cancelled") from exc
            print(f"hy4 vision: HIP unavailable ({type(exc).__name__}), using CPU",
                  file=sys.stderr, flush=True)
    return Tower(read).encode(pixels, cancelled=cancelled), "cpu"


def prepare(chat, codec, capacity, tower, cancelled):
    start = time.perf_counter()
    ids = codec.encode(chat)
    if chat.image is None:
        return ids
    try:
        import numpy as np
        from engine.vision.image import Plan, preprocess
        pixels = preprocess(chat.image)
        plan = Plan(*pixels.shape[:2])
        slots = plan.expand(ids, capacity=capacity, reserve=chat.limit)
    except (ValueError, OSError, SyntaxError) as exc:
        raise Invalid("Invalid image or insufficient physical slots") from exc
    except ImportError as exc:
        raise RuntimeError("Vision dependencies unavailable") from exc
    if cancelled():
        raise ConnectionError("Disconnected")
    try:
        encoding = time.perf_counter()
        if tower is None:
            output, backend = _encode(codec.directory, pixels, cancelled)
        else:
            output, backend = tower.encode(pixels, cancelled=cancelled), "injected"
        features = np.ascontiguousarray(output, dtype="<f4")
    except InterruptedError as exc:
        raise ConnectionError("Vision cancelled") from exc
    except (EOFError, KeyError, struct.error) as exc:
        raise RuntimeError("Invalid vision checkpoint") from exc
    if features.shape != (plan.rows, 3072) or not np.isfinite(features).all():
        raise RuntimeError("Invalid vision output")
    if cancelled():
        raise ConnectionError("Disconnected")
    if os.getenv("HY4_SERVER_STATS") == "1":
        end = time.perf_counter()
        print(f"hy4 vision: backend={backend} rows={plan.rows} "
              f"encode_ms={(end-encoding)*1000:.3f} prepare_ms={(end-start)*1000:.3f}",
              file=sys.stderr, flush=True)
    return ImagePrompt(slots, plan, features)
