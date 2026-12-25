"""One plan drives pixel, patch, feature and language-slot counts."""

from dataclasses import dataclass
from io import BytesIO
from math import ceil, floor, sqrt

import numpy as np

START, PAD, END = 120118, 120120, 120119
FACTOR, MAX_AREA = 32, 2048**2
MAX_BYTES, MAX_DECODED_PIXELS = 16 << 20, 16 << 20


@dataclass(frozen=True)
class Plan:
    height: int
    width: int

    def __post_init__(self):
        if (
            min(self.height, self.width) < FACTOR
            or self.height % FACTOR
            or self.width % FACTOR
            or self.height * self.width > MAX_AREA
        ):
            raise ValueError("require a positive 32-aligned grid within the image budget")

    @classmethod
    def resize(cls, h, w):
        if min(h, w) <= 0 or max(h, w) > 200 * min(h, w):
            raise ValueError("invalid image aspect ratio")
        height, width = (round(d / FACTOR) * FACTOR for d in (h, w))
        if height * width > MAX_AREA:
            scale = sqrt(h * w / MAX_AREA)
            height, width = (max(1, floor(d / (FACTOR * scale))) * FACTOR for d in (h, w))
        elif height * width < 4096:
            scale = sqrt(4096 / (h * w))
            height, width = (ceil(d * scale / FACTOR) * FACTOR for d in (h, w))
        return cls(height, width)

    @property
    def grid_thw(self):
        return (1, self.height // 16, self.width // 16)

    @property
    def merged(self):
        return self.height // FACTOR, self.width // FACTOR + 1  # newline column

    @property
    def rows(self):
        h, w = self.merged
        return h * w

    def expand(self, ids, *, capacity, reserve=0):
        """Expand exactly one template placeholder; keep both boundary embeddings."""
        ids = list(ids)
        if any(ids.count(t) != 1 for t in (START, PAD, END)):
            raise ValueError("expected one image")
        p = ids.index(PAD)
        if ids[p - 1 : p + 2] != [START, PAD, END]:
            raise ValueError("broken image placeholder")
        size = len(ids) + self.rows - 1
        if reserve < 0 or size + reserve > capacity:
            raise ValueError("insufficient physical KV slots")
        ids[p : p + 1] = [PAD] * self.rows
        h, w = self.merged
        delta = max(h, w) - self.rows
        pos = np.repeat(np.arange(size, dtype=np.int64)[:, None], 3, axis=1)
        span = slice(p, p + self.rows)
        pos[span] = p
        pos[span, 1:] += np.indices((h, w)).reshape(2, -1).T
        pos[span.stop :] += delta
        return Slots(ids, pos, span, delta)


@dataclass(frozen=True)
class Slots:
    ids: list
    positions: np.ndarray
    span: slice
    delta: int

    def scatter(self, embeddings, features):
        """In-place CPU scatter into an owned [physical slot,3072] text buffer."""
        n = self.span.stop - self.span.start
        if (
            embeddings.shape != (len(self.ids), 3072)
            or features.shape != (n, 3072)
            or self.ids[self.span] != [PAD] * n
        ):
            raise ValueError("pad/embedding mismatch")
        embeddings[self.span] = features


def preprocess(data):
    """Decode one bounded PNG/JPEG. Apply EXIF orientation; discard alpha."""
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("invalid image byte count")
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as img:
        if img.width * img.height > MAX_DECODED_PIXELS or getattr(img, "n_frames", 1) != 1:
            raise ValueError("oversize or animated image")
        Plan.resize(img.height, img.width)
        rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    plan = Plan.resize(*rgb.shape[:2])
    pixels = torch.from_numpy(rgb)
    if tuple(rgb.shape[:2]) != (plan.height, plan.width):
        # TorchVision tensor BICUBIC: round/clamp back to uint8 before rescaling.
        chw = pixels.permute(2, 0, 1)[None].float()
        resized = F.interpolate(
            chw, (plan.height, plan.width), mode="bicubic", align_corners=False, antialias=True
        )
        pixels = resized[0].permute(1, 2, 0).clamp_(0, 255).round_()
    return pixels.float().mul_(1 / 255).sub_(0.5).div_(0.5).contiguous()


def patchify(pixels):
    import torch

    if (
        pixels.ndim != 3
        or pixels.shape[-1] != 3
        or pixels.device.type != "cpu"
        or pixels.dtype != torch.float32
    ):
        raise ValueError("expected one normalized CPU float32 HWC RGB tensor")
    plan = Plan(*pixels.shape[:2])
    low, high = torch.aminmax(pixels)
    if not (-1 <= low and high <= 1):
        raise ValueError("pixels must be finite in [-1,1]")
    _, h, w = plan.grid_thw
    patches = pixels.reshape(h, 16, w, 16, 3).permute(0, 2, 4, 1, 3)
    return plan, patches.reshape(-1, 3, 16, 16)
