"""TCP client for a remote Hy4.1-flash vision tower (see remote_server.py).

Wire protocol (HTTP/1.1, one request per image, trusted LAN only):

  GET  /health
       -> 200 JSON {"ok": true, "device": ..., "precision": ..., "rows_max": ...}
  POST /encode
       X-Hy4-Height / X-Hy4-Width: 32-aligned image size of the preprocessed pixels
       X-Hy4-Pixels: "f32" (default) or "f16" payload dtype
       X-Hy4-Token: optional shared secret (server --token)
       body: raw little-endian float32 or float16 RGB HWC pixels in [-1, 1]
       -> 200: header X-Hy4-Rows / X-Hy4-Cols / X-Hy4-Precision / X-Hy4-Encode-Ms,
          body raw little-endian float32 features [rows, 3072]
       -> non-200: JSON {"error": "..."}

The client keeps the exact ``Tower.encode`` call contract so
``engine.server.vision.prepare`` and ``engine.vision.__main__`` need no special
cases.  Only the Python standard library is imported at module import time;
torch/numpy are loaded inside ``encode`` like the CPU tower's preprocessing.
"""
import http.client
import json
import os
from urllib.parse import urlsplit

MAX_PIXELS = 2048 * 2048
COLS = 3072


class RemoteTower:
    def __init__(self, url, timeout=300.0, token=None, pixels="f32"):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("remote vision url must be http://HOST:PORT")
        if pixels not in ("f32", "f16"):
            raise ValueError("pixels must be f32 or f16")
        self.url = url.rstrip("/")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.base = parts.path.rstrip("/")
        self.timeout = float(timeout)
        self.token = token or None
        self.pixels = pixels

    def _headers(self, extra=None):
        headers = {"Connection": "close"}
        if self.token:
            headers["X-Hy4-Token"] = self.token
        if extra:
            headers.update(extra)
        return headers

    def health(self):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=min(self.timeout, 10.0))
        try:
            conn.request("GET", self.base + "/health", headers=self._headers())
            resp = conn.getresponse()
            body = resp.read()
        except OSError as exc:
            raise RuntimeError("remote vision health failed: %s" % (exc,)) from exc
        finally:
            conn.close()
        if resp.status != 200:
            raise RuntimeError("remote vision health status %d: %s" % (resp.status, body[:200]))
        return json.loads(body.decode("utf-8"))

    def encode(self, pixels, *, trace=None, cancelled=None):
        if trace is not None:
            raise ValueError("remote vision tower does not support trace")
        import numpy as np
        import torch

        if (pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.device.type != "cpu"
                or pixels.dtype != torch.float32):
            raise ValueError("expected one normalized CPU float32 HWC RGB tensor")
        height, width = int(pixels.shape[0]), int(pixels.shape[1])
        if height * width > MAX_PIXELS:
            raise ValueError("image exceeds pixel budget")
        if cancelled and cancelled():
            raise InterruptedError("vision cancelled")
        if self.pixels == "f32":
            body = np.ascontiguousarray(pixels.numpy(), dtype="<f4").tobytes()
        else:
            body = pixels.detach().to(torch.float16).contiguous().numpy().astype("<f2", copy=False).tobytes()
        headers = self._headers({
            "Content-Type": "application/x-hy4-pixels",
            "Content-Length": str(len(body)),
            "X-Hy4-Height": str(height),
            "X-Hy4-Width": str(width),
            "X-Hy4-Pixels": self.pixels,
        })
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", self.base + "/encode", body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            status = resp.status
            head = {k.lower(): v for k, v in resp.getheaders()}
        except OSError as exc:
            raise RuntimeError("remote vision request failed: %s" % (exc,)) from exc
        finally:
            conn.close()
        if status != 200:
            try:
                message = json.loads(data.decode("utf-8")).get("error", "")
            except (UnicodeDecodeError, ValueError):
                message = data[:200].decode("utf-8", "replace")
            raise RuntimeError("remote vision status %d: %s" % (status, message))
        if cancelled and cancelled():
            raise InterruptedError("vision cancelled")
        try:
            rows = int(head["x-hy4-rows"])
            cols = int(head["x-hy4-cols"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError("remote vision response missing shape headers") from exc
        from .image import Plan
        expect_rows = Plan(height, width).rows
        if cols != COLS or rows != expect_rows:
            raise RuntimeError("remote vision shape mismatch: got %dx%d expected %dx%d" % (
                rows, cols, expect_rows, COLS))
        if len(data) != rows * cols * 4:
            raise RuntimeError("remote vision payload size mismatch: %d" % len(data))
        arr = np.frombuffer(data, dtype="<f4").reshape(rows, cols)
        if not np.isfinite(arr).all():
            raise RuntimeError("remote vision returned non-finite features")
        return torch.from_numpy(arr.copy())


def tower_from_env():
    """Return a RemoteTower when HY4_VISION_URL is set, else None (legacy CPU path)."""
    url = os.environ.get("HY4_VISION_URL", "").strip()
    if not url:
        return None
    return RemoteTower(
        url,
        timeout=float(os.environ.get("HY4_VISION_TIMEOUT", "300")),
        token=os.environ.get("HY4_VISION_TOKEN") or None,
        pixels=os.environ.get("HY4_VISION_PIXELS", "f32"),
    )
