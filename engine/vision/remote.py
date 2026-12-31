"""TCP client for a remote Hy4.1-flash vision tower (see remote_server.py).

Wire protocol (HTTP/1.1 keep-alive, one request per image, trusted LAN only):

  GET  /health
       -> 200 JSON {"ok": true, "device": ..., "precision": ..., ...}
  POST /encode
       X-Hy4-Height / X-Hy4-Width: 32-aligned image size of the preprocessed pixels
       X-Hy4-Pixels: "u8" (lossless RGB 0..255), "f32" or "f16" HWC in [-1, 1]
       X-Hy4-Token: optional shared secret (server --token)
       X-Hy4-Accept-Features: "f16" asks the server to return f16 features when
          its precision is fp16 (f32 otherwise; the response says which)
       -> 200: header X-Hy4-Rows / X-Hy4-Cols / X-Hy4-Features (f16|f32) /
          X-Hy4-Precision / X-Hy4-Encode-Ms, body little-endian features [rows, 3072]
       -> non-200: JSON {"error": "..."}

``pixels="auto"`` (default) sends u8 when the float pixels lie exactly on the
8-bit grid produced by ``engine.vision.image.preprocess`` (verified bit-exact),
otherwise f32.  A small client-side feature cache keyed by payload digest and
server precision can answer repeated images without touching the network.

The client keeps the exact ``Tower.encode`` call contract so
``engine.server.vision.prepare`` and ``engine.vision.__main__`` need no special
cases.  Only the Python standard library is imported at module import time;
torch/numpy are loaded inside ``encode`` like the CPU tower's preprocessing.
"""
import collections
import hashlib
import http.client
import json
import os
import threading
import time
from urllib.parse import urlsplit

MAX_PIXELS = 2048 * 2048
COLS = 3072
CACHE_MB_DEFAULT = 256


class RemoteTower:
    def __init__(self, url, timeout=300.0, token=None, pixels="auto", cache_mb=None):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("remote vision url must be http://HOST:PORT")
        if pixels not in ("auto", "u8", "f32", "f16"):
            raise ValueError("pixels must be auto, u8, f32 or f16")
        self.url = url.rstrip("/")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.base = parts.path.rstrip("/")
        self.timeout = float(timeout)
        self.token = token or None
        self.pixels = pixels
        if cache_mb is None:
            cache_mb = float(os.environ.get("HY4_VISION_CACHE_MB", str(CACHE_MB_DEFAULT)))
        self.cache_limit = max(0, int(float(cache_mb) * 2**20))
        self._cache = collections.OrderedDict()
        self._cache_bytes = 0
        self._precision = None
        self._health_at = 0.0
        self._conn = None
        self._lock = threading.Lock()

    # -- http plumbing --------------------------------------------------
    def _headers(self, extra=None):
        headers = {}
        if self.token:
            headers["X-Hy4-Token"] = self.token
        if extra:
            headers.update(extra)
        return headers

    def _drop(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def _request(self, method, path, body=None, headers=None):
        """One logical request; reconnects once if a kept-alive socket was closed."""
        last = None
        for attempt in (0, 1):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self._conn.request(method, self.base + path, body=body, headers=headers or {})
                resp = self._conn.getresponse()
                data = resp.read()
                status, head = resp.status, {k.lower(): v for k, v in resp.getheaders()}
                if head.get("connection", "").lower() == "close" or resp.version == 10:
                    self._drop()
                return status, head, data
            except (OSError, http.client.HTTPException) as exc:
                last = exc
                self._drop()
                if attempt:
                    break
        raise RuntimeError("remote vision request failed: %s" % (last,))

    # -- public API -----------------------------------------------------
    def health(self):
        with self._lock:
            try:
                status, _, body = self._request("GET", "/health", headers=self._headers())
            except RuntimeError as exc:
                raise RuntimeError("remote vision health failed: %s" % (exc,)) from exc
        if status != 200:
            raise RuntimeError("remote vision health status %d: %s" % (status, body[:200]))
        info = json.loads(body.decode("utf-8"))
        if info.get("precision"):
            self._precision = info["precision"]
        self._health_at = time.monotonic()
        return info

    def _payload(self, pixels, np, torch):
        if self.pixels in ("auto", "u8"):
            q = pixels.mul(127.5).add_(127.5).round_()
            if float(q.min()) >= 0 and float(q.max()) <= 255:
                u8 = q.to(torch.uint8)
                del q
                recon = u8.to(torch.float32).mul_(1 / 255).sub_(0.5).div_(0.5)
                if torch.equal(recon, pixels):
                    del recon
                    return "u8", u8.contiguous().numpy().tobytes()
                del recon
            if self.pixels == "u8":
                raise ValueError("pixels are not on the 8-bit grid")
        if self.pixels == "f16":
            return "f16", pixels.detach().to(torch.float16).contiguous().numpy().astype("<f2", copy=False).tobytes()
        return "f32", np.ascontiguousarray(pixels.numpy(), dtype="<f4").tobytes()

    def _cache_put(self, key, arr):
        if self.cache_limit <= 0:
            return
        nbytes = arr.nbytes
        if nbytes > self.cache_limit:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= old.nbytes
        while self._cache and self._cache_bytes + nbytes > self.cache_limit:
            _, victim = self._cache.popitem(last=False)
            self._cache_bytes -= victim.nbytes
        self._cache[key] = arr
        self._cache_bytes += nbytes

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
        kind, body = self._payload(pixels, np, torch)
        from .image import Plan
        expect_rows = Plan(height, width).rows
        digest = hashlib.blake2b(body, digest_size=16).digest()
        with self._lock:
            if self._precision and time.monotonic() - self._health_at > 30.0:
                try:  # refresh precision/health cheaply; a stale cache must not hide a precision switch
                    status, _, info = self._request("GET", "/health", headers=self._headers())
                    if status == 200:
                        self._precision = json.loads(info.decode("utf-8")).get("precision") or self._precision
                        self._health_at = time.monotonic()
                except (RuntimeError, ValueError):
                    pass
            cached = self._cache.get((self._precision, height, width, digest)) if self._precision else None
            if cached is not None:
                self._cache.move_to_end((self._precision, height, width, digest))
                return torch.from_numpy(cached.copy())
            headers = self._headers({
                "Content-Type": "application/x-hy4-pixels",
                "Content-Length": str(len(body)),
                "X-Hy4-Height": str(height),
                "X-Hy4-Width": str(width),
                "X-Hy4-Pixels": kind,
                "X-Hy4-Accept-Features": "f16, f32",
            })
            status, head, data = self._request("POST", "/encode", body=body, headers=headers)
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
        if cols != COLS or rows != expect_rows:
            raise RuntimeError("remote vision shape mismatch: got %dx%d expected %dx%d" % (
                rows, cols, expect_rows, COLS))
        features = head.get("x-hy4-features", "f32")
        if features == "f16":
            if len(data) != rows * cols * 2:
                raise RuntimeError("remote vision payload size mismatch: %d" % len(data))
            arr = np.frombuffer(data, dtype="<f2").reshape(rows, cols).astype("<f4")
        elif features == "f32":
            if len(data) != rows * cols * 4:
                raise RuntimeError("remote vision payload size mismatch: %d" % len(data))
            arr = np.frombuffer(data, dtype="<f4").reshape(rows, cols).copy()
        else:
            raise RuntimeError("remote vision unknown feature dtype: %r" % (features,))
        if not np.isfinite(arr).all():
            raise RuntimeError("remote vision returned non-finite features")
        precision = head.get("x-hy4-precision")
        if precision:
            if precision != self._precision:
                self._cache.clear()
                self._cache_bytes = 0
            self._precision = precision
            self._health_at = time.monotonic()
            with self._lock:
                self._cache_put((precision, height, width, digest), arr)
        return torch.from_numpy(arr.copy())


DEFAULT_AUTO_URLS = "http://192.168.137.1:8765,http://192.168.1.8:8765"
OFF_VALUES = ("", "off", "none", "local", "0")


def resolve_auto_url(timeout=0.8):
    """Probe the known laptop links (wired 192.168.137.1, then Wi-Fi 192.168.1.8)."""
    raw = os.environ.get("HY4_VISION_AUTO_URLS", DEFAULT_AUTO_URLS)
    for url in (u.strip() for u in raw.split(",")):
        if not url:
            continue
        try:
            RemoteTower(url, timeout=timeout).health()
            return url
        except (RuntimeError, ValueError):
            continue
    return ""


def tower_from_env():
    """Return a RemoteTower for HY4_VISION_URL (or its 'auto' probe), else None (legacy CPU path)."""
    url = os.environ.get("HY4_VISION_URL", "").strip()
    if url.lower() in OFF_VALUES:
        return None
    if url.lower() == "auto":
        url = resolve_auto_url()
        if not url:
            return None
    return RemoteTower(
        url,
        timeout=float(os.environ.get("HY4_VISION_TIMEOUT", "300")),
        token=os.environ.get("HY4_VISION_TOKEN") or None,
        pixels=os.environ.get("HY4_VISION_PIXELS", "auto"),
    )
