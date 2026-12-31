"""HTTP vision-tower service for Hy4.1-flash on a CUDA GPU (e.g. laptop RTX 2060).

Run on the GPU machine from a checkout:

  python -m engine.vision.remote_server \
      --model /mnt/z/llmmodel/hy4.1/Hy4.1-flash-vit-BF16.safetensors \
      --host 0.0.0.0 --port 8765 --precision fp32

The service is a thin, stateless wrapper around GpuTower: one image in, one
[rows, 3072] float32 feature matrix out.  It supports HTTP/1.1 keep-alive and
three pixel payloads (u8 lossless, f32, f16).  It trusts its LAN; bind to
0.0.0.0 only on a trusted link, optionally add --token SECRET and set the same
value in the caller's HY4_VISION_TOKEN.  The Ubuntu side only needs a base URL
in HY4_VISION_URL (see engine/vision/remote.py).
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 64 << 20
MIN_SIDE, MAX_SIDE = 32, 2048
MAX_PIXELS = MAX_SIDE * MAX_SIDE
PIXELS = {"u8": 1, "f32": 4, "f16": 2}


def make_reader(path):
    if os.path.isfile(path) and path.endswith(".safetensors"):
        from safetensors.torch import load_file
        tensors = load_file(path)
        return tensors.__getitem__
    from .tower import reader
    return reader(path)


def decode_pixels(body, height, width, kind):
    import numpy as np
    if kind == "u8":
        f = np.frombuffer(body, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)
        # Bit-identical to engine.vision.image.preprocess's normalization.
        f *= np.float32(1.0 / 255.0)
        f -= np.float32(0.5)
        f /= np.float32(0.5)
        return f
    dtype = "<f4" if kind == "f32" else "<f2"
    return np.frombuffer(body, dtype=dtype).reshape(height, width, 3).astype(np.float32)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hy4-vision/1"
    timeout = 300  # idle keep-alive connections are reaped after this many seconds

    def log_message(self, fmt, *args):
        pass  # explicit request logs below

    def _reply(self, status, body, headers=None, ctype="application/json"):
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except OSError:
            self.close_connection = True

    def _json(self, status, obj):
        self._reply(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _authorised(self):
        token = self.server.token
        if token and self.headers.get("X-Hy4-Token") != token:
            self._json(403, {"error": "forbidden"})
            return False
        return True

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/health":
            return self._json(404, {"error": "not found"})
        if not self._authorised():
            return
        self._json(200, self.server.info)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/encode":
            return self._json(404, {"error": "not found"})
        if not self._authorised():
            return
        try:
            height = int(self.headers["X-Hy4-Height"])
            width = int(self.headers["X-Hy4-Width"])
            length = int(self.headers.get("Content-Length", "-1"))
        except (KeyError, ValueError):
            return self._json(400, {"error": "missing or invalid dimensions"})
        if (height % 32 or width % 32 or not (MIN_SIDE <= height <= MAX_SIDE)
                or not (MIN_SIDE <= width <= MAX_SIDE) or height * width > MAX_PIXELS):
            return self._json(400, {"error": "unsupported image dimensions"})
        kind = self.headers.get("X-Hy4-Pixels", "f32")
        if kind not in PIXELS:
            return self._json(400, {"error": "unsupported pixel dtype"})
        expect = height * width * 3 * PIXELS[kind]
        if length != expect or length > MAX_BODY:
            return self._json(400, {"error": "unexpected body length"})
        body = self.rfile.read(length)
        if len(body) != expect:
            return self._json(400, {"error": "short body"})
        started = time.perf_counter()
        try:
            import torch
            pixels = torch.from_numpy(decode_pixels(body, height, width, kind))
            with self.server.lock:
                features = self.server.tower.encode(pixels)
            accept = self.headers.get("X-Hy4-Accept-Features", "")
            if self.server.tower.precision == "fp16" and "f16" in [x.strip() for x in accept.split(",")]:
                out_kind, payload = "f16", features.numpy().astype("<f2").tobytes()
            else:
                out_kind, payload = "f32", features.numpy().astype("<f4", copy=False).tobytes()
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except (RuntimeError, ArithmeticError, MemoryError) as exc:
            return self._json(500, {"error": "encode failed: %s" % (exc,)})
        ms = (time.perf_counter() - started) * 1000.0
        rows = int(features.shape[0])
        print("vision %dx%d %s rows=%d %.1f ms" % (height, width, kind, rows, ms), flush=True)
        self._reply(200, payload, {
            "X-Hy4-Rows": str(rows),
            "X-Hy4-Cols": "3072",
            "X-Hy4-Features": out_kind,
            "X-Hy4-Precision": self.server.tower.precision,
            "X-Hy4-Encode-Ms": "%.1f" % ms,
        }, ctype="application/octet-stream")


class VisionServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hy4.1-flash-vit-BF16.safetensors (or INT4 checkout)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                    help="fp32 matches the CPU tower closely; fp16 is ~5x faster on Turing")
    ap.add_argument("--token", default=os.environ.get("HY4_VISION_TOKEN", "") or None)
    ap.add_argument("--warmup", type=int, default=512, help="warm-up image side, 0 to skip")
    args = ap.parse_args()

    import torch
    from .gpu_tower import GpuTower

    load0 = time.perf_counter()
    tower = GpuTower(make_reader(args.model), device=args.device, precision=args.precision)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - load0
    if args.warmup:
        side = int(args.warmup)
        with torch.inference_mode():
            sample = torch.linspace(-1, 1, side * side * 3, dtype=torch.float32).reshape(side, side, 3)
            tower.encode(sample)
        torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    info = {
        "ok": True,
        "device": torch.cuda.get_device_name(0),
        "precision": tower.precision,
        "torch": torch.__version__,
        "vram_used_gib": round((total - free) / 2**30, 2),
        "vram_total_gib": round(total / 2**30, 2),
        "load_s": round(load_s, 2),
    }
    server = VisionServer((args.host, args.port), Handler)
    server.tower = tower
    server.lock = threading.Lock()
    server.token = args.token
    server.info = info
    print("hy4-vision:", json.dumps(info), flush=True)
    print("hy4-vision ready: http://%s:%d" % (args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
