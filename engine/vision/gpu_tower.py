"""SigLIP2 vision tower on a CUDA device, matching engine.vision.tower.Tower.

The CPU tower keeps every matrix in FP32 in a tiled online-softmax form.  This
module keeps the same graph and data contract but executes it on a CUDA GPU:

* ``fp16``: weights and GEMM/attention operands are FP16, accumulation and the
  residual stream stay FP32.  This is the fast path for GPUs without BF16
  tensor cores (Turing / RTX 2060 uses FP16 tensor cores; BF16 there falls back
  to a slow FP32 emulation).
* ``fp32``: every tensor is FP32.  Attention uses SDPA's exact FP32 math
  kernel (query blocks of 1024 for N > 1024 so the score matrix stays bounded:
  an N=16384 image would need 16 GiB materialised at once).  On CUDA OOM it
  falls back to the CPU tower's tiled online-softmax kernel.

Only the final ``image_features`` [rows, 3072] FP32 CPU tensor is returned,
exactly like ``Tower.encode``; trace fixtures are not supported.
"""
import torch
import torch.nn.functional as F

from .image import Plan
from .tower import DIM, HEAD_DIM, HEADS, MERGE, MLP, OUT, attention as tiled_attention

LAYERS = 27
MATH_ATTN_CHUNK = 1024  # fp32 SDPA math query block; 16*1024*16384*4B = 1 GiB max score


class GpuTower:
    def __init__(self, read, device="cuda", precision="fp16"):
        if precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        self.precision = precision
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.read = read
        self._load()

    # -- weight loading -------------------------------------------------
    def _raw(self, name, *shape):
        raw = self.read("vit." + name)
        if raw.dtype != torch.bfloat16 or tuple(raw.shape) != shape:
            raise ValueError("unexpected BF16 tensor: %s %s %s" % (name, raw.dtype, tuple(raw.shape)))
        return raw

    def _w(self, name, *shape):
        return self._raw(name, *shape).to(device=self.device, dtype=self.dtype)

    def _f(self, name, *shape):
        return self._raw(name, *shape).float().to(device=self.device)

    def _load(self):
        self.patch_weight = self._w("embeddings.patch_embedding.weight", DIM, 3, 16, 16)
        self.patch_bias = self._f("embeddings.patch_embedding.bias", DIM)
        self.pos_table = self._f("embeddings.position_embedding.weight", 16385, DIM)
        self.layers = []
        for i in range(LAYERS):
            p = "layers.%d." % i
            layer = {
                "ln1_w": self._f(p + "input_layernorm.weight", DIM),
                "ln1_b": self._f(p + "input_layernorm.bias", DIM),
                "ln2_w": self._f(p + "post_attention_layernorm.weight", DIM),
                "ln2_b": self._f(p + "post_attention_layernorm.bias", DIM),
                "up_w": self._w(p + "mlp.dense_h_to_4h.weight", MLP, DIM),
                "up_b": self._f(p + "mlp.dense_h_to_4h.bias", MLP),
                "down_w": self._w(p + "mlp.dense_4h_to_h.weight", DIM, MLP),
                "down_b": self._f(p + "mlp.dense_4h_to_h.bias", DIM),
            }
            for part, short in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "o")):
                if part == "o":
                    base = "self_attn.o_proj"
                else:
                    base = "self_attn.%s_proj" % part
                layer[short + "_w"] = self._w(p + base + ".weight", DIM, DIM)
                layer[short + "_b"] = self._f(p + base + ".bias", DIM)
            self.layers.append(layer)
        self.norm_w = self._f("perceive.norm.weight", DIM)
        self.conv0_w = self._w("perceive.proj.0.weight", MERGE, DIM, 2, 2)
        self.conv0_b = self._f("perceive.proj.0.bias", MERGE)
        self.conv2_w = self._w("perceive.proj.2.weight", OUT, MERGE, 1, 1)
        self.conv2_b = self._f("perceive.proj.2.bias", OUT)
        self.newline = self._f("perceive.image_newline", OUT)

    # -- math -----------------------------------------------------------
    def _linear(self, x, w, b):
        # FP32 accumulation inside the GEMM; bias and residual stay FP32.
        return F.linear(x.to(self.dtype), w).float() + b

    def _attention(self, q, k, v):
        n = q.shape[0]
        if self.precision == "fp32":
            try:
                qh = q.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                kh = k.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                vh = v.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                if n <= MATH_ATTN_CHUNK:
                    out = F.scaled_dot_product_attention(qh, kh, vh)
                else:
                    out = torch.empty((1, HEADS, n, HEAD_DIM), device=q.device, dtype=q.dtype)
                    for start in range(0, n, MATH_ATTN_CHUNK):
                        end = min(start + MATH_ATTN_CHUNK, n)
                        out[:, :, start:end] = F.scaled_dot_product_attention(
                            qh[:, :, start:end], kh, vh)
                return out.float().transpose(1, 2).reshape(n, HEADS * HEAD_DIM)
            except torch.OutOfMemoryError:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            qh = q.view(n, HEADS, HEAD_DIM).transpose(0, 1).contiguous()
            kh = k.view(n, HEADS, HEAD_DIM).transpose(0, 1).contiguous()
            vh = v.view(n, HEADS, HEAD_DIM).transpose(0, 1).contiguous()
            return tiled_attention(qh, kh, vh)
        qh = q.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).to(self.dtype).contiguous()
        kh = k.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).to(self.dtype).contiguous()
        vh = v.view(1, n, HEADS, HEAD_DIM).transpose(1, 2).to(self.dtype).contiguous()
        out = F.scaled_dot_product_attention(qh, kh, vh)
        return out.float().transpose(1, 2).reshape(n, HEADS * HEAD_DIM)

    def _mha(self, layer, x):
        a = F.layer_norm(x, (DIM,), layer["ln1_w"], layer["ln1_b"], 1e-5)
        q = self._linear(a, layer["q_w"], layer["q_b"])
        k = self._linear(a, layer["k_w"], layer["k_b"])
        v = self._linear(a, layer["v_w"], layer["v_b"])
        y = self._attention(q, k, v)
        return x + self._linear(y, layer["o_w"], layer["o_b"])

    def _mlp(self, layer, x):
        a = F.layer_norm(x, (DIM,), layer["ln2_w"], layer["ln2_b"], 1e-5)
        h = F.gelu(self._linear(a, layer["up_w"], layer["up_b"]))
        return x + self._linear(h, layer["down_w"], layer["down_b"])

    def _project(self, x, h, w):
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.norm_w
        grid = x.reshape(1, h, w, DIM).permute(0, 3, 1, 2)
        merged = F.conv2d(grid.to(self.dtype), self.conv0_w, stride=2).float() + self.conv0_b.view(1, MERGE, 1, 1)
        out = F.conv2d(F.gelu(merged).to(self.dtype), self.conv2_w).float() + self.conv2_b.view(1, OUT, 1, 1)
        newline = self.newline.view(1, OUT, 1, 1).expand(1, OUT, h // 2, 1)
        return torch.cat((out, newline), -1).flatten(2)[0].T.contiguous()

    @torch.inference_mode()
    def encode(self, pixels, *, trace=None, cancelled=None):
        if trace is not None:
            raise ValueError("GPU tower does not support trace")
        if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != torch.float32:
            raise ValueError("expected one normalized float32 HWC RGB image")
        plan = Plan(*pixels.shape[:2])
        _, h, w = plan.grid_thw
        x = pixels.to(device=self.device, dtype=torch.float32)
        low, high = torch.aminmax(x)
        if not (-1 <= low.item() and high.item() <= 1):
            raise ValueError("pixels must be finite in [-1,1]")
        patches = x.reshape(h, 16, w, 16, 3).permute(0, 2, 4, 1, 3).reshape(-1, 3, 16, 16)
        emb = F.conv2d(patches.to(self.dtype), self.patch_weight).flatten(1).float() + self.patch_bias
        grid = self.pos_table[1:].T.reshape(1, DIM, 128, 128)
        pos = F.interpolate(
            grid, scale_factor=((h + 0.1) / 128, (w + 0.1) / 128), mode="bilinear", align_corners=False
        )
        x = emb + pos.flatten(2)[0].T
        for layer in self.layers:
            if cancelled and cancelled():
                raise InterruptedError("vision cancelled")
            x = self._mlp(layer, self._mha(layer, x))
        features = self._project(x, h, w)
        if features.shape != (plan.rows, OUT) or not torch.isfinite(features).all():
            raise ArithmeticError("invalid vision output")
        return features.to("cpu", torch.float32).contiguous()

    def vram_bytes(self):
        if self.device.type != "cuda":
            return 0
        return int(torch.cuda.memory_allocated(self.device))
