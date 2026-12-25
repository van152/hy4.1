"""Logical row-major F32 weights and reference linear layers, no GPU calls."""
import torch
import torch.nn.functional as F


def unpack(packed, scales):
    # Signed I32 storage; masking after the arithmetic shift is intentional.
    nibble = (packed.unsqueeze(-1) >> torch.arange(0, 32, 4, dtype=torch.int32)) & 15
    values = nibble.flatten(-2).float().sub_(8)
    values.unflatten(-1, (-1, 128)).mul_(scales.float().unsqueeze(-1))
    return values


def unblock(data, scales):
    m, k = data.shape
    weight = data.float()
    weight.view(m // 128, 128, k // 128, 128).mul_(scales.float()[:, None, :, None])
    return weight


def round_fp8(x, dims=-1):
    scale = x.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / 448
    return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


class Weights:
    def __init__(self, checkpoint, a8=False):
        self.ckpt = checkpoint
        self.a8 = a8

    def __call__(self, key):
        return self.ckpt.raw(key).float()

    def embed(self, ids, name="model.embed_tokens.weight"):
        return torch.cat([self.ckpt.raw(name, i, 1) for i in ids]).float()

    def norm(self, name, x):
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)) * self(name + ".weight")

    def linear(self, name, x):
        key = name + ".weight"
        if key + "_packed" in self.ckpt.entries:  # draft correction only
            w = unpack(self.ckpt.raw(key + "_packed"), self(key + "_scale"))
            if list(w.shape) != self.ckpt.raw(key + "_shape").tolist():
                raise ValueError(name)
            if self.a8:
                x = round_fp8(x)
        elif key + "_scale" in self.ckpt.entries:
            w = unblock(self.ckpt.raw(key), self(key + "_scale"))
            if self.a8:
                if name.startswith("model.dfly_layers."):
                    x = round_fp8(x, (0, 1))
                else:
                    x = round_fp8(x.unflatten(-1, (-1, 128))).flatten(-2)
        else:
            w = self(key)
        bias = self(name + ".bias") if name + ".bias" in self.ckpt.entries else None
        return F.linear(x, w, bias)

    def expert(self, name, e, x):
        p = self.ckpt.raw(name + "_packed", e, 1)[0]
        s = self.ckpt.raw(name + "_scale", e, 1)[0]
        return F.linear(round_fp8(x) if self.a8 else x, unpack(p, s))

    def logits(self, name, x):
        key = name + ".weight"
        m = self.ckpt.entries[key]["shape"][0]
        if self.a8 and key + "_scale" in self.ckpt.entries:
            x = round_fp8(x.unflatten(-1, (-1, 128))).flatten(-2)
        chunks = []
        for i in range(0, m, 4096):
            n = min(m - i, 4096)
            w = self.ckpt.raw(key, i, n)
            if key + "_scale" in self.ckpt.entries:
                w = unblock(w, self.ckpt.raw(key + "_scale", i // 128, n // 128))
            chunks.append(F.linear(x, w.float()))
        return torch.cat(chunks, dim=-1)
