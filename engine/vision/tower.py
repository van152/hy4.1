"""SigLIP2, single image, CPU only. No model cache, graph or device arena."""

from pathlib import Path

import torch
import torch.nn.functional as F

from .image import patchify

DIM, HEADS, HEAD_DIM = 1152, 16, 72
MLP, MERGE, OUT = 4304, 4608, 3072
TILE, KEY_TILE = 256, 1024


def reader(model):
    """Use the audited L0 shard reader or an explicitly extracted vit.* safetensors."""
    path = Path(model)
    if path.is_dir():
        from oracle.checkpoint import Checkpoint

        return Checkpoint(path).raw

    from safetensors import safe_open

    # Close each mapping after widening its tensor, not after touching all 890 MiB.
    def read(key):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    return read


def attention(q, k, v):
    """[heads,N,72] -> [N,1152]. Small images keep L0's exact operation order."""
    n = q.shape[1]
    if n <= TILE:
        scores = (q @ k.transpose(-1, -2)) * HEAD_DIM**-0.5
        probs = (scores - scores.amax(-1, True)).softmax(-1)
        return (probs @ v).transpose(0, 1).flatten(1)

    # Online row maxima and rescaled denominators: at most 16*256*1024 scores.
    output = q.new_empty((n, HEADS, HEAD_DIM))
    for start in range(0, n, TILE):
        query = q[:, start : start + TILE]
        peak = query.new_full((*query.shape[:2], 1), -torch.inf)
        mass = torch.zeros_like(peak)
        acc = torch.zeros_like(query)
        for offset in range(0, n, KEY_TILE):
            sl = slice(offset, offset + KEY_TILE)
            p = (query @ k[:, sl].transpose(-1, -2)).mul_(HEAD_DIM**-0.5)
            new_peak = torch.maximum(peak, p.amax(-1, True))
            factor = (peak - new_peak).exp_()
            p.sub_(new_peak).exp_()
            mass.mul_(factor).add_(p.sum(-1, True))
            acc.mul_(factor).baddbmm_(p, v[:, sl])
            peak = new_peak
            del p
        output[start : start + TILE].copy_(acc.div_(mass).transpose(0, 1))
    return output.flatten(1)


class Tower:
    def __init__(self, read):
        self.read = read

    def _weight(self, name, *shape):
        raw = self.read("vit." + name)
        if raw.device.type != "cpu" or raw.dtype != torch.bfloat16 or tuple(raw.shape) != shape:
            raise ValueError("unexpected BF16 tensor: " + name)
        return raw.float()

    def _affine(self, name, *shape):
        return self._weight(name + ".weight", *shape), self._weight(name + ".bias", shape[0])

    def _embed(self, patches, h, w):
        x = F.conv2d(
            patches, *self._affine("embeddings.patch_embedding", DIM, 3, 16, 16), stride=16
        ).flatten(1)
        table = self._weight("embeddings.position_embedding.weight", 16385, DIM)
        grid = table[1:].T.reshape(1, DIM, 128, 128)
        pos = F.interpolate(
            grid, scale_factor=((h + 0.1) / 128, (w + 0.1) / 128), mode="bilinear", align_corners=False
        )
        return x + pos.flatten(2)[0].T

    def _mha(self, prefix, x):
        a = F.layer_norm(x, (DIM,), *self._affine(prefix + "input_layernorm", DIM), eps=1e-5)
        prefix += "self_attn."
        q, k, v = (
            F.linear(a, *self._affine(prefix + part + "_proj", DIM, DIM))
            .view(-1, HEADS, HEAD_DIM)
            .transpose(0, 1)
            for part in "qkv"
        )
        del a
        y = attention(q, k, v)
        del q, k, v
        return x + F.linear(y, *self._affine(prefix + "o_proj", DIM, DIM))

    def _mlp(self, prefix, x):
        norm = self._affine(prefix + "post_attention_layernorm", DIM)
        up = self._affine(prefix + "mlp.dense_h_to_4h", MLP, DIM)
        down = self._affine(prefix + "mlp.dense_4h_to_h", DIM, MLP)
        for rows in x.split(TILE):
            a = F.layer_norm(rows, (DIM,), *norm, eps=1e-5)
            rows.add_(F.linear(F.gelu(F.linear(a, *up)), *down))
        return x

    def _project(self, x, h, w):
        scale = self._weight("perceive.norm.weight", DIM)
        for rows in x.split(TILE):
            rows.mul_(torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-5)).mul_(scale)
        grid = x.reshape(1, h, w, DIM).permute(0, 3, 1, 2)
        merged = F.conv2d(grid, *self._affine("perceive.proj.0", MERGE, DIM, 2, 2), stride=2)
        out = F.conv2d(F.gelu(merged), *self._affine("perceive.proj.2", OUT, MERGE, 1, 1))
        newline = self._weight("perceive.image_newline", OUT).view(1, OUT, 1, 1)
        return torch.cat((out, newline.expand(1, -1, h // 2, 1)), -1).flatten(2)[0].T.contiguous()

    @torch.inference_mode()
    @torch.autocast("cpu", enabled=False)
    def encode(self, pixels, *, trace=None, cancelled=None):
        plan, patches = patchify(pixels)
        _, h, w = plan.grid_thw
        if trace is not None and h * w > 1024:
            raise ValueError("diagnostic trace limited to 1024 patches")
        x = self._embed(patches, h, w)
        if trace is not None:
            trace.update(vision_patches=patches, vision_embed=x)
        del patches
        for i in range(27):
            if cancelled and cancelled():
                raise InterruptedError("vision cancelled")
            prefix = f"layers.{i}."
            x = self._mlp(prefix, self._mha(prefix, x))
            if trace is not None and i in (0, 26):
                trace[f"V{i}.streams"] = x.clone()
        features = self._project(x, h, w)
        if features.shape != (plan.rows, OUT) or not torch.isfinite(features).all():
            raise ArithmeticError("invalid vision output")
        if trace is not None:
            trace["image_features"] = features
        return features
