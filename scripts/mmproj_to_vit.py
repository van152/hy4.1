#!/usr/bin/env python3
"""Convert Hy4.1-flash mmproj BF16 GGUF (llama.cpp clip names) to vit.* BF16 safetensors.

The mmproj produced by the GGUF toolchain renames the checkpoint's ``vit.*``
tensors to llama.cpp clip names.  Every value is stored losslessly: BF16
tensors keep their 16-bit payload, F32 tensors are BF16 values widened by the
converter (round-to-nearest-even brings them back bit-exactly), and
``v.position_embd.weight`` holds checkpoint rows 1..16384 so a zero row is
prepended to restore the original [16385, 1152] table expected by
``engine/vision/tower.py``.

Requires numpy and gguf.  On oak, gguf is available from the offline uv cache:

  cd /run/media/oak/10C65D94C65D7B44/hy4flashinfar
  uv run --offline --no-project --with numpy --with gguf python scripts/mmproj_to_vit.py \
      --mmproj /mnt/z/llmmodel/hy4.1/mmproj-Hy4.1-flash-BF16.gguf \
      --out /mnt/z/llmmodel/hy4.1/Hy4.1-flash-vit-BF16.safetensors
"""
import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np

DIM, LAYERS = 1152, 27
PARTS = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "ffn_up": "mlp.dense_h_to_4h",
    "ffn_down": "mlp.dense_4h_to_h",
    "ln1": "input_layernorm",
    "ln2": "post_attention_layernorm",
}
FIXED = {
    "v.patch_embd.weight": "vit.embeddings.patch_embedding.weight",
    "v.patch_embd.bias": "vit.embeddings.patch_embedding.bias",
    "v.position_embd.weight": "vit.embeddings.position_embedding.weight",
    "v.image_newline": "vit.perceive.image_newline",
    "mm.pre_norm.weight": "vit.perceive.norm.weight",
    "mm.0.weight": "vit.perceive.proj.0.weight",
    "mm.0.bias": "vit.perceive.proj.0.bias",
    "mm.2.weight": "vit.perceive.proj.2.weight",
    "mm.2.bias": "vit.perceive.proj.2.bias",
}
EXPECTED = 441


def map_name(name):
    if name in FIXED:
        return FIXED[name]
    m = re.fullmatch(r"v\.blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_out|ffn_up|ffn_down|ln1|ln2)\.(weight|bias)", name)
    if not m:
        raise ValueError("unexpected mmproj tensor: " + name)
    layer, part, kind = m.groups()
    if not 0 <= int(layer) < LAYERS:
        raise ValueError("layer out of range: " + name)
    return "vit.layers.%s.%s.%s" % (layer, PARTS[part], kind)


def bf16_parts(tensor):
    """Return (torch_order_shape, raw little-endian BF16 bytes) for one gguf tensor."""
    data = tensor.data
    kind = tensor.tensor_type.name
    if kind == "BF16":
        if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] % 2:
            raise ValueError("unexpected BF16 view %s %s" % (data.dtype, data.shape))
        return [int(data.shape[0]), int(data.shape[1] // 2)], np.ascontiguousarray(data).tobytes()
    if kind == "F32":
        f = np.ascontiguousarray(data, dtype="<f4")
        u = f.view("<u4")
        # round-to-nearest-even to BF16: exact inverse of an F32 widening.
        raw = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")).tobytes()
        return [int(x) for x in f.shape], raw
    raise ValueError("unsupported mmproj tensor type %s" % kind)


def write_safetensors(path, entries):
    """entries: list of (name, dtype, shape, raw bytes).  Header padded to 8 bytes."""
    header, offset, chunks = {}, 0, []
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        chunks.append(raw)
    blob = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for chunk in chunks:
            f.write(chunk)
    tmp.replace(path)


def convert(mmproj, out):
    from gguf import GGUFReader

    reader = GGUFReader(str(mmproj))
    entries = {}
    for tensor in reader.tensors:
        key = map_name(tensor.name)
        if key in entries:
            raise ValueError("duplicate target " + key)
        shape, raw = bf16_parts(tensor)
        if tensor.name == "v.position_embd.weight":
            if shape != [16384, DIM]:
                raise ValueError("unexpected position table shape: %s" % (shape,))
            raw = b"\x00" * (2 * DIM) + raw
            shape = [16385, DIM]
        n = 1
        for x in shape:
            n *= x
        if len(raw) != 2 * n:
            raise ValueError("byte count mismatch for %s: %d vs %d" % (tensor.name, len(raw), 2 * n))
        entries[key] = ("BF16", shape, raw)
    if len(entries) != EXPECTED:
        raise ValueError("expected %d tensors, got %d" % (EXPECTED, len(entries)))
    # Structural sanity: every layer complete, expected text dims.
    for i in range(LAYERS):
        for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.dense_h_to_4h", "mlp.dense_4h_to_h", "input_layernorm", "post_attention_layernorm"):
            for kind in ("weight", "bias"):
                key = "vit.layers.%d.%s.%s" % (i, part, kind)
                if key not in entries:
                    raise ValueError("missing " + key)
    if entries["vit.embeddings.position_embedding.weight"][1] != [16385, DIM]:
        raise ValueError("position table shape mismatch")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_safetensors(out, [(k,) + entries[k] for k in sorted(entries)])
    print("wrote %s: %d tensors, %d bytes" % (out, len(entries), sum(len(v[2]) for v in entries.values())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mmproj", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    convert(args.mmproj, args.out)


if __name__ == "__main__":
    main()
