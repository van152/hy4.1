"""Emit a small, verified table of file ranges; never materialize a shard."""
import json
from pathlib import Path
import sys


def emit(root):
    files = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = {}

    def tensor(alias, name, dtype, *shape):
        path = root / files[name]
        if path not in headers:
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n <= 100_000_000:
                    raise ValueError(path)
                headers[path] = 8 + n, json.loads(f.read(n))
        start, h = headers[path]
        t = h[name]
        a, b = t["data_offsets"]
        if (t["dtype"] != dtype or t["shape"] != list(shape)
                or a < 0 or not a < b <= path.stat().st_size - start):
            raise ValueError((name, t))
        print(alias, start + a, b - a, path, sep="\t")

    for proj, rows in (("gate_up", 3072), ("down", 1536)):
        p = f"model.layers.1.mlp.experts.{proj}_proj_"
        tensor(proj, p + "packed", "I32", 512, rows, 192)
        tensor(proj + "_s", p + "scale", "BF16", 512, rows, 12)
    for name, shape in (("fn", (8, 12288)), ("base", (8,)), ("scale", (2,))):
        tensor(name, "model.layers.1.hc_attn_layer.hc_pre.hc_" + name, "F32", *shape)
    for layer, heads in ((1, 32), (2, 64)):
        p = f"model.layers.{layer}.self_attn."
        tensor(f"sink{heads}", p + "learnable_sink_param", "F32", heads)
        tensor(f"kv{heads}", p + "kv_b_proj.weight", "BF16", heads*448, 512)
        for proj, rows, cols in (("q_b_proj", heads*256, 1024),
                                 ("linear_gate", heads*256, 3072),
                                 ("o_proj", 3072, heads*256)):
            key = f"{proj}{heads}"
            tensor(key, p + proj + ".weight", "F8_E4M3", rows, cols)
            tensor(key + "_s", p + proj + ".weight_scale", "BF16", rows//128, cols//128)
    for name, shape in (("intra_group_ape", (4, 128)), ("key_norm.weight", (128,)),
                        ("key_gate_projection.weight", (128, 128)),
                        ("key_value_projection.weight", (128, 128))):
        tensor(name, "model.layers.1.self_attn.compressed_indexer." + name, "F32", *shape)


if __name__ == "__main__":
    emit(Path(sys.argv[1]).resolve())
