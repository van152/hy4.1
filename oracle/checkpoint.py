"""Read only the 132 headers, then seek directly to requested contiguous rows."""
import argparse
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

DEFAULT_MODEL = Path("/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4")
WIDTH = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "I32": 4, "I64": 8}
CONFIG_SHA = "2b8f40a51f6e9aae56e5671d1d53a2728609e44a147ab1ed74e885b19b8af001"


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        config = (self.root / "config.json").read_bytes()
        if digest(config) != CONFIG_SHA:
            raise ValueError("Not the audited Hy4.1-flash-INT4 config.json")
        self.config = json.loads(config)
        index = (self.root / "model.safetensors.index.json").read_bytes()
        idx = json.loads(index)
        names = idx["weight_map"]
        files = sorted(set(names.values()))
        if len(files) != 132 or len(names) != 2213:
            raise ValueError("Unexpected shard/tensor count")
        self.entries = {}
        self.bytes_read = 0
        sizes = Counter()
        for file in files:
            path = self.root / file
            if file != path.name or path.suffix != ".safetensors":
                raise ValueError(file)
            with path.open("rb") as f:
                length, = struct.unpack("<Q", f.read(8))
                if length > 16 << 20:
                    raise ValueError(f"Excessive header in {file}")
                header = json.loads(f.read(length))
            header.pop("__metadata__", None)
            pos = 0
            for key, item in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                dtype, shape = item["dtype"], item["shape"]
                start, end = item["data_offsets"]
                size = WIDTH[dtype] * math.prod(shape)
                if names.get(key) != file or key in self.entries or start != pos or end - start != size:
                    raise ValueError(f"Index, shape or offset mismatch: {file}:{key}")
                self.entries[key] = dict(file=file, offset=8 + length + start, dtype=dtype, shape=shape)
                sizes[dtype] += size
                pos = end
            if path.stat().st_size != 8 + length + pos:
                raise ValueError(f"Bad length: {file}")
        if names.keys() != self.entries.keys() or sum(sizes.values()) != idx["metadata"]["total_size"]:
            raise ValueError("Incomplete or mismatched index")
        self.summary = dict(shards=len(files), tensors=len(names), payload_bytes=sum(sizes.values()),
                            bytes_by_dtype=dict(sizes), config_sha256=digest(config),
                            index_sha256=digest(index), tokenizer_sha256=digest((self.root / "tokenizer.json").read_bytes()),
                            manifest_sha256=digest(json.dumps(self.entries, sort_keys=True).encode()))
        if self.summary["manifest_sha256"] != "f1ffc9187e94e3639f0a00ab6ef78b780dbab1233fcdfc6306925f46a0ea6b31":
            raise ValueError("Shard layout changed; compare headers against the audited INT4 export")

    def raw(self, key, start=0, count=None):
        """Select on axis 0 only; keep the axis. No file-wide mmap or readahead of tables."""
        import torch
        if sys.byteorder != "little":
            raise RuntimeError("Requires little endian CPU")
        item = self.entries[key]
        rows, *rest = item["shape"]
        count = rows - start if count is None else count
        stride = WIDTH[item["dtype"]] * math.prod(rest)
        if start < 0 or count <= 0 or start + count > rows or count * stride > 128 << 20:
            raise ValueError(f"Illegal or oversized slice: {key}[{start}:{start+count}]")
        data = bytearray(count * stride)
        with (self.root / item["file"]).open("rb", buffering=0) as f:
            f.seek(item["offset"] + start * stride)
            if f.readinto(data) != len(data):
                raise EOFError(key)
        self.bytes_read += len(data)
        dtype = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16,
                 "F32": torch.float32, "I32": torch.int32, "I64": torch.int64}[item["dtype"]]
        return torch.frombuffer(data, dtype=dtype).view(count, *rest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, help="Export absolute byte offsets within each shard")
    args = parser.parse_args()
    ckpt = Checkpoint(args.model)
    print(json.dumps(ckpt.summary, indent=2))
    if args.manifest:
        args.manifest.write_text(json.dumps(ckpt.entries, sort_keys=True, indent=2) + "\n")
