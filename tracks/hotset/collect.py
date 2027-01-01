"""CPU only: stream the audited checkpoint once for many independent text requests."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oracle"))
from checkpoint import Checkpoint, DEFAULT_MODEL, digest
from run import memory_guard
import text
from weights import Weights, unblock


class LayerWeights(Weights):
    """Cache only the current layer's shared widened matrices across requests."""
    @lru_cache(maxsize=None)
    def matrix(self, key):
        if key + "_scale" in self.ckpt.entries:
            return unblock(self.ckpt.raw(key), self(key + "_scale"))
        return self(key)

    def linear(self, name, x):
        bias = name + ".bias"
        return F.linear(x, self.matrix(name + ".weight"),
                        self(bias) if bias in self.ckpt.entries else None)


def encode(root, corpus):
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if not hasattr(tok, "encode"):
        tok = tok.compile()

    def bpe(s):
        enc = tok.encode(s, add_special_tokens=False)
        return list(getattr(enc, "ids", enc))

    rows, labels, train = [], [], []
    for label, splits in json.loads(corpus.read_bytes()).items():
        for split in ("train", "test"):
            for prompt in splits[split]:
                if isinstance(prompt, str):
                    ids = bpe(prompt)
                else:
                    # Fixed historical corpus: completed assistant turns have
                    # no recorded reasoning. These are not generation prompts.
                    ids = []
                    for i, part in enumerate(prompt):
                        ids.extend([120000, *bpe(("user", "assistant")[i % 2]), 120001])
                        if i % 2:
                            ids.extend([120029, 120030])
                        ids.extend([*bpe(part), 120025])
                if (not 8 <= len(ids) <= 256 or min(ids) < 0 or max(ids) >= 120832
                        or set(ids) & {120002, 120120, 120124}):
                    raise ValueError((label, split, len(ids)))
                rows.append(torch.tensor(ids))
                labels.append(label)
                train.append(split == "train")
    if len({tuple(r.tolist()) for r in rows}) != len(rows):
        raise ValueError("repeated request")
    return rows, np.array(labels), np.array(train)


def forward(w, i, streams, rows, contexts=None):
    # Same cut as oracle.text.layer: never pack attention, positions or n-grams.
    # Merge only after attention, for the row-independent FFN. This lets L0
    # unpack each expert once instead of once per prompt.
    name = f"model.layers.{i}."
    parts, posts, xs = [], [], []
    for s, ids in zip(streams, rows, strict=True):
        if i + 1 in w.ckpt.config["text_config"]["engram_layer_ids"]:
            s = text.engram(w, name + "engram_layer.", i + 1, s, ids, {})
        a, post = text.hyper(w, name + "hc_attn_layer.hc_pre.hc_", s, {}, "hc_attn")
        attn = {}
        y = text.attention(w, name + "self_attn.", w.norm(name + "input_layernorm", a), attn)
        if contexts is not None and i in w.ckpt.config["dfly_target_kv_layers"]:
            contexts[len(parts)][i] = attn["kv_cache"]
        del attn
        s = s + post * y[:, None]
        a, post = text.hyper(w, name + "hc_mlp_layer.hc_pre.hc_", s, {}, "hc_mlp")
        parts.append(s)
        posts.append(post)
        xs.append(w.norm(name + "post_attention_layernorm", a))
    x, trace = torch.cat(xs), {}
    if i:
        y = text.moe(w, name + "mlp.", x, trace)
        for k in ("expert_gate_up", "expert_out", "routed", "shared", "router"):
            del trace[k]
    else:
        y = w.norm(name + "mlp.post_fc2_norm", text.dense(w, name + "mlp.", x))
    w.matrix.cache_clear()
    blocks = y.split([len(r) for r in rows])
    return [s + post * b[:, None] for s, post, b in zip(parts, posts, blocks)], trace


def write_ranges(ckpt, layer, out):
    with (out / f"{layer}.tsv").open("w") as f:
        for proj in ("gate_up", "down"):
            for kind in ("packed", "scale"):
                key = f"model.layers.{layer}.mlp.experts.{proj}_proj_{kind}"
                t = ckpt.entries[key]
                print(t["offset"], ckpt.root.resolve() / t["file"], sep="\t", file=f)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("requests.json"))
    p.add_argument("--out", type=Path, default=Path("build"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--check", action="store_true", help="compare a single prompt with L0, no export")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()
    ckpt = Checkpoint(args.model)
    w = LayerWeights(ckpt)
    if args.check:
        rows = [torch.tensor([802, 8778, 299, 12749, 341])]
    else:
        rows, labels, train = encode(args.model, args.corpus)
        args.out.mkdir(parents=True, exist_ok=True)
        lengths = np.array(list(map(len, rows)))
        test = torch.from_numpy(np.repeat(~train, lengths))
        print("requests, tokens, held-out tokens:", len(rows), lengths.sum(), test.sum().item(), flush=True)
    streams = [w.embed(r.tolist())[:, None].expand(-1, 4, -1).contiguous() for r in rows]
    if args.check:
        ref, original = streams[0].clone(), Weights(ckpt)
    routes = []
    for i in range(42):
        memory_guard()
        streams, trace = forward(w, i, streams, rows)
        if not all(torch.isfinite(s).all() for s in streams):
            raise ArithmeticError(i)
        if args.check:
            gold = {}
            ref = text.layer(original, i, ref, rows[0], gold)
            torch.testing.assert_close(ref, streams[0], rtol=0, atol=0)
            if i:
                for key in ("route_ids", "latent", "route_weights", "merged"):
                    torch.testing.assert_close(trace[key], gold[key], rtol=0, atol=0)
        elif i:
            routes.append(trace["route_ids"].numpy().astype(np.uint16))
            replay = torch.cat([trace[k][test] for k in ("latent", "route_weights", "merged")], 1)
            if not torch.isfinite(replay).all():
                raise ArithmeticError(i)
            replay.numpy().tofile(args.out / f"{i}.f32")
            write_ranges(ckpt, i, args.out)
        print(i, round(time.monotonic() - start, 2), "s",
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "KiB", flush=True)
    if args.check:
        print("exact L0 streams: 42/42; routes, latents, gains and merges: 41/41")
    else:
        ids = np.stack(routes, axis=1)
        meta = dict(ckpt.summary, corpus_sha256=digest(args.corpus.read_bytes()), threads=args.threads,
                    torch=str(torch.__version__), numpy=np.__version__, route_sha256=digest(ids.tobytes()))
        np.savez_compressed(args.out / "trace.npz", routes=ids, lengths=lengths, labels=labels,
                            train=train, metadata=json.dumps(meta))
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
