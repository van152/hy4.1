"""CPU cross-check for run_l3.sh engram and dfly dumps; no torch or HIP."""
import json
import mmap
import os
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
cfg = json.loads((root / "config.json").read_text())
text = cfg["text_config"]
headers = {}


def tensor(name, start=0, count=None):
    """Read a contiguous subset, never page-cache the embedding tables."""
    path = root / index[name]
    if path not in headers:
        with path.open("rb", buffering=0) as f:
            n = int.from_bytes(f.read(8), "little")
            headers[path] = n + 8, json.loads(f.read(n))
    base, fields = headers[path]
    meta = fields[name]
    shape = meta["shape"]
    count = shape[0] if count is None else count
    assert start >= 0 and start + count <= shape[0]
    lo, hi = meta["data_offsets"]
    row = (hi-lo)//shape[0]
    offset = base + lo + start*row
    size = count*row
    skip = offset % 4096
    span = (size+skip+4095)//4096*4096
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, span) as buf:
            nread = os.preadv(fd, [buf], offset-skip)
            if nread < size+skip:
                raise IOError(f"short read: {name}")
            dt = {"BF16": "<u2", "I32": "<i4", "F8_E4M3": "u1"}[meta["dtype"]]
            a = np.frombuffer(buf, dt, size//np.dtype(dt).itemsize, skip).copy()
    finally:
        os.close(fd)
    a = a.reshape(count, *shape[1:])
    return unpack(a) if meta["dtype"] == "BF16" else a


def unpack(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def bf(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) & 0xffff0000).view(np.float32)


def norm(x, gamma, eps=1e-5):
    return bf(x * (1 / np.sqrt((x*x).mean(-1, keepdims=True) + eps)) * gamma)


def sample(i):
    return (((i*1664525+1013904223) >> 24) % 256 - 128).astype(np.float32)/128


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def tree(x):
    # XOR shuffles 16,8,4,2,1. The last dimension is a power of two.
    while x.shape[-1] > 1:
        half = x.shape[-1]//2
        x = x[..., :half]+x[..., half:]
    return x


def wave_dot(x, w):
    # BF16 x BF16 products are exact in FP32. Reproduce the kernel's
    # strided accumulation, then the lane reduction. Bound temporary space.
    result = []
    for tile in np.split(w, 24):
        products = x[:, None, :]*tile
        lanes = products.reshape(len(x), len(tile), -1, 32)
        result.append(tree(np.add.accumulate(lanes, axis=2)[:, :, -1]))
    return np.concatenate(result, 1)[:, :, 0]


def engram(replay):
    def total(x):
        if not replay:
            return x.sum(-1, keepdims=True)
        if x.shape[-1] == 96:
            x = np.pad(x, ((0, 0), (0, 32)))
        lanes = np.add.accumulate(x.reshape(len(x), -1, 256 if x.shape[-1] > 128 else 128), 1)
        return tree(tree(lanes[:, -1].reshape(len(x), -1, 32))[:, :, 0])

    def inv(x, eps):
        return 1/np.sqrt(total(x*x)/x.shape[-1]+eps)

    def rms(x, gamma, eps):
        return bf(x*inv(x, eps)*gamma)

    pad = text["engram_pad_id"]
    ids = [120000, pad, 120120, 120124, 17, 61, 345, 60]
    x = sample(np.arange(8*4*3072)*729).reshape(8, 4, -1)
    for layer in text["engram_layer_ids"]:
        p = f"model.layers.{layer-1}.engram_layer."
        lookup = tensor(p+"lookup_table")
        bound = (2**63-1)//(1+int(lookup.max()))//2
        rng = np.random.default_rng(text["engram_seed"] + 10007*layer)
        mult = 2*rng.integers(0, bound, size=3, dtype=np.int64)+1
        primes = np.array(text["engram_layer_head_vocab_sizes"][str(layer)])
        gammas = np.stack([tensor(p+f"lookup_per_head_norms.{i}.weight") for i in range(16)])
        actual = unpack(np.fromfile(f"build/rows-{layer-1}.bin", "<u2")).reshape(8, 16, 96)
        features = []
        for i in range(8):
            seq = [pad, pad]+ids[:i+1]
            mix = np.bitwise_xor.accumulate(lookup[seq[-1:-4:-1]]*mult)
            rows = (mix[1:, None] % primes).flatten()+np.cumsum(primes)-primes.flatten()
            raw = np.concatenate([tensor(p+"multi_head_embedding.embedding.weight", int(r), 1)
                                  for r in rows])
            if i not in (1, 2, 3):
                assert np.array_equal(raw, actual[i]), f"wrong row IDs at {layer-1}:{i}"
            else:
                assert not actual[i].any()
            features.append(rms(raw, gammas, 2.**-23).flatten())
        e = np.stack(features)

        def proj(key):
            w = tensor(p+key+".weight")
            return bf((wave_dot(e, w) if replay else e @ w.T) + tensor(p+key+".bias"))

        v = proj("value_proj")
        signal = tensor(p+"unified_pre_gamma")*v*inv(v, 2.**-23)
        y = x.copy()
        for c in range(4):
            key = rms(proj(f"key_projs.{c}"), tensor(p+f"norm_key.{c}.weight"), 2.**-7)
            q = rms(x[:, c], tensor(p+f"norm_query.{c}.weight"), 2.**-7)
            s = bf(bf(total(bf(q*key))) * 3072**-0.5)
            gate = bf(sigmoid(np.sign(s)*bf(np.sqrt(bf(np.maximum(abs(s), 1e-6))))))
            delta = bf((gate+tensor(p+f"unified_per_hc_scales.{c}"))*signal)
            delta[1:4] = 0
            y[:, c] = bf(x[:, c]+delta)
        got = unpack(np.fromfile(f"build/engram-{layer-1}.bin", "<u2")).reshape(y.shape)
        assert np.array_equal(got[1:4], x[1:4])
        live = [0, 4, 5, 6, 7]
        delta = y[live]-x[live]
        err = got[live]-y[live]
        rel = np.linalg.norm(err)/np.linalg.norm(delta)
        print("Engram", "wave" if replay else "blas", layer-1, "mismatch", np.count_nonzero(err), "/", err.size,
              "max_abs", abs(err).max(), "relative_to_delta", rel, flush=True)
        assert rel < .001
        if replay:
            assert np.array_equal(got.view(np.uint32), y.view(np.uint32))


# Software E4M3FN table, including subnormals.
codes = np.arange(256)
exp = (codes >> 3) & 15
mantissa = codes & 7
lut = np.where(exp, (1+mantissa/8)*np.exp2(exp-7), mantissa/512)
lut = np.where(codes >= 128, -lut, lut).astype(np.float32)
lut[[127, 255]] = np.nan


def qdq(x, size):
    blocks = x.reshape(-1, size)
    scale = np.maximum(abs(blocks).max(1, keepdims=True)/448, np.finfo(np.float32).tiny)
    v = np.clip(blocks/scale, -448, 448)
    step = np.exp2(np.maximum(np.frexp(v)[1]-4, -9)).astype(np.float32)
    return (np.rint(v/step)*step*scale).reshape(x.shape)


def rotate(x, n):
    freq = 1 / (1.e7 ** (np.arange(32, dtype=np.float32)/32))
    angle = np.arange(n, n+7, dtype=np.float32)[:, None, None]*freq
    pair = x[..., -64:].reshape(7, -1, 32, 2)
    a, b = pair[..., 0], pair[..., 1]
    y = np.stack([a*np.cos(angle)-b*np.sin(angle), a*np.sin(angle)+b*np.cos(angle)], -1)
    x[..., -64:] = bf(y.reshape(x[..., -64:].shape))


def draft(mode, n=64):
    p = "model.dfly_layers."
    a8 = mode == "A8"
    if n != 64:
        mode += f"-{n}"

    def dense(name, x):
        return bf(x @ tensor(p+name+".weight").T)

    def normed(name, x):
        return norm(x, tensor(p+name+".weight"))

    def fp8(name, x, head=False):
        name = p+name+".weight"
        scale = tensor(name+"_scale")
        if a8:
            x = qdq(x, 128 if head else x.size)
        result = []
        for start in range(0, scale.shape[0]*128, 4096):
            rows = min(4096, scale.shape[0]*128-start)
            w = lut[tensor(name, start, rows)]
            w.reshape(rows//128, 128, -1, 128)[:] *= scale[start//128:(start+rows)//128, None, :, None]
            result.append(bf(x @ w.T))
        return np.concatenate(result, -1)

    def embed(i):
        return tensor("model.embed_tokens.weight", int(i), 1)

    anchor = 120000
    h = np.concatenate([embed(anchor)]+[embed(120009)]*6)
    target = sample(np.arange(3072)*729)[None]
    f = dense("mtp_fusion.eh_proj", np.concatenate([
        normed("mtp_fusion.enorm", h[:1]), normed("mtp_fusion.hnorm", target)], 1))
    for i, suffix in enumerate(["", "1", "2"]):
        h[i] = bf(h[i]+bf(tensor(p+"mtp_fusion.gate"+suffix)*f[0]))

    for i, layer in enumerate(cfg["dfly_target_kv_layers"]):
        prefix = f"{i}.self_attn."
        x = normed(f"{i}.input_layernorm", h)
        q = normed(prefix+"q_a_layernorm", dense(prefix+"q_a_proj", x))
        q = fp8(prefix+"q_b_proj", q).reshape(7, 32, 256)
        kv = dense(prefix+"kv_a_proj_with_mqa", x)
        kv[:, :512] = normed(prefix+"kv_a_layernorm", kv[:, :512])
        rotate(q, n)
        rotate(kv, n)
        history = sample(np.arange(n*576)*157+layer*993).reshape(n//4, 4, -1)[::-1]
        kv = np.concatenate([history.reshape(n, -1), kv])
        # Independent, explicitly expanded per-head K/V vs HIP's absorbed MLA.
        up = (kv[:, :512] @ tensor(p+prefix+"kv_b_proj.weight").T).reshape(n+7, 32, 448)
        scores = (np.einsum("mhd,nhd->mhn", q[:, :, :192], up[:, :, :192]) +
                  q[:, :, 192:] @ kv[:, 512:].T)/16
        scores = np.where(np.arange(n+7) <= np.arange(n, n+7)[:, None, None], scores, -np.inf)
        sink = tensor(p+prefix+"learnable_sink_param")[None, :, None]
        peak = np.maximum(scores.max(-1, keepdims=True), sink)
        prob = np.exp(scores-peak)
        prob /= prob.sum(-1, keepdims=True)+np.exp(sink-peak)
        value = bf(np.einsum("mhn,nhd->mhd", prob, up[:, :, 192:])).reshape(7, -1)
        gated = bf(value*sigmoid(fp8(prefix+"linear_gate", x)))
        h = bf(h+normed(prefix+"post_proj_norm", fp8(prefix+"o_proj", gated)))
        x = normed(f"{i}.post_attention_layernorm", h)
        g = fp8(f"{i}.mlp.gate_proj", x)
        z = bf(g*sigmoid(g)*fp8(f"{i}.mlp.up_proj", x))
        h = bf(h+fp8(f"{i}.mlp.down_proj", z))

    h = normed("final_norm", h)
    device_h = unpack(np.fromfile(f"build/hidden-{mode}.bin", "<u2")).reshape(7, -1)
    hidden_err = np.linalg.norm(device_h-h)/np.linalg.norm(h)
    print(mode, "decoder hidden relative L2", hidden_err, flush=True)
    base = fp8("lm_head", np.concatenate([h, device_h]), head=True)
    lc = "logit_correction."
    matrices = {}
    for name in ["gate", "up", "down", "out"]:
        key = p+lc+name+"_proj.weight"
        packed = tensor(key+"_packed")
        w = ((packed[..., None] >> (4*np.arange(8, dtype=np.int32))) & 15)-8
        matrices[name] = (w.reshape(len(w), -1, 128)*tensor(key+"_scale")[:, :, None]).astype(
            np.float32).reshape(len(w), -1)

    def linear(name, x):
        return bf((qdq(x, x.size) if a8 else x) @ matrices[name].T)

    gpu = unpack(np.fromfile(f"build/logits-{mode}.bin", "<u2")).reshape(7, -1)
    gpu_conf = np.fromfile(f"build/conf-{mode}.bin", "<f4")
    for j, state in enumerate([h, device_h]):
        prev = anchor
        logits, confidence = [], []
        for i in range(7):
            x = np.concatenate([normed(lc+"hidden_norm", state[i:i+1]),
                                normed(lc+"embed_norm", embed(prev))], 1)
            g = linear("gate", x)
            low = linear("down", bf(g*sigmoid(g)*linear("up", x)))
            low = bf(low*tensor(p+lc+"slot_scale")[i])
            logits.append(bf(base[j*7+i]+linear("out", low)[0]))
            conf = p+"confidence_head.proj."
            score = np.concatenate([state[i:i+1], low], 1) @ tensor(conf+"weight").T
            confidence.append(sigmoid(bf(score+tensor(conf+"bias")))[0, 0])
            prev = gpu[i].argmax()  # compare LC under identical prefixes even on ties
        logits = np.stack(logits)
        rel = np.linalg.norm(gpu-logits)/np.linalg.norm(logits)
        match = (logits.argmax(-1) == gpu.argmax(-1)).sum()
        conf_err = abs(confidence-gpu_conf).max()
        print(mode, ["full", "head-only"][j], "logits relative L2", rel,
              "top1 same-prefix", match, "/ 7", "max confidence error", conf_err, flush=True)
        assert rel < (.01 if j else .1) and conf_err < (.01 if j else .1) and match == 7


if __name__ == "__main__":
    if "dfly" not in sys.argv[2:]:
        engram(False)
        engram(True)
        draft("A16")
    else:
        draft("A8", 2048)
    draft("A8")
