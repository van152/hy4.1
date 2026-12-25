"""Hy4.1-flash, single unpadded text sequence. All intermediate math in FP32."""
import numpy as np
import torch
import torch.nn.functional as F

from weights import round_fp8


def hyper(w, name, streams, trace, tag, head=False):
    flat = streams.flatten(1)
    mix = F.linear(flat, w(name + "fn")) * torch.rsqrt(flat.square().mean(-1, True) + 1e-5)
    base, scale = w(name + "base"), w(name + "scale")
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + 1e-6
    trace[tag + ".pre"] = pre
    x = (pre.unsqueeze(-1) * streams).sum(1)
    if head:
        return x
    post = 2 * torch.sigmoid(mix[:, 4:] * scale[1] + base[4:]) + 1e-6
    trace[tag + ".post"] = post
    return x, post.unsqueeze(-1)


def engram(w, name, layer_id, streams, ids, trace):
    cfg = w.ckpt.config["text_config"]
    lut = w.ckpt.raw(name + "lookup_table")
    moduli = torch.tensor(cfg["engram_layer_head_vocab_sizes"][str(layer_id)]).flatten()
    rng = np.random.default_rng(cfg["engram_seed"] + 10007 * layer_id)
    bound = (2**63 - 1) // (int(lut.max()) + 1) // 2
    mult = torch.from_numpy(2 * rng.integers(0, bound, 3, dtype=np.int64) + 1)
    pad = cfg["engram_pad_id"]
    ngrams = F.pad(ids, (2, 0), value=pad).unfold(0, 3, 1).flip(1)
    a, b, c = (lut[ngrams.masked_fill(ngrams >= len(lut), pad)].long() * mult).unbind(1)
    mixes = torch.stack((a ^ b, a ^ b ^ c), 1).repeat_interleave(8, dim=1)
    hashes = mixes % moduli
    indices = hashes + (moduli.cumsum(0) - moduli)
    raw = w.embed(indices.flatten().tolist(), name + "multi_head_embedding.embedding.weight")
    raw = raw.view(len(ids), 16, 96)
    # QAT straight-through forward, even though the table on disk is BF16.
    emb = raw + (round_fp8(raw) - raw)
    def norm(key, x):
        return F.rms_norm(x, (x.shape[-1],), w(name + key + ".weight"))
    features = torch.cat([norm(f"lookup_per_head_norms.{h}", emb[:, h]) for h in range(16)], -1)
    value = F.rms_norm(w.linear(name + "value_proj", features), (3072,)) * w(name + "unified_pre_gamma")
    gates, branches = [], []
    for h in range(4):
        k = norm(f"norm_key.{h}", w.linear(name + f"key_projs.{h}", features))
        q = norm(f"norm_query.{h}", streams[:, h])
        z = (k * q).sum(-1) * 3072**-0.5
        gates.append(torch.sigmoid(z.abs().clamp_min(1e-6).sqrt() * z.sign()))
        branches.append(w(name + f"unified_per_hc_scales.{h}") * value)
    gate = torch.stack(gates, 1)
    delta = gate.unsqueeze(-1) * value[:, None] + torch.stack(branches, 1)
    delta[torch.isin(ids, torch.tensor([pad, 120120, 120124]))] = 0
    trace.update(engram_multipliers=mult, engram_hash=hashes, engram_rows=indices,
                 engram_raw=raw, engram_features=features, engram_gate=gate, engram_delta=delta)
    return streams + delta


def rotate(x, pos, theta):
    """Positions are scalar text positions; last 64 channels in adjacent pairs."""
    inv = 1 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angle = pos.float()[:, None, None] * inv
    a, b = x[..., -64::2], x[..., -63::2]
    c, s = angle.cos(), angle.sin()
    rotated = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
    return torch.cat((x[..., :-64], rotated), -1)


def select_groups(scores):
    # One of the 512 slots is reserved, even at the end of a group.
    t, g = scores.shape
    pos = torch.arange(t)
    own = pos // 4
    invalid = torch.arange(g)[None, :] >= own[:, None]
    vals, groups = scores.masked_fill(invalid, -torch.inf).topk(min(g, 511), -1)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected.scatter_(1, groups, vals.isfinite())
    selected[pos, own] = True
    return selected[:, own] & (pos[None, :] <= pos[:, None])


def indexer(w, name, x, latent_q, pos, trace):
    q = rotate(w.linear(name + "query_projection", latent_q).view(-1, 16, 128), pos, 1e7)
    token = w.norm(name + "token_key_norm", w.linear(name + "token_key_projection", x))
    grouped = F.pad(token, (0, 0, 0, -len(pos) % 4)).view(-1, 4, 128)
    gate = w.linear(name + "key_gate_projection", grouped) + w(name + "intra_group_ape")
    pooled = (w.linear(name + "key_value_projection", grouped) * gate.softmax(1)).sum(1)
    k = rotate(w.norm(name + "key_norm", pooled)[:, None], pos[::4], 1e7).squeeze(1)
    factors = w.linear(name + "head_weight_projection", x) * 16**-0.5 * 128**-0.5
    dots = torch.einsum("thd,gd->thg", q, k).relu()
    scores = (factors.unsqueeze(1) @ dots).squeeze(1)
    trace.update(index_q=q, index_token=token, index_k=k, index_scores=scores)
    return select_groups(scores)


def sliding_mask(pos):
    age = pos[:, None] - pos[None, :]
    return (age >= 0) & (age < 512)


def attention(w, name, x, trace, context=None):
    sinks = w(name + "learnable_sink_param")
    heads = sinks.numel()
    theta = 1e7 if heads == 32 else 1e4
    offset = 0 if context is None else len(context)
    pos = torch.arange(len(x)) + offset
    latent_q = w.norm(name + "q_a_layernorm", w.linear(name + "q_a_proj", x))
    q = rotate(w.linear(name + "q_b_proj", latent_q).view(-1, heads, 256), pos, theta)
    kv, rope = w.linear(name + "kv_a_proj_with_mqa", x).split((512, 64), -1)
    kv = w.norm(name + "kv_a_layernorm", kv)
    rope = rotate(rope[:, None], pos, theta).squeeze(1)
    latent = torch.cat((kv, rope), -1)
    if context is not None:  # short DFly block: every prefix token is recalled
        kv, rope = torch.cat((context, latent)).split((512, 64), -1)
        mask = torch.arange(len(kv))[None, :] <= pos[:, None]
    elif heads == 32:
        mask = indexer(w, name + "compressed_indexer.", x, latent_q, pos, trace)
    else:
        mask = sliding_mask(pos)
    expanded = w.linear(name + "kv_b_proj", kv).view(-1, heads, 448)
    k, v = expanded.split((192, 256), -1)
    k = torch.cat((k, rope[:, None].expand(-1, heads, -1)), -1)
    if context is not None:
        # AngelSpec contracts split-half RoPE channels, unlike the target HF eager path.
        def split_rope(t):
            return torch.cat((t[..., :-64], t[..., -64::2], t[..., -63::2]), -1)
        q, k = split_rope(q), split_rope(k)
    logits = (q.transpose(0, 1) @ k.permute(1, 2, 0)) / 16
    masked = logits.masked_fill(~mask, -torch.inf)
    sink = sinks[:, None, None].expand(-1, len(x), 1)
    if context is None:
        scores = torch.cat((masked, sink), -1)
        probs = (scores - scores.amax(-1, True)).softmax(-1)
    else:
        total = torch.logaddexp(torch.logsumexp(masked, -1, keepdim=True), sink)
        probs = torch.cat(((masked - total).exp(), (sink - total).exp()), -1)
    y = (probs[..., :-1] @ v.transpose(0, 1)).transpose(0, 1).flatten(1)
    gate = torch.sigmoid(w.linear(name + "linear_gate", x))
    out = w.linear(name + "o_proj", y * gate)
    trace.update(q_a=latent_q, kv_cache=latent, q=q, k=k, v=v, mask=mask, qk=logits,
                 probs_with_sink=probs, attention=y, gate=gate, o_proj=out)
    return w.norm(name + "post_proj_norm", out)


def dense(w, name, x):
    return w.linear(name + "down_proj", F.silu(w.linear(name + "gate_proj", x)) * w.linear(name + "up_proj", x))


def moe(w, name, x, trace):
    logits = w.linear(name + "gate", x)
    scores = logits.sigmoid()
    choice = scores + w(name + "gate.e_score_correction_bias")
    experts = choice.topk(16, sorted=False).indices
    weights = scores.gather(1, experts)
    weights = weights / (weights.sum(1, True) + 1e-20) * 3.998
    latent = w.linear(name + "routed_expert_down_proj", x)
    merged = torch.zeros_like(latent)
    gate_up = x.new_empty(len(x), 16, 3072)
    outputs = x.new_empty(len(x), 16, 1536)
    for e in experts.unique(sorted=True).tolist():
        slot, row = torch.where(experts.T == e)
        gu = w.expert(name + "experts.gate_up_proj", e, latent[row])
        gate_up[row, slot] = gu
        g, u = gu.chunk(2, -1)
        act = F.silu(g.clamp_max(10)) * u.clamp(-10, 10)
        y = w.expert(name + "experts.down_proj", e, act)
        outputs[row, slot] = y
        merged.index_add_(0, row, y * weights[row, slot, None])
    routed = w.linear(name + "routed_expert_up_proj", merged)
    shared = dense(w, name + "shared_experts.", x)
    trace.update(router=logits, route_ids=experts, route_weights=weights, latent=latent,
                 expert_gate_up=gate_up, expert_out=outputs, merged=merged, routed=routed, shared=shared)
    return w.norm(name + "combine_output_norm", routed + shared)


def layer(w, i, streams, ids, trace):
    name = f"model.layers.{i}."
    if i + 1 in w.ckpt.config["text_config"]["engram_layer_ids"]:
        streams = engram(w, name + "engram_layer.", i + 1, streams, ids, trace)
    a, post = hyper(w, name + "hc_attn_layer.hc_pre.hc_", streams, trace, "hc_attn")
    x = w.norm(name + "input_layernorm", a)
    y = attention(w, name + "self_attn.", x, trace)
    streams = streams + post * y[:, None]
    trace.update(attn_in=x, attn_out=y, after_attn=streams)
    a, post = hyper(w, name + "hc_mlp_layer.hc_pre.hc_", streams, trace, "hc_mlp")
    x = w.norm(name + "post_attention_layernorm", a)
    if i == 0:
        y = w.norm(name + "mlp.post_fc2_norm", dense(w, name + "mlp.", x))
    else:
        y = moe(w, name + "mlp.", x, trace)
    streams = streams + post * y[:, None]
    trace.update(mlp_in=x, mlp_out=y, streams=streams)
    return streams
