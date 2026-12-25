"""Optional one-image tower and one teacher-forced short draft block."""
import numpy as np
import torch
import torch.nn.functional as F

from text import attention, dense


def draft(w, out, contexts, previous):
    """Seven supervised scores, conditioned on an explicit anchor and six successors."""
    prefix = "model.dfly_layers."
    prev = w.embed(previous)
    mask = w.embed([w.ckpt.config["dfly_mask_token_id"]])
    fusion = prefix + "mtp_fusion."
    pair = torch.cat((w.norm(fusion + "enorm", prev[:1]),
                      w.norm(fusion + "hnorm", out["hidden"][-1:])), -1)
    fused = w.linear(fusion + "eh_proj", pair)
    gates = torch.stack([w(fusion + k) for k in ("gate", "gate1", "gate2")])
    x = torch.cat((prev[:1], mask.expand(6, -1)))
    x[:3] += gates * fused
    out.update(draft_prev=torch.tensor(previous), draft_input=x, draft_fused=fused)
    for i, source in enumerate(w.ckpt.config["dfly_target_kv_layers"]):
        name = prefix + str(i) + "."
        trace = {}
        h = w.norm(name + "input_layernorm", x)
        x = x + attention(w, name + "self_attn.", h, trace, contexts[source])
        x = x + dense(w, name + "mlp.", w.norm(name + "post_attention_layernorm", x))
        out[f"D{i}.context"] = contexts[source]
        out[f"D{i}.streams"] = x
        out[f"D{i}.probs_with_sink"] = trace["probs_with_sink"]
    h = w.norm(prefix + "final_norm", x)
    base = w.logits(prefix + "lm_head", h)
    lc = prefix + "logit_correction."
    features = torch.cat((w.norm(lc + "hidden_norm", h), w.norm(lc + "embed_norm", prev)), -1)
    low = dense(w, lc, features) * w(lc + "slot_scale")[:, None]
    delta = w.linear(lc + "out_proj", low)
    conf = w.linear(prefix + "confidence_head.proj", torch.cat((h, low), -1))
    out.update(draft_hidden=h, draft_base=base, draft_low=low, draft_delta=delta,
               draft_logits=base + delta, draft_confidence_logit=conf.squeeze(-1),
               draft_confidence=conf.squeeze(-1).sigmoid())


def vision(w, out, path):
    image = np.load(path, mmap_mode="r", allow_pickle=False)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.float32
            or any(d % 32 or not 32 <= d <= 512 for d in image.shape[:2])):
        raise ValueError("Expected float32 RGB HWC with H,W multiples of 32 in [32,512]")
    if not np.isfinite(image).all() or np.max(np.abs(image)) > 1:
        raise ValueError("Normalize RGB to [-1,1] first")
    h, b = (d // 16 for d in image.shape[:2])
    patches = torch.tensor(image).view(h, 16, b, 16, 3).permute(0, 2, 4, 1, 3).reshape(-1, 3, 16, 16)

    def conv(key, x, stride):
        return F.conv2d(x, w(key + ".weight"), w(key + ".bias"), stride=stride)

    def norm(key, x):
        return F.layer_norm(x, (1152,), w(key + ".weight"), w(key + ".bias"), eps=1e-5)

    patch = conv("vit.embeddings.patch_embedding", patches, 16).flatten(1)
    pos = w("vit.embeddings.position_embedding.weight")[1:].T.reshape(1, 1152, 128, 128)
    pos = F.interpolate(pos, scale_factor=((h + .1) / 128, (b + .1) / 128),
                        mode="bilinear", align_corners=False)
    x = patch + pos.flatten(2)[0].T
    out.update(vision_patches=patches, vision_embed=x)
    for i in range(27):
        name = f"vit.layers.{i}."
        a = norm(name + "input_layernorm", x)
        q, k, v = [w.linear(name + "self_attn." + part + "_proj", a).view(-1, 16, 72).transpose(0, 1)
                   for part in "qkv"]
        scores = (q @ k.transpose(-1, -2)) * 72**-0.5
        probs = (scores - scores.amax(-1, True)).softmax(-1)
        y = (probs @ v).transpose(0, 1).flatten(1)
        x = x + w.linear(name + "self_attn.o_proj", y)
        a = norm(name + "post_attention_layernorm", x)
        x = x + w.linear(name + "mlp.dense_4h_to_h", F.gelu(w.linear(name + "mlp.dense_h_to_4h", a)))
        if i in (0, 26):
            out[f"V{i}.streams"] = x
    x = w.norm("vit.perceive.norm", x).reshape(1, h, b, 1152).permute(0, 3, 1, 2)
    x = conv("vit.perceive.proj.2", F.gelu(conv("vit.perceive.proj.0", x, 2)), 1)
    newline = w("vit.perceive.image_newline").view(1, 3072, 1, 1).expand(1, -1, h // 2, 1)
    out["image_features"] = torch.cat((x, newline), -1).flatten(2)[0].T
