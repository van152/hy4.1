"""Common fixed-prefix quality gate for native target and CPU oracle logits."""
import math
from pathlib import Path

import numpy as np

if __package__:
    from .ab_runner import QUALITY, VOCAB, logit_stats
else:
    from ab_runner import QUALITY, VOCAB, logit_stats

MODEL = Path("/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4")
CACHE = Path("/mnt/z/aiproject/hy4-infra/cache/cold.hycb")
# Raw continuations, not chat turns. No fit, placement or stop rule uses these.
TEXT = {
    "code": """def lower_bound(values, key):
    left, right = 0, len(values)
    while left < right:
        middle = (left + right) // 2
        if values[middle] < key:
            left = middle + 1
        else:
            right = middle
    return left

assert lower_bound([1, 3, 4], 3) == 1
""",
    "zh": """早上六点，山谷里还飘着薄雾。沿着小路往北走，穿过一座石桥，就能看到河边的旧车站。站台上有一位老人，正低头翻看昨天的报纸。第一班列车从远处缓缓驶来，打破了清晨的宁静。""",
    "math": """If x + y = 12 and x - y = 4, what is the product xy?
Adding the two equations gives 2x = 16, so x = 8. Substituting into the first equation gives y = 12 - 8 = 4. Therefore xy = 8 times 4 = 32.""",
    "en": """Water evaporates from the surface of the ocean and rises into the atmosphere.
As the air cools, the water vapor condenses into tiny droplets that form clouds.
When the droplets become heavy enough, they fall back to the ground as rain or snow.
This process is known as the water cycle.""",
}


def tokenizer(model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    return tok if hasattr(tok, "encode") else tok.compile()


def encode(tok, text):
    result = tok.encode(text, add_special_tokens=False)
    return list(getattr(result, "ids", result))


def cases(model, rows=48):
    tok = tokenizer(model)
    data = {k: encode(tok, text)[:rows + 1] for k, text in TEXT.items()}
    for name, ids in data.items():
        if len(ids) != rows + 1 or min(ids) < 0 or max(ids) >= VOCAB:
            raise ValueError(f"{name}: not enough valid input tokens")
    return data


def score(ids, w4, mixed):
    """Every row predicts the next *observed* token, including the last one."""
    if (not 1 < len(ids) or min(ids) < 0 or max(ids) >= VOCAB or
            w4.shape != (len(ids)-1, VOCAB) or mixed.shape != w4.shape):
        raise ValueError("invalid logits or labels")

    # The live screen can reject; it cannot certify the larger ab_runner
    # document / needle gate or replace the independent performance gate.
    r = logit_stats(w4, mixed, ids[1:])
    na, nb = r["nll_a"]/r["rows"], r["nll_b"]/r["rows"]
    linf, rel, one, five, ratio, *_ = QUALITY["hycb"]
    a, b = (np.argsort(-x, axis=1, kind="stable")[:, :5].copy() for x in (w4, mixed))
    overlap = (a[:, :, None] == b[:, None, :]).any(axis=2)
    delta = mixed.astype(np.float64) - w4
    return dict(rows=len(a), top1_equal=r["top1"], top1_agreement=r["top1"]/len(a),
                top5_ordered=r["ordered_top5"]/len(a), max_relative_l2=r["l2"],
                top5_exact=float(overlap.all(axis=1).mean()), top5_overlap=float(overlap.mean()),
                teacher_top1_in_top5=float(overlap[:, 0].mean()),
                logit_max_abs=r["linf"], logit_mae=float(np.abs(delta).mean()),
                logit_rmse=float(np.sqrt(np.square(delta).mean())),
                w4_nll=na, mixed_nll=nb, delta_nll=nb-na, w4_ppl=math.exp(na),
                mixed_ppl=math.exp(nb), ppl_ratio=math.exp(nb-na),
                reject=bool(r["linf"] > linf or r["l2"] > rel or r["top1"] < one*len(a)
                            or r["ordered_top5"] < five*len(a) or nb-na > math.log1p(ratio)))


def summarize(data, logits):
    if set(data) != set(TEXT):
        raise ValueError("incomplete gate")
    domains = {d: score(ids, logits[d, False], logits[d, True]) for d, ids in data.items()}
    # Micro-average, not the arithmetic mean of domain perplexities.
    n = sum(s["rows"] for s in domains.values())
    def mean(key):
        return sum(s["rows"] * s[key] for s in domains.values()) / n
    total = {key: mean(key) for key in ("top1_agreement", "top5_ordered", "top5_exact", "top5_overlap",
                                         "teacher_top1_in_top5", "logit_mae", "w4_nll",
                                         "mixed_nll", "delta_nll")}
    total.update(rows=n, top1_equal=sum(s["top1_equal"] for s in domains.values()),
                 logit_rmse=math.sqrt(sum(s["rows"] * s["logit_rmse"]**2
                                          for s in domains.values()) / n),
                 logit_max_abs=max(s["logit_max_abs"] for s in domains.values()),
                 max_relative_l2=max(s["max_relative_l2"] for s in domains.values()),
                 w4_ppl=math.exp(total["w4_nll"]), mixed_ppl=math.exp(total["mixed_nll"]),
                 ppl_ratio=math.exp(total["delta_nll"]),
                 reject=any(s["reject"] for s in domains.values()))
    return dict(domains=domains, total=total)
