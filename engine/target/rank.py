"""L5 'flat' ranking for any live GPU quotas. Read the frozen NPZ from stdin."""
import hashlib
import io
import sys

import numpy as np

data = sys.stdin.buffer.read()
if hashlib.sha256(data).hexdigest() != "62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9":
    raise ValueError("expected L5 4283082 routes.npz")
with np.load(io.BytesIO(data), allow_pickle=False) as trace:
    rows = trace["routes"][np.repeat(trace["train"], trace["lengths"])]
if rows.shape != (2133, 41, 16):
    raise ValueError("unexpected train split")
for layer in rows.transpose(1, 0, 2):
    counts = np.bincount(layer.ravel(), minlength=512)
    order = np.argsort(-counts, kind="stable")
    print(*np.argsort(order))  # logical ID -> physical rank
