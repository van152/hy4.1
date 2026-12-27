#!/usr/bin/env python3
"""Summarize lightweight runtime telemetry (turns.jsonl + expert_hits.bin)."""
import json
import statistics
import struct
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/z/aiproject/hy4-infra/live/telemetry")
TURNS = ROOT / "turns.jsonl"
EXPERTS = ROOT / "expert_hits.bin"

if TURNS.exists():
    rows = [json.loads(line) for line in TURNS.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [r for r in rows if not r.get("cancelled")]
    print(f"=== Turns: {len(rows)} total ({len(ok)} completed, {len(rows)-len(ok)} cancelled) ===")
    if ok:
        hits = [r["cache_hit_pct"] for r in ok if r.get("cached_tokens", 0) > 0]
        decs = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
        ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
        hot_ttfts = [r["ttft_ms"] for r in ok if r.get("cached_tokens", 0) > 0 and r.get("ttft_ms") is not None]
        cold_pps = [r["prefill_tok_s"] for r in ok if r.get("cached_tokens", 0) == 0 and r.get("prefill_tok_s")]
        print(f"  Prompt tokens median : {statistics.median(r['prompt_tokens'] for r in ok):.0f}")
        print(f"  Output tokens median : {statistics.median(r['completion_tokens'] for r in ok):.0f}")
        if hits:
            print(f"  Hot cache hit median : {statistics.median(hits):.1f}% ({len(hits)}/{len(ok)} turns cached)")
        if hot_ttfts:
            print(f"  Hot TTFT median      : {statistics.median(hot_ttfts):.0f} ms")
        if cold_pps:
            print(f"  Cold prefill median  : {statistics.median(cold_pps):.1f} tok/s")
        if decs:
            print(f"  Decode tok/s median  : {statistics.median(decs):.1f} tok/s (p90={sorted(decs)[int(len(decs)*0.9)]:.1f})")
        print(f"  Tool-call turns      : {sum(1 for r in ok if r.get('tool_calls', 0) > 0)}")
        print(f"  Latest turn          : {ok[-1]}")
else:
    print(f"No turns telemetry yet at {TURNS}")

if EXPERTS.exists():
    raw = EXPERTS.read_bytes()
    if len(raw) == 42 * 512 * 8:
        counts = struct.unpack(f"<{42*512}Q", raw)
        total = sum(counts)
        print(f"\n=== Expert Routing Histogram: {total:,} total active routes ===")
        for layer in (1, 10, 20, 30, 41):
            row = counts[layer*512:(layer+1)*512]
            s = sum(row)
            if not s:
                continue
            top = sorted(enumerate(row), key=lambda x: x[1], reverse=True)[:8]
            top64_share = sum(v for _, v in sorted(enumerate(row), key=lambda x: x[1], reverse=True)[:64]) * 100.0 / s
            print(f"  L{layer:02d}: routes={s:,} top64_share={top64_share:.1f}% top8={[(e, round(v*100/s, 1)) for e, v in top]}")
else:
    print(f"No expert histogram yet at {EXPERTS}")
