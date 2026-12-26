"""Direct serve-text latency on the same uncached chat prompts as sse_probe."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from .backend import PROFILES, Worker
from .codec import EOS, HyCodec, parse
from .sse_probe import MODEL, PROMPTS


async def turn(worker, codec, domain, limit):
    chat = parse(dict(model=MODEL, max_tokens=limit, reasoning_effort="no_think",
                      messages=[dict(role="user", content=PROMPTS[domain])]), MODEL)
    prompt = codec.encode(chat)
    if len(prompt) + limit > worker.capacity:
        raise ValueError("capacity must cover prompt and output")
    output = []
    first = None

    async def consume(cached, ids):
        nonlocal first
        if ids and first is None:
            first = perf_counter()
        output.extend(ids)
        return True

    start = perf_counter()
    await worker.run(prompt, limit, False, consume)
    end = perf_counter()
    text = b"".join(codec.piece(t) for t in output if t != EOS).decode(errors="replace")
    if len(output) < 2 or not text.strip():
        raise RuntimeError("not enough output to measure")
    label = {"code": "Fib", "math": "Math"}.get(domain, domain.upper())
    return dict(profile=worker.profile, case=label + str(limit),
                input_tokens=len(prompt), output_tokens=len(output),
                finish="stop" if output[-1] == EOS else "length", ttft_ms=round(1000*(first-start), 2),
                post_first_tok_s=round((len(output)-1)/(end-first), 2),
                e2e_tok_s=round(len(output)/(end-start), 2), text=text)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("model")
    parser.add_argument("profile", choices=(*PROFILES, "all"))
    parser.add_argument("capacity", type=int)
    args = parser.parse_args()
    profiles = ("code", "math", "zh", "en") if args.profile == "all" else (args.profile,)
    codec = HyCodec(args.model)
    worker = await Worker.launch([args.target, args.model, "serve-text", str(args.capacity),
                                  "--profile", profiles[0]], args.capacity)
    try:
        print(json.dumps(worker.info), flush=True)
        for profile in profiles:
            if profile != worker.profile:
                await worker.morph(profile)
            domains = ("code", "lis") if profile == "code" else (profile if profile in PROMPTS else "code",)
            for domain in domains:
                row = await turn(worker, codec, domain, 96 if domain == "code" else 64)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        status = Path(f"/proc/{worker.proc.pid}/status").read_text().splitlines()
        rss = next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))
        cards = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
        print(json.dumps(dict(target_rss_mib=rss//1024,
                              vram_used_mib=[int(p.read_text())//1048576 for p in cards])), flush=True)
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
