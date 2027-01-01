"""Uncached serve-text: SSE speed prompts or full answers for quality review."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from time import perf_counter

from .backend import PROFILES, Worker
from .codec import EOS, HyCodec, parse
from .parser import Parser
from .sse_probe import MODEL, PROMPTS as SPEED_PROMPTS

# Same Fib, LIS, quadratic and Rayleigh prompts; allow the answers to finish.
# Negation is one quality category, checked in both languages.
PROMPTS = dict(SPEED_PROMPTS,
               rates="Two pipes can fill a tank in 6 hours and 4 hours respectively. "
                     "A drain can empty it in 12 hours. Starting empty with all three open, "
                     "how long until the tank is full? Show the net rate and the answer briefly.",
               negative_zh="并非每位学生都提交了作业。能否由此推出‘没有学生提交作业’？用一句中文说明。",
               negative_en="Not all of the lights are on. Does that imply that none of the lights "
                           "are on? Answer in one sentence.")
HARD = {
    "code": (("code", 192), ("lis", 256)),
    "math": (("rates", 512), ("math", 640)),
    "zh": (("zh", 1024), ("negative_zh", 128)),
    "en": (("negative_en", 128),),
}


async def turn(worker, codec, domain, limit):
    chat = parse(dict(model=MODEL, max_tokens=limit, temperature=0,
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
    if len(output) < 2:
        raise RuntimeError("not enough output to measure")
    parser = Parser(chat)
    for token in output:
        if token != EOS:
            parser.feed(codec.piece(token))
    _, finish, message = parser.finish("stop" if output[-1] == EOS else "length")
    text = message["content"]
    thinking_chars = len(message.get("reasoning_content", ""))
    if not text.strip() and not (finish == "length" and thinking_chars):
        raise RuntimeError("empty model output")
    label = {"code": "Fib", "math": "Math"}.get(domain, domain.upper())
    return dict(profile=worker.profile, case=label + str(limit),
                input_tokens=len(prompt), output_tokens=len(output),
                finish=finish, thinking_chars=thinking_chars, ttft_ms=round(1000*(first-start), 2),
                post_first_tok_s=round((len(output)-1)/(end-first), 2),
                e2e_tok_s=round(len(output)/(end-start), 2), text=text)


def memory_usage(worker):
    status = Path(f"/proc/{worker.proc.pid}/status").read_text().splitlines()
    rss = next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))
    cards = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
    return dict(target_rss_mib=rss//1024,
                vram_used_mib=[int(p.read_text())//1048576 for p in cards])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("model")
    parser.add_argument("profile", choices=(*PROFILES, "all", "hard"))
    parser.add_argument("capacity", type=int)
    args = parser.parse_args()
    profiles = tuple(HARD) if args.profile in ("all", "hard") else (args.profile,)
    # Workload selection is independent of the expert table under test.
    fixed = os.getenv("HY4_EXPERT_PROFILE")
    if fixed is not None and fixed not in PROFILES:
        parser.error("invalid HY4_EXPERT_PROFILE")

    def residency(domain):
        if fixed:
            return fixed
        if args.capacity == 4096 and domain == "code":
            return "code_zh"  # Match the short-context server's initial placement.
        return domain

    codec = HyCodec(args.model)
    worker = await Worker.launch([args.target, args.model, "serve-text", str(args.capacity),
                                  "--profile", residency(profiles[0])], args.capacity)
    try:
        print(json.dumps(worker.info), flush=True)
        for profile in profiles:
            await worker.morph(residency(profile))
            if args.profile == "hard":
                cases = HARD[profile]
            elif profile == "code":
                cases = (("code", 96), ("lis", 64))
            else:
                cases = ((profile, 64),) if profile in SPEED_PROMPTS else (("code", 96),)
            for domain, limit in cases:
                row = await turn(worker, codec, domain, limit)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        print(json.dumps(memory_usage(worker)), flush=True)
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
