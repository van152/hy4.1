"""pi-like mixed turns: bash scripts/agent_bench.sh --profile code --context 6200.

The default is one cold bash turn (including thinking). Use --cases hello,
--cases python or --cases read for independent measurements. For a conversation,
use --cases hello bash python read; a cache miss may exceed the launcher's 120 s.
Set HY4_BASE_SLOTS='' for auto placement. Tool commands are never executed.
ttft_s includes reasoning. first_text_s excludes reasoning and whitespace;
tool_ready_s starts at dispatch and stops only after envelope validation.
post_first_tok_s includes all native blocks after token one, including EOS;
selected_routes and active_routes are [GPU0, VII, CPU] before/after pruning.
"""
import argparse
import ast
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from .backend import PROFILES, Worker
from .bench import memory_usage
from .codec import EOS, HyCodec, parse
from .parser import Parser
from .sse_probe import MODEL


def tool(name, description, **params):
    properties = {k: dict(type=v) for k, v in params.items()}
    schema = dict(type="object", properties=properties, required=list(params), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


TOOLS = [
    tool("bash", "Run a shell command in the current project.", command="string"),
    tool("read", "Read a UTF-8 file relative to the workspace.", path="string"),
    tool("write", "Create or overwrite a file.", path="string", content="string"),
    tool("edit", "Replace a unique literal match.", path="string", oldText="string", newText="string"),
    tool("grep", "Search file contents by regular expression.", pattern="string", path="string"),
    tool("find", "Search for matching filenames.", pattern="string"),
    tool("ls", "List entries in a directory.", path="string"),
]
SYSTEM = """You are a coding assistant running inside pi, an interactive terminal agent.
Use the available tools as needed. Respect the user's requested scope. Inspect before
changing files. Never claim a tool succeeded before observing its result. Use project
relative paths. Explain technical terms clearly. Respond in the user's language.
请用中文思考并简明回答，保留代码中的英文标识符。以下是项目上下文，仅供参考：
"""
TASKS = {
    "hello": "你好！请用一句简短的中文介绍你能帮我做什么，先不要调用工具。",
    "zh": "先不要调用工具。请用三句话解释中文字符为什么可能在流式输出中变成乱码，以及如何修复。",
    "bash": "现在请只调用一次 bash 查看当前项目的 git 分支和工作区修改，使用 git status -sb，不要修改文件，等我返回结果。",
    "code": "不调用工具。给出 Python 函数 decode_chunks(chunks)，将任意分片的 UTF-8 字节流增量解码成字符串生成器。给出含中文的跨片示例并简述原理。",
    "python": "请直接写出 Python 函数 unique(items)，按原顺序去重，元素均可哈希。只输出代码，不要调用工具。",
    "read": "只调用一次 read 读取 engine/server/parser.py，等待结果，不要使用其他工具。",
}


def request(messages, limit):
    return parse(dict(model=MODEL, messages=messages, tools=TOOLS, stream=True,
                      reasoning_effort="high", chat_template_kwargs=dict(preserved_thinking=True),
                      max_tokens=limit), MODEL)


def context(codec, size):
    # Use non-repeated code, excluding sources with literal protocol tokens.
    body = ""
    for file in ("backend.py", "service.py", "messages.py", "vision.py", "worker.hpp",
                 "sse_probe.py", "../target/context.hpp", "../runtime/dfly.hip",
                 "../runtime/weights.cpp", "../kernels/cold_mixedbit.cpp",
                 "../prefill/dispatch.cpp", "../core/tier_loader.cpp"):
        body += f"\n--- {file} ---\n" + (Path(__file__).parent / file).read_text(encoding="utf-8")
        if len(body) > size * 6:
            break

    def length(n):
        return len(codec.encode(request([dict(role="system", content=SYSTEM+body[:n]),
                                         dict(role="user", content=TASKS["zh"])], 1)))

    if not length(0) <= size <= length(len(body)):
        raise ValueError("context outside available source range")
    lo, hi = 0, len(body)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if length(mid) <= size:
            lo = mid
        else:
            hi = mid
    return SYSTEM+body[:lo]


def queue_evictions(pid):
    """Cumulative KFD queue eviction time for this worker, by KFD GPU ID."""
    try:
        root = Path("/sys/class/kfd/kfd/proc") / str(pid)
        values = {}
        for entry in root.iterdir():
            gpu = entry.name.removeprefix("stats_")
            if entry.name.startswith("stats_") and gpu.isdecimal():
                ms = int((entry / "evicted_ms").read_text(encoding="ascii"))
                if ms < 0:
                    return None
                values[gpu] = ms
        return values or None
    except (OSError, ValueError):
        return None


def eviction_delta(before, after):
    # Missing, reset or incomparable counters are not a measured zero.
    if not before or not after or before.keys() != after.keys():
        return None
    if any(after[k] < before[k] for k in before):
        return None
    return {k: after[k]-before[k] for k in sorted(before)}

async def turn(worker, codec, messages, name, limit, reuse, *, digest=False, repeat=None, kfd=False):
    user = dict(role="user", content=TASKS[name])
    chat = request(messages + [user], limit)
    prompt = codec.encode(chat)
    if len(prompt)+limit > worker.capacity:
        raise ValueError("prompt + output exceeds capacity")
    parser = Parser(chat)
    # Compare all committed tokens (including reasoning/EOS), not transport blocks.
    fingerprint = hashlib.sha256() if digest else None
    count = cached = thinking = 0
    first = first_text = None
    finish = "length"

    async def consume(hit, ids):
        nonlocal cached, first, first_text, count, thinking, finish
        cached = hit
        if ids and first is None:
            first = perf_counter()
        for token in ids:
            if fingerprint is not None:
                fingerprint.update(token.to_bytes(4, "little"))
            count += 1
            if token == EOS:
                finish = "stop"
                break
            thinking += parser.state == "reasoning_content"
            for delta in parser.feed(codec.piece(token)):
                if first_text is None and delta.get("content", "").strip():
                    first_text = perf_counter()
        return True

    before = queue_evictions(worker.proc.pid) if kfd else None
    start = perf_counter()
    await worker.run(prompt, limit, reuse, consume)
    end = perf_counter()
    _, reason, message = parser.finish(finish)
    ready = perf_counter()
    extra = {}
    if repeat is not None:
        extra["repeat"] = repeat
    if kfd:
        extra["kfd_evicted_ms"] = eviction_delta(before, queue_evictions(worker.proc.pid))
    if digest:
        extra["token_sha256"] = fingerprint.hexdigest()
    # The UTF-8 decoder can buffer the first displayable character until finish.
    if first_text is None and (message.get("content") or "").strip():
        first_text = ready
    calls = [c["function"] for c in message.get("tool_calls", [])]
    expected = {"bash": {"command": "git status -sb"}, "read": {"path": "engine/server/parser.py"}}
    ok = (reason == "stop" and bool(message["content"].strip()) if name not in expected
          else reason == "tool_calls" and len(calls) == 1 and calls[0]["name"] == name
          and json.loads(calls[0]["arguments"]) == expected[name])
    messages.extend([user, message])
    for call in message.get("tool_calls", []):
        messages.append(dict(role="tool", tool_call_id=call["id"], content="Tool execution skipped (replay)."))
    han = sum("\u4e00" <= c <= "\u9fff" for c in message.get("reasoning_content", ""))
    ok = ok and thinking > 1
    if name == "python" and ok:
        # Never execute model output. A nonempty but malformed program is a failure.
        try:
            tree = ast.parse(message["content"])
            compile(tree, "<agent answer>", "exec")
            ok = (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                  and tree.body[0].name == "unique" and len(tree.body[0].args.args) == 1
                  and tree.body[0].args.args[0].arg == "items"
                  and any(isinstance(n, ast.Return) for n in ast.walk(tree.body[0])))
        except (SyntaxError, ValueError):
            ok = False
    print(json.dumps(dict(case=name, profile=worker.profile, prompt=len(prompt), cached=cached,
                          output=count, thinking=thinking, thinking_han=han, finish=reason, ok=ok,
                          ttft_s=round(first-start, 3), decode_s=round(end-first, 3),
                          first_text_s=None if first_text is None else round(first_text-start, 3),
                          tool_ready_s=round(ready-start, 3) if reason == "tool_calls" else None,
                          post_first_tok_s=round((count-1)/(end-first), 2),
                          total_s=round(end-start, 3), text=message["content"], calls=calls,
                          **extra),
                     ensure_ascii=False), flush=True)
    return ok


async def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target")
    cli.add_argument("model")
    cli.add_argument("--profile", choices=PROFILES, default=os.getenv("HY4_EXPERT_PROFILE", "code"))
    cli.add_argument("--context", type=int, default=6200)
    cli.add_argument("--cases", nargs="+", choices=TASKS, default=["bash"])
    cli.add_argument("--limit", type=int, default=1200)
    cli.add_argument("--fresh", action="store_true", help="independent cold prompts instead of a conversation")
    cli.add_argument("--repeat", type=int, default=1,
                     help="run the case sequence N times on one worker, starting each sequence cold")
    cli.add_argument("--kfd-stats", action="store_true",
                     help="include per-GPU KFD eviction ms outside timed regions (null if unavailable)")
    cli.add_argument("--digest", action="store_true", help="hash all committed token IDs for fixed-placement A/B")
    cli.add_argument("--dsh-fixture", action="store_true",
                     help="emit the Desktop replay input as JSON; do not launch the target")
    args = cli.parse_args()
    if args.repeat < 1:
        cli.error("--repeat must be positive")
    if args.profile not in PROFILES:
        cli.error("invalid HY4_EXPERT_PROFILE")
    if args.limit < 2 or args.limit >= 204800:
        cli.error("--limit must be between 2 and 204799")
    codec = HyCodec(args.model)
    messages = [dict(role="system", content=context(codec, args.context))]
    if args.dsh_fixture:
        # ASCII JSON also survives PowerShell piping across code pages.
        print(json.dumps(dict(systemPrompt=messages[0]["content"], tasks=TASKS,
                              tools=[t["function"] for t in TOOLS]), ensure_ascii=True))
        return
    worker = await Worker.launch([args.target, args.model, "serve-text", "204800",
                                  "--profile", args.profile], 204800)
    try:
        print(json.dumps(worker.info), flush=True)
        for run in range(1, args.repeat+1):
            del messages[1:]
            for i, name in enumerate(args.cases):
                if args.fresh:
                    del messages[1:]
                if not await turn(worker, codec, messages, name, args.limit, bool(i) and not args.fresh,
                                  digest=args.digest, repeat=run if args.repeat > 1 else None,
                                  kfd=args.kfd_stats):
                    raise SystemExit("missing thinking, incomplete answer or unexpected tool call")
        print(json.dumps(memory_usage(worker)), flush=True)
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
