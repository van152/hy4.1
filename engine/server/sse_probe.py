"""python -m engine.server.sse_probe --port 8080 --domain code --tokens 32

Client only. Use the same profile for both APIs. Post-first is a wire
metric (usage minus one over time from first visible text through stream
termination), not a kernel timer. UTF-8 fragments and parser buffering can
shift the first delta.
"""
import argparse
import hashlib
import http.client
import json
from time import perf_counter, sleep

MODEL = "Hy4.1-flash-INT4"

PROMPTS = {
    "code": "Complete this Python function. Output only code.\n\ndef fibonacci(n):\n    if n <= 1:\n",
    "lis": "Write a Python function longest_increasing_subsequence(nums) using bisect_left. "
           "Return just the length. Code only.",
    "math": "Solve x^2 - 5x + 6 = 0 by factoring. Show each step.",
    "zh": "为什么天空在白天看起来是蓝色的，而日落时却是红色的？",
    "en": "Why is the sky blue during the day and red at sunset?",
    "structured": 'Continue the JSONL series, no commentary:\n{"id":1,"value":1}\n{"id":2,"value":2}\n',
}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def probe(port, api, domain, limit):
    chat = api == "openai"
    path = "/v1/chat/completions" if chat else "/v1/messages"
    body = dict(model=MODEL, max_tokens=limit, temperature=0, stream=True,
                messages=[dict(role="user", content=PROMPTS[domain])])
    if chat:
        body.update(reasoning_effort="no_think", stream_options={"include_usage": True})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    chunks = []
    first = finish = prompt = output = None
    done = False
    start = perf_counter()
    try:
        conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode(),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with conn.getresponse() as reply:
            check(reply.status == 200 and reply.headers.get_content_type() == "text/event-stream",
                  f"expected {api} SSE, received {reply.status}")
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                check(not done, "extra data after stream termination")
                if chat and data == b"[DONE]":
                    done = True
                    continue
                event = json.loads(data)
                text = ""
                if chat:
                    check(event["model"] == MODEL, "wrong Chat model")
                    if event["choices"]:
                        choice, = event["choices"]
                        text = choice["delta"].get("content")
                        finish = choice["finish_reason"] or finish
                    else:
                        usage = event["usage"]
                        prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
                        check(usage["prompt_tokens_details"]["cached_tokens"] == 0, "Chat cache hit")
                elif event["type"] == "message_start":
                    msg = event["message"]
                    check(msg["model"] == MODEL and msg["role"] == "assistant", "bad Messages start")
                    prompt = msg["usage"]["input_tokens"]
                    check(not msg["usage"].get("cache_read_input_tokens"), "Messages cache hit")
                elif event["type"] == "content_block_delta":
                    text = event["delta"]["text"]
                elif event["type"] == "message_delta":
                    finish, output = event["delta"]["stop_reason"], event["usage"]["output_tokens"]
                elif event["type"] == "message_stop":
                    done = True
                if text:
                    if first is None:
                        first = (perf_counter()-start)*1000
                    chunks.append(text)
            wall = (perf_counter()-start)*1000
    finally:
        conn.close()
    content = "".join(chunks)
    reasons = ("length", "stop") if chat else ("max_tokens", "end_turn")
    check(done and finish in reasons, "missing or unexpected stream finish")
    check(type(prompt) is int and prompt > 0 and type(output) is int and 1 < output <= limit,
          "invalid counts or too few output tokens to measure")
    check(finish not in ("length", "max_tokens") or output == limit, "premature length stop")
    check(content.strip() and first and 0 < first < wall, "missing visible text or stream tail")
    return dict(api=api, domain=domain, input_tokens=prompt, output_tokens=output, finish=finish,
                text=content, text_sha256=hashlib.sha256(content.encode()).hexdigest(),
                ttft_ms=first, wall_ms=wall, e2e_tok_s=output*1000/wall,
                post_first_tok_s=(output-1)*1000/(wall-first))


def wait_ready(port, seconds):
    deadline = perf_counter() + seconds
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/health/ready")
            with conn.getresponse() as r:
                if r.status == 200 and json.load(r)["ok"] is True:
                    return
        except (ConnectionError, TimeoutError):
            pass
        finally:
            conn.close()
        if perf_counter() >= deadline:
            raise TimeoutError("loopback server not ready")
        sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for readiness")
    parser.add_argument("--domain", choices=PROMPTS, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--api", choices=("openai", "anthropic", "both"), default="both")
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and 2 <= args.tokens <= 128 and 0 <= args.wait <= 120):
        parser.error("invalid port, wait or token count")
    wait_ready(args.port, args.wait)
    seen = None
    for api in ("openai", "anthropic") if args.api == "both" else (args.api,):
        row = probe(args.port, api, args.domain, args.tokens)
        capped = row["finish"] in ("length", "max_tokens")
        fingerprint = row["input_tokens"], row["output_tokens"], capped, row["text_sha256"]
        check(seen in (None, fingerprint), "Chat and Messages text or usage differs")
        seen = fingerprint
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
