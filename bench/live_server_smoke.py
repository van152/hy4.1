"""Validate a running bin/hy4-server over loopback; never execute a tool.

python -m bench.live_server_smoke --port 8080 --wait 25 --case openai-sse
Select cases individually when the launcher's 30 s lease includes a cold load.
Timings start before POST. TTFT is time to first nonempty text delta, not
headers, a role, a tool envelope or a keepalive. Counts come from final usage.
"""
import argparse
import base64
import http.client
import json
import re
from io import BytesIO
from time import perf_counter, sleep

if __package__:
    from . import wire
else:
    import wire

MODEL = "Hy4.1-flash-INT4"
CASES = tuple(f"{api}-{mode}" for api in ("openai", "anthropic")
              for mode in ("json", "sse", "tool", "tool-sse", "vision"))
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}},
          "required": ["city"], "additionalProperties": False}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def request(case, tokens):
    messages = case.startswith("anthropic-")
    stream = case.endswith("-sse")
    content = "Count from one to twenty in English."
    body = dict(model=MODEL, stream=stream, max_tokens=tokens, temperature=0)
    if not messages:
        body["reasoning_effort"] = "no_think"
        if stream:
            body["stream_options"] = {"include_usage": True}
    if "-tool" in case:
        content = "Call lookup once with city Paris. Do not answer in text."
        body["max_tokens"] = 48
        if messages:
            body["tools"] = [dict(name="lookup", input_schema=SCHEMA)]
        else:
            body["tools"] = [dict(type="function", function=dict(name="lookup", parameters=SCHEMA))]
    if case.endswith("-vision"):
        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (96, 64), (255, 0, 0)).save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        if messages:
            image = dict(type="image", source=dict(type="base64", media_type="image/png", data=data))
        else:
            image = dict(type="image_url", image_url=dict(url="data:image/png;base64,"+data))
        content = [image, dict(type="text", text="What color is this? One English word.")]
    body["messages"] = [dict(role="user", content=content)]
    return "/v1/messages" if messages else "/v1/chat/completions", body


def named_events(response):
    name = payload = None
    for raw in response:
        line = raw.decode().rstrip("\r\n")
        if line.startswith(":"):
            continue
        if line.startswith("event: ") and name is None:
            name = line[7:]
        elif line.startswith("data: ") and payload is None:
            payload = json.loads(line[6:])
        elif not line:
            if name is payload is None:
                continue
            check(payload and name == payload["type"] and name != "error", "bad Messages event")
            yield payload
            name = payload = None
        else:
            raise ValueError("invalid SSE framing")
    check(name is payload is None, "truncated Messages frame")


def anthropic_stream(response, start):
    # These probes request one text or tool block, never extended thinking.
    events = named_events(response)

    def take(kind):
        frame = next(events, None)
        check(frame and frame["type"] == kind, f"expected {kind}")
        return frame

    msg = take("message_start")["message"]
    check(msg["content"] == [] and msg["stop_reason"] is None, "bad initial message")
    first = None
    frame = take("content_block_start")
    block = frame["content_block"]
    check(frame["index"] == 0 and block["type"] in ("text", "tool_use"), "unexpected block")
    parts = []
    for frame in events:
        check(frame["index"] == 0, "unexpected block index")
        if frame["type"] == "content_block_stop":
            break
        check(frame["type"] == "content_block_delta", "expected block delta")
        delta = frame["delta"]
        if block["type"] == "text":
            check(delta["type"] == "text_delta", "expected text")
            parts.append(delta["text"])
            if parts[-1] and first is None:
                first = (perf_counter()-start)*1000
        else:
            check(delta["type"] == "input_json_delta", "expected tool input")
            parts.append(delta["partial_json"])
    else:
        raise EOFError("missing content_block_stop")
    if block["type"] == "text":
        block["text"] = "".join(parts)
    else:
        block["input"] = json.loads("".join(parts))
    msg["content"].append(block)
    final = take("message_delta")
    msg.update(final["delta"])
    msg["usage"].update(final["usage"])
    take("message_stop")
    check(next(events, None) is None, "data after message_stop")
    return msg, first


def probe(port, case, tokens):
    path, body = request(case, tokens)
    tool = "-tool" in case
    stream = body["stream"]
    first = None
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = json.dumps(body).encode()
    start = perf_counter()
    try:
        conn.request("POST", path, data, {"Content-Type": "application/json"})
        with conn.getresponse() as r:
            if r.status != 200:
                raise ValueError(f"{case}: HTTP {r.status}: {r.read(256)!r}")
            mime = "text/event-stream" if stream else "application/json"
            check(r.headers.get_content_type() == mime, "incorrect content type")
            if path == "/v1/messages":
                if stream:
                    msg, first = anthropic_stream(r, start)
                else:
                    msg = json.load(r)
                check(msg["type"] == "message" and msg["role"] == "assistant"
                      and msg["model"] == MODEL, "unexpected Messages response")
                block, = msg["content"]
                reason = msg["stop_reason"]
                usage = msg["usage"]
                prompt, output = usage["input_tokens"], usage["output_tokens"]
                if tool:
                    check(reason == "tool_use" and block["type"] == "tool_use" and block["id"],
                          "expected one tool_use")
                    result = (block["name"], block["input"])
                else:
                    check(reason in ("end_turn", "max_tokens") and block["type"] == "text",
                          "expected text")
                    result = block["text"]
            else:
                if stream:
                    choices, usage, times = wire.parse(iter(lambda: r.read1(8192), b""),
                                                      schemas={"lookup": SCHEMA} if tool else {},
                                                      usage=True, start=start)
                    first = times.get("first_content_ms")
                    choice, = choices
                    reason, result, calls = choice.finish, choice.content, choice.calls
                else:
                    obj = json.load(r)
                    check(obj["model"] == MODEL and obj["object"] == "chat.completion", "bad Chat")
                    item, = obj["choices"]
                    msg = item["message"]
                    check(msg["role"] == "assistant" and item["index"] == 0, "bad choice")
                    reason, result = item["finish_reason"], msg["content"]
                    calls, usage = msg.get("tool_calls", []), obj["usage"]
                prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
                check(usage["total_tokens"] == prompt+output, "invalid usage")
                if tool:
                    call, = calls
                    check(reason == "tool_calls" and call["type"] == "function" and call["id"],
                          "expected one tool call")
                    fn = call["function"]
                    result = (fn["name"], json.loads(fn["arguments"]))
                else:
                    check(not calls and reason in ("stop", "length"), "expected text")
            elapsed = (perf_counter()-start)*1000
    finally:
        conn.close()
    check(type(prompt) is int and prompt > 0 and type(output) is int
          and 0 < output <= body["max_tokens"], "invalid usage counts")
    if tool:
        check(result == ("lookup", {"city": "Paris"}), f"wrong tool call: {result}")
    else:
        check(isinstance(result, str) and result.strip(), "empty text")
        if case.endswith("-vision"):
            check(re.fullmatch(r"red[.!]?", result.strip(), re.I), f"wrong color: {result}")
    metrics = dict(case=case, input_tokens=prompt, output_tokens=output, finish=reason, result=result,
                   wall_ms=elapsed, e2e_tok_s=1000*output/elapsed)
    if stream and not tool:
        check(first is not None and 0 < first < elapsed, "missing first text delta")
        metrics["ttft_ms"] = first
        if output > 1:
            metrics["post_first_tok_s"] = (output-1)*1000/(elapsed-first)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for readiness")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args()
    if not (0 < args.port <= 65535 and 1 <= args.tokens <= 128 and 0 <= args.wait <= 30):
        parser.error("invalid port, token cap or wait")
    deadline = perf_counter()+args.wait
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1)
        try:
            conn.request("GET", "/health/ready")
            with conn.getresponse() as r:
                if r.status == 200 and json.load(r)["ok"] is True:
                    break
        except (ConnectionError, TimeoutError):
            pass
        finally:
            conn.close()
        if perf_counter() >= deadline:
            raise TimeoutError("loopback server not ready")
        sleep(.1)
    for case in args.case or CASES:
        print(json.dumps(probe(args.port, case, args.tokens), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
