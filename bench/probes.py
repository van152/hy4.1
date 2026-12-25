"""Fixed, public fixtures only. No external media and no execution of tools."""

import base64
import json
import struct
import zlib
from hashlib import sha256
from time import perf_counter

import numpy as np

from engine.vision.image import Plan, preprocess

from .prompts import digest, needle, user
from .wire import hy4

QUESTION = "左边方块什么颜色？只回 RED 或 BLUE"
SCHEMAS = {
    "lookup": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "metric": {"type": "boolean"},
            "note": {"type": "null"},
        },
        "required": ["city", "days", "metric", "note"],
    },
    "clock": {"type": "object", "properties": {}, "additionalProperties": False},
}
ARGS = {"city": "广州", "days": 2, "metric": True, "note": None}


def png(swap):
    """Canonical 8-bit RGB, no metadata or font dependencies."""
    img = np.full((128, 192, 3), 128, np.uint8)
    red, blue = (255, 0, 0), (0, 0, 255)
    img[32:96, 16:80], img[32:96, 112:176] = (blue, red) if swap else (red, blue)

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))
        )

    raw = b"".join(b"\0" + row.tobytes() for row in img)
    header = struct.pack(">IIBBBBB", 192, 128, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, level=0))
        + chunk(b"IEND", b"")
    )


def image_case(codec, swap, *, tower=None, client=None):
    data = png(swap)
    begin = perf_counter()
    pixels = preprocess(data)
    plan = Plan(*pixels.shape[:2])
    processed = perf_counter()
    uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    messages = [
        user([{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": QUESTION}])
    ]
    slots = plan.expand(codec.encode(codec.render(messages)), capacity=4096, reserve=16)
    if plan.grid_thw != (1, 8, 12) or plan.rows != 28:
        raise ValueError("wrong image geometry")
    stats = {
        "image_sha256": sha256(data).hexdigest(),
        "grid": plan.grid_thw,
        "features": plan.rows,
        "prompt_tokens": len(slots.ids),
        "input_digest": digest(slots.ids),
        "delta": slots.delta,
        "processor_ms": (processed - begin) * 1000,
    }
    if tower is not None:
        start = perf_counter()
        features = tower.encode(pixels)
        stats.update(
            vit_ms=(perf_counter() - start) * 1000, feature_sha256=sha256(features.numpy()).hexdigest()
        )
        if not features[6::7].eq(features[6]).all():
            raise ValueError("newline mismatch")
    if client:
        choice, counts, timing = client.chat(messages, 16)
        stats.update(timing, usage=counts, stop=choice.finish)
        cached = (counts.get("prompt_tokens_details") or {}).get("cached_tokens")
        if counts["prompt_tokens"] != len(slots.ids) or (
            swap and cached is not None and cached > slots.span.start
        ):
            raise ValueError("image PAD alignment or stale prefix hit")
        stats["correct"] = choice.finish == "stop" and choice.content.strip() == ("BLUE" if swap else "RED")
    return stats


def wire_case(client):
    high, _, first = client.chat(
        [user("Compute 5 + 7. Reply with the number only.")], 128, effort="high", usage=False
    )
    if high.finish != "stop" or not high.reasoning or high.content.strip() != "12":
        raise ValueError("high reasoning/content mismatch")
    messages = [
        user(
            'Call lookup(city="广州", days=2, metric=true, note=null), '
            "then clock() in the same reply. Do not guess the results."
        )
    ]
    tools, counts, second = client.chat(messages, 128, schemas=SCHEMAS)
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in tools.calls]
    if tools.finish != "tool_calls" or calls != [("lookup", ARGS), ("clock", {})]:
        raise ValueError("unexpected tool result")
    messages.append({"role": "assistant", "content": tools.content, "tool_calls": tools.calls})
    for call, result in reversed(list(zip(tools.calls, ("SUNNY", "12:00")))):
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    messages.append(user("Return only the weather and time separated by one space."))
    answer, _, third = client.chat(messages, 32, schemas=SCHEMAS)
    if answer.finish != "stop" or answer.content.strip() != "SUNNY 12:00":
        raise ValueError("tool result continuation mismatch")
    return {"high": first, "tools": second, "continuation": third, "usage": counts}


def raw_wire():
    args = "".join(
        f"<arg_key:opensource>{k}</arg_key:opensource>"
        f"<arg_value:opensource>{v if isinstance(v, str) else json.dumps(v)}</arg_value:opensource>"
        for k, v in ARGS.items()
    )
    raw = (
        "想🤔</think:opensource>好<tool_calls:opensource><tool_call:opensource>lookup"
        + args
        + "</tool_call:opensource><tool_call:opensource>clock</tool_call:opensource>"
        "</tool_calls:opensource>"
    ).encode()
    result = hy4((raw[i : i + 1] for i in range(len(raw))), "high", SCHEMAS)
    if result != ("想🤔", "好", [("lookup", ARGS), ("clock", {})]):
        raise ValueError("raw wire fixture mismatch")
    return {"bytes": len(raw), "calls": 2}


def retrieval(codec, length, depth, context, *, client=None, export=None):
    if context < length + 32:
        raise BlockingIOError("need 32 additional physical output slots")
    positive = needle(codec, length, depth)
    changed = needle(codec, length, depth, changed=True)
    diff = [i for i, (x, y) in enumerate(zip(positive.ids, changed.ids, strict=True)) if x != y]
    if len(diff) != 1:
        raise ValueError("negative prefix must change exactly one ID")
    requests = [
        ("cold", positive),
        ("hit", positive),
        ("changed", changed),
        ("absent", needle(codec, length, depth, absent=True)),
    ]
    stats = {"depth": depth, "answer_start": positive.offset, "changed_at": diff[0], "tokens": length}
    for name, case in requests:
        detail = stats[name] = {"input_digest": digest(case.ids)}
        if export:
            export.write(
                json.dumps(
                    {
                        "length": length,
                        "depth": depth,
                        "variant": name,
                        "ids": case.ids,
                        "gold": case.expected,
                    }
                )
                + "\n"
            )
        if client:
            choice, counts, timing = client.chat(case.messages, 32)
            cached = (counts.get("prompt_tokens_details") or {}).get("cached_tokens")
            if counts["prompt_tokens"] != length:
                raise ValueError("server rendered length differs from locked input")
            if cached is not None and name == "changed" and cached > diff[0]:
                raise ValueError("shared prefix overhit")
            detail.update(
                timing,
                stop=choice.finish,
                usage=counts,
                correct=choice.finish == "stop" and case.correct(choice.content),
            )
    if client:
        stats["correct"] = all(stats[k]["correct"] for k, _ in requests)
    return stats
