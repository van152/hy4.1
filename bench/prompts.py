"""Pinned renderer. Never infer context length from characters or unrendered text."""

import json
import random
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

CASES = Path(__file__).with_name("cases.jsonl")
FILES = {
    "config.json": "2b8f40a51f6e9aae56e5671d1d53a2728609e44a147ab1ed74e885b19b8af001",
    "tokenizer.json": "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83",
    "chat_template.jinja": "11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35",
    "processor_config.json": "bed717e31ba958715337179ea9439bc6ff5591ca3a01b01b7e772cfdad0f766b",
}
LENGTHS = (4096, 32768, 131072)
DEPTHS = (10, 50, 90)
SEED = 41011


def digest(ids):
    return sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def user(text):
    return {"role": "user", "content": text}


def fail(message):
    raise ValueError(message)


class Codec:
    def __init__(self, root):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        root = Path(root)
        for name, expected in FILES.items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError("checkpoint drift: " + name)
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = json.dumps
        env.globals["raise_exception"] = fail
        self.template = env.from_string((root / "chat_template.jinja").read_text(encoding="utf8"))
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok = tok if hasattr(tok, "encode") else tok.compile()

    def encode(self, text):
        out = self.tok.encode(text, add_special_tokens=False)
        return getattr(out, "ids", out)

    def render(self, messages, effort="no_think"):
        return self.template.render(
            messages=messages, add_generation_prompt=True, reasoning_effort=effort, tools=None
        )


def cases(codec):
    text = CASES.read_text(encoding="utf8")
    if (
        sha256(text.encode()).hexdigest()
        != "4563c046edbba8088f3a4f1c6eccb669a638d583d21fc195a90d9f0c05b6b8b3"
    ):
        raise ValueError("locked prompt set changed")
    for line in text.splitlines():
        case = json.loads(line)
        query = case["prompt"]
        messages = []
        if "history" in case:
            first, reply = case["history"]
            messages = [user(first), {"role": "assistant", "content": reply}]
        if "repeat" in case:
            query = "".join(case["repeat"].format(i=i) + "\n" for i in range(1, 81)) + query
        messages.append(user(query))
        ids = codec.encode(codec.render(messages))
        if not 0 < len(ids) <= 4096 - case["cap"] or ("repeat" in case) != (len(ids) >= 1024):
            raise ValueError("unexpected rendered length: " + case["id"])
        yield case["id"], ids, case["cap"]


@dataclass
class Needle:
    messages: list
    ids: list
    expected: str
    offset: int | None

    def correct(self, completion):
        return completion.strip() == self.expected


def needle(codec, length, depth, *, absent=False, changed=False):
    if length not in LENGTHS or depth not in DEPTHS:
        raise ValueError("unlocked length/depth")
    rng = random.Random(SEED + 100 * length + depth)
    key = f"BX-{rng.randrange(100000, 999999)}"
    answer = f"{rng.getrandbits(48):012X}"
    target = f"Entry {key} has confirmation code {answer}.\n"
    header = "Archive edition " + ("B" if changed else "A") + ".\n"
    query = f"Return only the confirmation code for {key}. If missing, reply NOT_FOUND."

    # Use complete readable records, not sliced BPE fragments. Account for the
    # actual template, then close the last short gap with isolated column marks.
    def render(body):
        return codec.render([user(header + body + query)])

    remaining = length - len(codec.encode(render("")))
    at = round(length * depth / 100)
    parts = []
    inserted = False
    while remaining > 0:
        if not absent and not inserted and length - remaining >= at - 20:
            row = target
            inserted = True
        else:
            place = rng.choice(("Linden", "Maple", "Cedar", "Ash", "Pine", "Elm"))
            code = f"{rng.getrandbits(48):012X}"
            row = (
                f"Entry {place}-{len(parts):05} has confirmation code {code}. "
                f"The {place} office filed it on day {1 + len(parts) % 28}.\n"
            )
        cost = len(codec.encode(row))
        if cost > remaining:
            break
        parts.append(row)
        remaining -= cost

    body = "".join(parts)
    # Do not assume BPE length is additive across template or newline boundaries.
    for _ in range(8):
        marks = " ." * max(0, remaining)
        content = header + body + marks + "\n" + query
        rendered = codec.render([user(content)])
        ids = codec.encode(rendered)
        if len(ids) == length:
            break
        remaining += length - len(ids)
        if remaining < 0:
            body = body[: body.rfind("\n", 0, -1) + 1]
            remaining = length - len(codec.encode(render(body)))
    else:
        raise ValueError("could not close rendered token budget")
    if rendered.count(answer) != int(not absent) or rendered.count(key) != 1 + int(not absent):
        raise ValueError("ambiguous needle")
    offset = None
    if not absent:
        char = rendered.index(answer)
        enc = codec.tok.encode(rendered, add_special_tokens=False)
        if hasattr(enc, "offsets"):
            offset = next(i for i, (a, b) in enumerate(enc.offsets) if a <= char < b)
        else:
            offset = len(codec.encode(rendered[:char]))
        if abs(offset - at) > 0.01 * length:
            raise ValueError("needle depth drift")
    return Needle([user(content)], ids, "NOT_FOUND" if absent else answer, offset)
