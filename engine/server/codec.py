"""OpenAI subset. The checkpoint owns both BPE and chat framing."""
import json
import math
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator, SchemaError

EOS = 120025
THINK = "<think:opensource>"
END_THINK = "</think:opensource>"
NAME = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")


class Invalid(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Invalid(why)


def loads(text):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON field")
        return obj

    def check(x, depth=0):
        require(depth <= 32, "JSON nesting too deep")
        if isinstance(x, str):
            x.encode()
        elif isinstance(x, float):
            require(math.isfinite(x), "Non-finite number")
        elif isinstance(x, list):
            for v in x:
                check(v, depth+1)
        elif isinstance(x, dict):
            for k, v in x.items():
                check(k, depth+1)
                check(v, depth+1)

    try:
        data = json.loads(text, object_pairs_hook=unique)
        check(data)
        return data
    except (ValueError, RecursionError) as exc:
        raise Invalid("Invalid JSON") from exc


def fields(obj, allowed):
    require(isinstance(obj, dict), "Expected a JSON object")
    extra = obj.keys() - set(allowed.split())
    if extra:
        raise Invalid("Unsupported field: " + min(extra)[:80])


def messages(raw, images, vision=True):
    require(isinstance(raw, list) and 0 < len(raw) <= 4096, "Expected 1..4096 messages")
    pending, seen = set(), set()
    cleaned = []
    for i, orig in enumerate(raw):
        require(isinstance(orig, dict), "Invalid message")
        m = dict(orig)
        role = m.get("role")
        if role == "developer":
            role = m["role"] = "system"
        require(role in ("user", "assistant", "tool", "system"), "Unknown role")
        if role == "tool":
            key = m.get("tool_call_id")
            require(isinstance(key, str) and key in pending, "Unmatched tool response")
            pending.remove(key)
        else:
            require(not pending, "Missing tool response")
        content = m.get("content")
        if content is None:
            m["content"] = content = ""
        if isinstance(content, list):
            has_image = False
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    require(vision, "Images disabled on text-only worker")
                    require(role == "user" and not images, "Expected one user image")
                    from .vision import image_bytes
                    images.append(image_bytes(part))
                    parts.append({"type": "image"})
                    has_image = True
                elif isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append({"type": "text", "text": part["text"]})
                elif isinstance(part, str):
                    parts.append({"type": "text", "text": part})
                else:
                    raise Invalid("Invalid content part")
            if has_image:
                m["content"] = parts
            else:
                m["content"] = content = "".join(p["text"] for p in parts)
        if role == "assistant":
            if not (m.get("reasoning") or m.get("reasoning_content")) and isinstance(m.get("thinking"), str):
                m["reasoning_content"] = m["thinking"]
            for k in ("reasoning", "reasoning_content"):
                require(m.get(k) is None or isinstance(m[k], str), "Invalid reasoning history")
            calls = m.get("tool_calls")
            if calls is None:
                calls = []
            require(isinstance(calls, list) and len(calls) <= 64, "Invalid tool_calls")
            norm_calls = []
            for call in calls:
                require(isinstance(call, dict), "Invalid tool call")
                key, f = call.get("id"), call.get("function")
                require(call.get("type", "function") == "function" and isinstance(key, str) and
                        key.strip() and key not in seen, "Invalid or reused tool call id or type")
                pending.add(key)
                seen.add(key)
                require(isinstance(f, dict), "Invalid tool function")
                require(isinstance(f.get("name"), str) and NAME.fullmatch(f["name"]),
                        "Invalid tool name")
                args = f.get("arguments")
                if isinstance(args, str):
                    args = loads(args) if args.strip() else {}
                elif args is None:
                    args = {}
                require(isinstance(args, dict), "Tool arguments must encode an object")
                norm_calls.append({"id": key, "type": "function",
                                   "function": {"name": f["name"], "arguments": args}})
            m["tool_calls"] = norm_calls
        if not isinstance(m["content"], list):
            require(isinstance(m["content"], str), "Message content must be text")
        if role == "system" and cleaned:
            if cleaned[0]["role"] == "system" and isinstance(cleaned[0]["content"], str):
                cleaned[0]["content"] = (cleaned[0]["content"] + "\n\n" + m["content"]).strip()
                continue
            m["role"] = "user"
        cleaned.append(m)
    require(not pending and cleaned and cleaned[-1]["role"] in ("user", "tool"),
            "Expected a final user or tool message")
    return cleaned


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0
    top_p: float = 1
    repetition_penalty: float = 1
    presence_penalty: float = 0
    seed: int = 0
    reserve_answer: bool = False

    def think_limit(self, limit):
        # Applies after the context clamp. One slot for the closing tag,
        # the rest of the reservation for actual model output.
        if self.reserve_answer and limit >= 512:
            return limit - min(limit//3, 2048) - 1
        return 0

    @property
    def active(self):
        return self.temperature > 0 or self.repetition_penalty != 1 or self.presence_penalty != 0


def sampling(data, *, chat_api):
    # Preserve greedy benchmarks, explicit temperature=0 and diagnostic
    # serial comparisons. Only Agent requests opt in by default.
    preset = (data.get("temperature") is None
              and os.getenv("HY4_AGENT") == "1" and os.getenv("HY4_DRAFT") != "check"
              and os.getenv("HY4_THINK_SAMPLING", "1") == "1")

    def number(name, default, lo, hi):
        x = data.get(name)
        if x is None:
            return default
        require(type(x) in (float, int) and lo <= x <= hi, f"Invalid {name}")
        return float(x)

    temp = number("temperature", .9 if preset else 0, 0, 2)
    require(temp == 0 or temp >= 1e-6, "Invalid temperature")
    top_p = number("top_p", .95 if preset else 1, 1e-9, 1)
    rep = number("repetition_penalty", 1.08 if preset else 1, .1, 2)
    presence = number("presence_penalty", 0, -2, 2)
    seed = data.get("seed")
    if seed is None:
        seed = secrets.randbits(64) if temp else 0
    require(type(seed) is int and -(1 << 63) <= seed < (1 << 64), "Invalid seed")
    reserve = chat_api and preset and os.getenv("HY4_THINK_RESERVE", "1") == "1"
    return Sampling(temp, top_p, rep, presence, seed % (1 << 64), reserve)


@dataclass
class Chat:
    template: dict
    schemas: dict
    limit: int
    stops: tuple
    stream: bool
    usage: bool
    image: bytes | None = None
    thinking_budget: int | None = None
    sampling: Sampling = Sampling()

    @property
    def effort(self):
        return self.template["reasoning_effort"]


def validate_schema(schema):
    # Reject external URL/file schema references; allow local #/$defs refs.
    def check(node):
        if isinstance(node, dict):
            for rk in ("$ref", "$dynamicRef", "$recursiveRef"):
                rv = node.get(rk)
                if rv is not None:
                    require(isinstance(rv, str) and rv.startswith("#"),
                            "External tool schema references are unsupported")
            for v in node.values():
                check(v)
        elif isinstance(node, list):
            for v in node:
                check(v)
    check(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except (SchemaError, RecursionError) as exc:
        raise Invalid("Invalid tool schema") from exc


def parse(data, model, *, vision=True, chat_api=True):
    require(isinstance(data, dict), "Expected a JSON object")
    req_model = data.get("model")
    require(isinstance(req_model, str) and req_model.lower() in (model.lower(), "hy4.1-flash-int4", "hy4-flash"),
            "Unknown model")
    require(type(data.get("n", 1)) is int and data.get("n", 1) == 1, "Only n=1 is supported")
    stream = data.get("stream", False)
    opts = data.get("stream_options") or {}
    require(isinstance(opts, dict), "Invalid stream_options")
    usage = opts.get("include_usage", False)
    require(type(stream) is bool and type(usage) is bool,
            "Invalid streaming options")
    kwargs = data.get("chat_template_kwargs") or {}
    require(isinstance(kwargs, dict), "Invalid chat_template_kwargs")
    kwargs = dict(kwargs)
    # The checkpoint has a single supported generation mode. Validate every
    # spelling so a conflicting nested override cannot be silently ignored.
    reasoning = data.get("reasoning")
    if reasoning is None:
        reasoning = {}
    require(isinstance(reasoning, dict), "Invalid reasoning")
    for value in (data.get("reasoning_effort"), reasoning.get("effort"), kwargs.pop("reasoning_effort", None)):
        require(value in (None, "low", "medium", "high", "xhigh", "max", "persistent"),
                "Thinking is required; use reasoning_effort=high or omit it")
    require(kwargs.pop("enable_thinking", True) is True and data.get("enable_thinking", True) is True
            and reasoning.get("enabled", True) is True, "Thinking is required")
    if "thinking" in data:
        thinking = data["thinking"]
        require(thinking is True or (isinstance(thinking, dict) and thinking.get("type") == "enabled"),
                "Thinking is required; use reasoning_effort=high or omit it")
    if "preserved_thinking" in kwargs:
        require(type(kwargs["preserved_thinking"]) is bool, "Invalid preserved_thinking")
    # The checkpoint otherwise drops earlier reasoning when tools are
    # absent. Respect an explicit opt-out and never reconstruct omitted text.
    kwargs.setdefault("preserved_thinking", True)
    limit = data.get("max_completion_tokens")
    if limit is None:
        limit = data.get("max_tokens", 4096)
    require(type(limit) is int and limit > 0, "Invalid token limit")
    stops = data.get("stop")
    if isinstance(stops, str):
        stops = [stops]
    if stops is None:
        stops = []
    require(isinstance(stops, list) and len(stops) <= 8 and
            all(isinstance(s, str) and 1 <= len(s) <= 256 for s in stops), "Invalid stop strings")
    raw_tools = data.get("tools") or []
    require(isinstance(raw_tools, list) and len(raw_tools) <= 128, "Invalid tools")
    choice = data.get("tool_choice", "auto" if raw_tools else "none")
    if isinstance(choice, dict):
        choice = "auto" if raw_tools else "none"
    elif choice == "required":
        choice = "auto" if raw_tools else "none"
    require(choice in ("none", "auto"), "Unsupported tool_choice")
    schemas = {}
    tools = []
    for tool in raw_tools:
        require(isinstance(tool, dict) and tool.get("type") == "function", "Invalid tool entry")
        f = tool.get("function")
        require(isinstance(f, dict), "Invalid tool function")
        name = f.get("name")
        require(isinstance(name, str) and NAME.fullmatch(name) and name not in schemas,
                "Invalid or duplicate function")
        desc = f.get("description") or ""
        require(isinstance(desc, str), "Invalid function description")
        schema = f.get("parameters")
        if schema is None:
            schema = {"type": "object", "properties": {}}
        require(isinstance(schema, dict), "Expected object parameters")
        validate_schema(schema)
        schemas[name] = schema
        tools.append({"type": "function",
                      "function": {"name": name, "description": desc, "parameters": schema}})
    if choice == "none":
        tools, schemas = [], {}
    images = []
    template = dict(kwargs, reasoning_effort="high", tools=tools,
                    messages=messages(data.get("messages"), images, vision), add_generation_prompt=True)
    return Chat(template, schemas, limit, tuple(stops), stream, usage, images[0] if images else None,
                sampling=sampling(data, chat_api=chat_api))


def byte_alphabet():
    # Invert ByteLevel's printable byte alphabet. Decoding individual BPE
    # tokens to str would lose split CJK / emoji code points.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in visible}
    table.update({chr(256+i): b for i, b in enumerate(b for b in range(256) if b not in visible)})
    return table


class HyCodec:
    def __init__(self, model):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        directory = self.directory = Path(model)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                           extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = json.dumps

        def reject(msg):
            raise Invalid(str(msg))

        env.globals["raise_exception"] = reject
        self.template = env.from_string((directory / "chat_template.jinja").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if not hasattr(self.tokenizer, "encode"):
            self.tokenizer = self.tokenizer.compile()
        self.alphabet = byte_alphabet()
        for idx, token in [(EOS, "<｜hy_end:opensource｜>"), (120029, THINK), (120030, END_THINK)]:
            if self.tokenizer.id_to_token(idx) != token:
                raise RuntimeError("Expected Hy4.1 tokenizer")

    def encode(self, chat):
        from jinja2 import TemplateError
        try:
            text = self.template.render(**chat.template)
        except (TemplateError, TypeError, ValueError) as exc:
            raise Invalid("Invalid chat template input") from exc
        require(text.endswith(THINK), "Expected an open Hy thinking prompt")
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids = list(getattr(encoded, "ids", encoded))
        require(ids and all(0 <= t < 120832 and t not in (120002, 120124) for t in ids)
                and ids.count(120120) == int(chat.image is not None),
                "Unsupported text token")
        return ids

    def history_suffix(self, chat, message):
        # Encode just the new assistant turn. The generation prompt ends
        # with a special token, so BPE cannot merge across this boundary.
        # Use the checkpoint's own markup and JSON serialization, including
        # nested tool arguments, rather than concatenating decoded pieces.
        turn = dict(message)
        if calls := turn.get("tool_calls"):
            turn["tool_calls"] = [
                dict(call, function=dict(call["function"], arguments=loads(call["function"]["arguments"])))
                for call in calls]
        options = dict(reasoning_effort=chat.effort, tools=[],
                       preserved_thinking=chat.template["preserved_thinking"])
        start = self.template.render(messages=[], add_generation_prompt=True, **options)
        full = self.template.render(messages=[turn], add_generation_prompt=False, **options)
        if not full.startswith(start):
            return []
        encoded = self.tokenizer.encode(full[len(start):], add_special_tokens=False)
        ids = list(getattr(encoded, "ids", encoded))
        if any(t in (120002, 120120, 120124) or not 0 <= t < 120832 for t in ids):
            return []
        return ids

    def piece(self, token):
        text = self.tokenizer.id_to_token(token)
        if text is None:
            raise RuntimeError("Invalid target token")
        if token >= 120000:
            return text.encode()
        return bytes(self.alphabet[c] for c in text)
