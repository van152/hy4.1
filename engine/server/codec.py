"""Greedy OpenAI subset. The checkpoint owns both BPE and chat framing."""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator, SchemaError

EOS = 120025
THINK = "<think:opensource>"
END_THINK = "</think:opensource>"
NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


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
    require(isinstance(raw, list) and 0 < len(raw) <= 256, "Expected 1..256 messages")
    pending, seen = set(), set()
    for i, m in enumerate(raw):
        require(isinstance(m, dict), "Invalid message")
        role = m.get("role")
        require(role in ("user", "assistant", "tool", "system"), "Unknown role")
        extra = ""
        if role == "assistant":
            extra = "reasoning reasoning_content tool_calls"
        elif role == "tool":
            extra = "tool_call_id"
        fields(m, "role content " + extra)
        require(role != "system" or i == 0, "System message must be first")
        if role == "tool":
            key = m.get("tool_call_id")
            require(isinstance(key, str) and key in pending, "Unmatched tool response")
            pending.remove(key)
        else:
            require(not pending, "Missing tool response")
        content = m.get("content")
        if isinstance(content, list):
            has_image = False
            for j, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    require(vision, "Images disabled on text-only worker")
                    require(role == "user" and not images, "Expected one user image")
                    from .vision import image_bytes
                    images.append(image_bytes(part))
                    content[j] = {"type": "image"}
                    has_image = True
                else:
                    fields(part, "type text")
                    require(part.get("type") == "text" and isinstance(part.get("text"), str),
                            "Invalid text part")
            if has_image:
                continue
            m["content"] = content = "".join(p["text"] for p in content)
        if role == "assistant":
            for k in ("reasoning", "reasoning_content"):
                require(m.get(k) is None or isinstance(m[k], str), "Invalid reasoning history")
            calls = m.get("tool_calls")
            if calls is None:
                calls = []
            require(isinstance(calls, list) and len(calls) <= 64, "Invalid tool_calls")
            if calls and content is None:
                m["content"] = content = ""
            for call in calls:
                fields(call, "id type function")
                key, f = call.get("id"), call.get("function")
                require(call.get("type") == "function" and isinstance(key, str) and
                        key.strip() and key not in seen, "Invalid or reused tool call id or type")
                pending.add(key)
                seen.add(key)
                fields(f, "name arguments")
                require(isinstance(f.get("name"), str) and NAME.fullmatch(f["name"]),
                        "Invalid tool name")
                args = f.get("arguments")
                if isinstance(args, str):
                    args = loads(args)
                require(isinstance(args, dict), "Tool arguments must encode an object")
                f["arguments"] = args
        require(isinstance(content, str), "Message content must be text")
    require(not pending and raw[-1]["role"] in ("user", "tool"),
            "Expected a final user or tool message")
    return raw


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

    @property
    def effort(self):
        return self.template["reasoning_effort"]


def validate_schema(schema):
    # Do not let a request resolve arbitrary files or URLs, directly or via
    # nested schemas. Only self-contained, reference-free schemas are supported.
    def check(node):
        if isinstance(node, dict):
            require(not (node.keys() & {"$ref", "$dynamicRef", "$recursiveRef"}),
                    "Tool schema references are unsupported")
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


def parse(data, model, *, vision=True):
    fields(data, "model messages tools tool_choice reasoning_effort chat_template_kwargs "
                 "max_completion_tokens max_tokens stop stream stream_options n temperature")
    require(data.get("model") == model, "Unknown model")
    require(type(data.get("n", 1)) is int and data.get("n", 1) == 1, "Only n=1 is supported")
    temp = data.get("temperature", 0)
    require(type(temp) in (float, int) and temp == 0, "Only greedy temperature=0 is supported")
    stream = data.get("stream", False)
    opts = data.get("stream_options", {})
    fields(opts, "include_usage")
    usage = opts.get("include_usage", False)
    require(type(stream) is bool and type(usage) is bool and (stream or not opts),
            "Invalid streaming options")
    kwargs = data.get("chat_template_kwargs", {})
    fields(kwargs, "reasoning_effort preserved_thinking")
    effort = data.get("reasoning_effort", kwargs.get("reasoning_effort", "high"))
    require(effort in ("high", "no_think") and kwargs.get("reasoning_effort", effort) == effort,
            "Use one consistent reasoning_effort: high or no_think")
    require(type(kwargs.get("preserved_thinking", False)) is bool, "Invalid preserved_thinking")
    limit = data.get("max_completion_tokens", data.get("max_tokens", 128))
    require(type(limit) is int and limit > 0 and type(data.get("max_tokens", limit)) is int
            and data.get("max_tokens", limit) == limit, "Invalid or conflicting token limits")
    stops = data.get("stop")
    if isinstance(stops, str):
        stops = [stops]
    if stops is None:
        stops = []
    require(isinstance(stops, list) and len(stops) <= 4 and
            all(isinstance(s, str) and 1 <= len(s) <= 256 for s in stops), "Invalid stop strings")
    tools = data.get("tools", [])
    require(isinstance(tools, list) and len(tools) <= 64, "Invalid tools")
    choice = data.get("tool_choice", "auto" if tools else "none")
    require(choice == "none" or (choice == "auto" and tools), "Unsupported tool_choice")
    schemas = {}
    for tool in tools:
        fields(tool, "type function")
        f = tool.get("function")
        fields(f, "name description parameters strict")
        name = f.get("name")
        require(tool.get("type") == "function" and isinstance(name, str) and
                NAME.fullmatch(name) and name not in schemas, "Invalid or duplicate function")
        require(f.get("strict", False) is False and isinstance(f.get("description", ""), str),
                "Only non-strict functions are supported")
        schema = f.get("parameters", {})
        require(isinstance(schema, dict) and schema.get("type", "object") == "object"
                and isinstance(schema.get("properties", {}), dict)
                and all(isinstance(v, dict) for v in schema.get("properties", {}).values())
                and isinstance(schema.get("required", []), list)
                and all(isinstance(k, str) for k in schema.get("required", [])),
                "Expected object parameters")
        validate_schema(schema)
        schemas[name] = schema
    if choice == "none":
        tools, schemas = [], {}
    images = []
    template = dict(kwargs, reasoning_effort=effort, tools=tools,
                    messages=messages(data.get("messages"), images, vision), add_generation_prompt=True)
    return Chat(template, schemas, limit, tuple(stops), stream, usage, images[0] if images else None)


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
        expected = THINK if chat.effort == "high" else THINK+END_THINK
        require(text.endswith(expected), "Missing Hy generation prompt")
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids = list(getattr(encoded, "ids", encoded))
        require(ids and all(0 <= t < 120832 and t not in (120002, 120124) for t in ids)
                and ids.count(120120) == int(chat.image is not None),
                "Unsupported text token")
        return ids

    def piece(self, token):
        text = self.tokenizer.id_to_token(token)
        if text is None:
            raise RuntimeError("Invalid target token")
        if token >= 120000:
            return text.encode()
        return bytes(self.alphabet[c] for c in text)
