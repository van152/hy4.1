"""Incremental Hy v4 output grammar; input chunks need not align to tokens."""
import codecs
import json
import uuid

from jsonschema import Draft202012Validator

from .codec import END_THINK, Invalid, loads

CALLS = "<tool_calls:opensource>"
CALL = "<tool_call:opensource>"
KEY = "<arg_key:opensource>"
VALUE = "<arg_value:opensource>"
END_CALLS, END_CALL, END_KEY, END_VALUE = (s.replace("<", "</") for s in (CALLS, CALL, KEY, VALUE))


class OutputError(ValueError):
    """Malformed model output, not a reason to execute a partial call."""


def split(text, markers, final=False):
    """Leftmost match (shortest on ties), independent of token boundaries."""
    found = [(p, marker) for marker in markers if (p := text.find(marker)) >= 0]
    n = 0
    if not final:
        for marker in markers:
            for i in range(min(len(marker)-1, len(text)), n, -1):
                if text.endswith(marker[:i]):
                    n = i
                    break
    if found:
        p, marker = min(found)
        if p <= len(text)-n:
            return text[:p], marker, text[p+len(marker):]
    return (text[:-n], None, text[-n:]) if n else (text, None, "")


def argument(text, spec):
    kind = spec.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if "string" in kinds:
        return text
    try:
        obj = loads(text)
    except Invalid as exc:
        if not kind:
            return text
        raise OutputError("Malformed tool argument") from exc
    types = {str: "string", bool: "boolean", int: "integer", float: "number",
             list: "array", dict: "object", type(None): "null"}
    if kind and types[type(obj)] not in kinds and not (type(obj) is int and "number" in kinds):
        raise OutputError("Tool argument type mismatch")
    return obj


class Parser:
    markers = {"reasoning_content": (END_THINK,), "calls": (CALL, END_CALLS),
               "name": (KEY, END_CALL), "key": (END_KEY,), "before_value": (VALUE,),
               "value": (END_VALUE,), "between": (KEY, END_CALL), "closed": ()}

    def __init__(self, chat):
        self.state = "reasoning_content" if chat.effort == "high" else "content"
        self.schemas = chat.schemas
        self.stops = chat.stops
        self.stop_sequence = None
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.stop_tail = self.tail = self.field = ""
        self.text = {"content": [], "reasoning_content": []}
        self.calls = []

    @property
    def stopped(self):
        return self.stop_sequence is not None

    def _marker(self, marker):
        field, self.field = self.field, ""
        if marker == END_THINK:
            self.state = "content"
        elif marker == CALLS:
            self.state = "calls"
        elif marker == CALL:
            self.state = "name"
        elif marker == END_CALLS:
            if not self.calls:
                raise OutputError("Empty tool envelope")
            self.state = "closed"
        elif marker in (KEY, END_CALL):
            if self.state == "name":
                name = field.strip()
                if name not in self.schemas or len(self.calls) >= 64:
                    raise OutputError("Unknown or excessive tool calls")
                self.schema = self.schemas[name]
                self.keys = set()
                call = {"id": "call_"+uuid.uuid4().hex, "type": "function",
                        "function": {"name": name, "arguments": ""}}
                self.calls.append(call)
            if marker == KEY:
                self.state = "key"
            else:
                if not self.keys.issuperset(self.schema.get("required", [])):
                    raise OutputError("Missing required tool argument")
                self.calls[-1]["function"]["arguments"] += "}" if self.keys else "{}"
                self.state = "calls"
        elif marker == END_KEY:
            if not field or field in self.keys or (self.schema.get("additionalProperties") is False
                                                   and field not in self.schema.get("properties", {})):
                raise OutputError("Invalid argument name")
            self.key = field
            self.state = "before_value"
        elif marker == VALUE:
            self.state = "value"
        elif marker == END_VALUE:
            spec = self.schema.get("properties", {}).get(self.key, {})
            value = argument(field, spec)
            pair = json.dumps({self.key: value}, ensure_ascii=False, separators=(",", ":"))
            part = ("," if self.keys else "{")+pair[1:-1]
            if len(part.encode()) + len(self.calls[-1]["function"]["arguments"].encode()) > 65535:
                raise OutputError("Arguments too large")
            self.calls[-1]["function"]["arguments"] += part
            self.keys.add(self.key)
            self.state = "between"

    def _consume(self, text, final):
        text = self.tail+text
        self.tail = ""
        deltas = []
        while text:
            if self.state == "content":
                tags = (CALLS,) if self.schemas else ()
            else:
                tags = self.markers[self.state]
            piece, marker, rest = split(text, tags, final)
            if self.state in self.text:
                if piece:
                    self.text[self.state].append(piece)
                    deltas.append({self.state: piece})
            elif self.state in ("name", "key", "value"):
                self.field += piece
                if len(self.field) > 65536:
                    raise OutputError("Tool field too large")
            elif piece.strip():
                raise OutputError("Unexpected text in tool envelope")
            if not marker:
                self.tail = rest
                break
            self._marker(marker)
            text = rest
        return deltas

    def feed(self, chunk):
        if self.stopped:
            return []
        text = self.stop_tail+self.decoder.decode(chunk)
        part, stop, self.stop_tail = split(text, self.stops)
        self.stop_sequence = stop
        return self._consume(part, False)

    def finish(self, reason):
        text = "" if self.stopped else self.stop_tail+self.decoder.decode(b"", final=True)
        if not self.stopped:
            text, self.stop_sequence, _ = split(text, self.stops, final=True)
        # A truncated structural tag (e.g. half of the next CALL) is not
        # stray model text. Only flush literal suffixes in visible text;
        # natural EOS still validates the complete envelope.
        truncated = self.stopped or reason == "length"
        deltas = self._consume(text, not truncated)
        if truncated and self.state in self.text and self.tail:
            deltas.extend(self._consume("", True))
        if self.stopped:
            reason = "stop"
        elif reason == "stop" and self.state == "closed":
            # No observable call (even a name or a valid sibling) until the
            # entire bounded envelope is valid and native completion fenced.
            for call in self.calls:
                fn = call["function"]
                try:
                    args = loads(fn["arguments"])
                except Invalid as exc:
                    raise OutputError("Invalid tool input") from exc
                if not Draft202012Validator(self.schemas[fn["name"]]).is_valid(args):
                    raise OutputError("Tool input violates its schema")
            deltas.append({"tool_calls": [dict(call, index=i) for i, call in enumerate(self.calls)]})
            reason = "tool_calls"
        elif reason == "stop" and self.state not in self.text:
            raise OutputError("Unclosed tool envelope")
        message = {"role": "assistant", "content": "".join(self.text["content"])}
        if self.text["reasoning_content"]:
            message["reasoning_content"] = "".join(self.text["reasoning_content"])
        if reason == "tool_calls":
            message["tool_calls"] = self.calls
            if not message["content"]:
                message["content"] = None
        return deltas, reason, message
