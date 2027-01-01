"""Messages adapter for the local model, not Anthropic authentication."""
import hmac
import json
import secrets
import uuid

from .codec import fields, parse, require


# Process-local provenance only. Do not accept foreign signatures or imply
# that Hy4 reasoning was signed by a hosted provider.
_KEY = secrets.token_bytes(32)


def signature(text):
    return "hy4:"+hmac.digest(_KEY, text.encode(), "sha256").hex()


def text_content(value):
    if isinstance(value, str):
        return value
    require(isinstance(value, list), "Expected text content")
    for item in value:
        fields(item, "type text")
        require(item.get("type") == "text" and isinstance(item.get("text"), str),
                "Expected text block")
    return "".join(item["text"] for item in value)


def history(raw):
    require(isinstance(raw, list) and 0 < len(raw) <= 256, "Invalid messages")
    for message in raw:
        fields(message, "role content")
        role, blocks = message.get("role"), message.get("content")
        require(role in ("user", "assistant"), "Invalid Messages role")
        if isinstance(blocks, str):
            yield message
            continue
        require(isinstance(blocks, list) and blocks, "Expected content blocks")
        parts, calls = [], []
        reasoning = None
        for i, block in enumerate(blocks):
            require(isinstance(block, dict), "Invalid content block")
            kind = block.get("type")
            if kind == "thinking":
                fields(block, "type thinking signature")
                reasoning = block.get("thinking")
                sig = block.get("signature")
                require(role == "assistant" and i == 0 and isinstance(reasoning, str)
                        and isinstance(sig, str) and sig.isascii()
                        and hmac.compare_digest(signature(reasoning), sig),
                        "Expected an unmodified Hy4 thinking block")
            elif kind == "tool_use":
                fields(block, "type id name input")
                require(role == "assistant" and isinstance(block.get("input"), dict),
                        "Expected assistant tool_use")
                calls.append(dict(type="function", id=block.get("id"),
                                  function=dict(name=block.get("name"), arguments=block["input"])))
            elif kind == "tool_result":
                fields(block, "type tool_use_id content is_error")
                failed = block.get("is_error", False)
                require(role == "user" and not parts and type(failed) is bool,
                        "Tool results must precede other user content")
                text = text_content(block.get("content", ""))
                yield dict(role="tool", tool_call_id=block.get("tool_use_id"),
                           content=("Tool error: " if failed else "")+text)
            elif kind == "image":
                fields(block, "type source")
                source = block.get("source")
                fields(source, "type media_type data")
                require(role == "user" and source.get("type") == "base64" and
                        source.get("media_type") in ("image/png", "image/jpeg") and
                        isinstance(source.get("data"), str), "Expected base64 user image")
                url = "data:"+source["media_type"]+";base64,"+source["data"]
                parts.append(dict(type="image_url", image_url=dict(url=url)))
            else:
                require(kind == "text" and not calls, "Unsupported block type or order")
                parts.append(block)
        if role == "assistant":
            require(parts or calls, "Missing assistant response")
            yield dict(role=role, content=parts, tool_calls=calls, reasoning_content=reasoning)
        elif parts:
            yield dict(role=role, content=parts)


def parse_messages(data, model, *, vision=True):
    fields(data, "model system messages tools tool_choice max_tokens stop_sequences "
                 "temperature top_p repetition_penalty presence_penalty seed stream thinking")
    messages = []
    if "system" in data:
        messages.append(dict(role="system", content=text_content(data["system"])))
    messages.extend(history(data.get("messages")))
    tools = data.get("tools", [])
    require(isinstance(tools, list), "Invalid tools")
    functions = []
    for tool in tools:
        fields(tool, "name description input_schema")
        fn = dict(name=tool.get("name"), parameters=tool.get("input_schema"),
                  description=tool.get("description", ""))
        functions.append(dict(type="function", function=fn))
    choice = data.get("tool_choice", {"type": "auto" if tools else "none"})
    fields(choice, "type")
    thinking = data.get("thinking", {"type": "disabled"})
    fields(thinking, "type budget_tokens")
    mode = thinking.get("type")
    budget = thinking.get("budget_tokens")
    limit = data.get("max_tokens")
    stops = data.get("stop_sequences", [])
    require(type(limit) is int and isinstance(stops, list), "Expected max_tokens and list stops")
    require((mode == "disabled" and "budget_tokens" not in thinking) or
            (mode == "enabled" and type(budget) is int and 0 < budget < limit),
            "Invalid thinking mode or budget")
    chat = parse(dict(model=data.get("model"), messages=messages, max_tokens=limit,
                      tools=functions, tool_choice=choice.get("type"), stop=stops,
                      temperature=data.get("temperature"), top_p=data.get("top_p"),
                      repetition_penalty=data.get("repetition_penalty"),
                      presence_penalty=data.get("presence_penalty"), seed=data.get("seed"),
                      stream=data.get("stream", False),
                      reasoning_effort="high" if budget else "no_think"), model, vision=vision, chat_api=False)
    chat.thinking_budget = budget
    return chat


def blocks(message):
    if text := message.get("reasoning_content"):
        yield dict(type="thinking", thinking=text, signature=signature(text))
    if text := message["content"]:
        yield dict(type="text", text=text)
    for call in message.get("tool_calls", []):
        fn = call["function"]
        yield dict(type="tool_use", id=call["id"], name=fn["name"], input=json.loads(fn["arguments"]))


class Messages:
    def __init__(self, http, model, prompt_rows):
        self.http, self.rows = http, prompt_rows
        self.base = dict(id="msg_"+uuid.uuid4().hex, type="message", model=model, role="assistant")
        self.kind = None
        self.index = -1
        self.thinking = []

    def usage(self, hit, count):
        return dict(input_tokens=self.rows-hit, cache_read_input_tokens=hit,
                    cache_creation_input_tokens=0, output_tokens=count)

    async def start(self, hit):
        self.http.start(200, sse=True)
        msg = dict(self.base, content=[], stop_reason=None, stop_sequence=None,
                   usage=self.usage(hit, 0))
        await self.http.event("message_start", message=msg)

    async def close_block(self):
        if self.kind == "thinking":
            delta = dict(type="signature_delta", signature=signature("".join(self.thinking)))
            await self.http.event("content_block_delta", index=self.index, delta=delta)
        if self.kind:
            await self.http.event("content_block_stop", index=self.index)
            self.kind = None

    async def emit(self, part):
        if "tool_calls" in part:
            return  # Emit validated objects from the terminal message only.
        kind = "thinking" if "reasoning_content" in part else "text"
        text = part.get("reasoning_content", part.get("content"))
        if kind == "thinking":
            self.thinking.append(text)
        if self.kind != kind:
            await self.close_block()
            self.kind = kind
            self.index += 1
            await self.http.event("content_block_start", index=self.index,
                                  content_block={"type": kind, kind: ""})
        await self.http.event("content_block_delta", index=self.index,
                              delta={"type": kind+"_delta", kind: text})

    async def finish(self, message, reason, sequence, hit, count):
        end = "stop_sequence" if sequence else {
            "stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}[reason]
        delta = dict(stop_reason=end, stop_sequence=sequence)
        if not self.http.sse:
            await self.http.reply(200, dict(self.base, content=list(blocks(message)),
                                            usage=self.usage(hit, count), **delta))
            return
        await self.close_block()
        for call in message.get("tool_calls", []):
            self.index += 1
            fn = call["function"]
            start = dict(type="tool_use", id=call["id"], name=fn["name"], input={})
            await self.http.event("content_block_start", index=self.index, content_block=start)
            part = dict(type="input_json_delta", partial_json=fn["arguments"])
            await self.http.event("content_block_delta", index=self.index, delta=part)
            await self.http.event("content_block_stop", index=self.index)
        await self.http.event("message_delta", delta=delta, usage=dict(output_tokens=count))
        await self.http.event("message_stop", end=True)
