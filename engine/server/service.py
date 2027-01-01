"""Bounded, loopback-only HTTP/1.1 service for a single target sequence."""
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import h11

from .backend import PROFILES
from .messages import Messages, parse_messages
from .vision import prepare
from .codec import EOS, Invalid, loads, parse, require
from .parser import OutputError, Parser

MAX_HEAD = 64 << 10
MAX_BODY = 16 << 20
MAX_CONNECTIONS = 16


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


_TELEMETRY_PATH = os.environ.get("HY4_TELEMETRY_LOG", "").strip()


def record_telemetry(entry):
    if not _TELEMETRY_PATH:
        return
    try:
        p = Path(_TELEMETRY_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("ab") as fh:
            fh.write(dump(entry) + b"\n")
    except OSError:
        pass


def error(status, message):
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"error": {"message": message, "type": kind, "code": status, "param": None}}


class TooLarge(Exception):
    pass


class HTTP:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.conn = h11.Connection(h11.SERVER, max_incomplete_event_size=MAX_HEAD)
        self.started = self.sse = self.messages = False
        self.last = 0

    async def read(self, max_body=MAX_BODY):
        body = bytearray()
        request = None
        while True:
            event = self.conn.next_event()
            if event is h11.NEED_DATA:
                chunk = await self.reader.read(16384)
                if not chunk:
                    raise ConnectionError("Incomplete request")
                self.conn.receive_data(chunk)
            elif isinstance(event, h11.Request):
                request = event
                self.messages = event.target.split(b"?", 1)[0] == b"/v1/messages"
                headers = dict(event.headers)
                if len(event.target)+sum(len(k)+len(v)+4 for k, v in event.headers) > MAX_HEAD:
                    raise TooLarge
                if int(headers.get(b"content-length", 0)) > max_body:
                    raise TooLarge
                require(b"content-encoding" not in headers and b"expect" not in headers,
                        "Unsupported encoding or Expect header")
            elif isinstance(event, h11.Data):
                if len(event.data)+len(body) > max_body:
                    raise TooLarge
                body.extend(event.data)
            elif isinstance(event, h11.EndOfMessage):
                return request, body
            else:
                raise Invalid("Expected one HTTP request")

    def start(self, status, sse=False):
        mime = b"text/event-stream" if sse else b"application/json"
        headers = [(b"Content-Type", mime+b"; charset=utf-8"), (b"Connection", b"close"),
                   (b"Cache-Control", b"no-cache")]
        if sse:
            headers.append((b"X-Accel-Buffering", b"no"))
        self.started, self.sse = True, sse
        self.writer.write(self.conn.send(h11.Response(status_code=status, headers=headers)))

    async def send(self, data=b"", end=False):
        if data:
            self.writer.write(self.conn.send(h11.Data(data=data)))
        if end:
            self.writer.write(self.conn.send(h11.EndOfMessage()))
        try:
            await asyncio.wait_for(self.writer.drain(), 15)
        except asyncio.TimeoutError as exc:
            raise ConnectionError("Egress deadline") from exc
        self.last = time.monotonic()

    async def event(self, name, end=False, **payload):
        data = dump(dict(type=name, **payload))
        await self.send(b"event: "+name.encode()+b"\ndata: "+data+b"\n\n", end=end)

    async def reply(self, status, obj):
        if self.messages and status >= 400:
            kind = {413: "request_too_large", 429: "rate_limit_error", 503: "overloaded_error"}
            code = kind.get(status, "api_error" if status >= 500 else "invalid_request_error")
            item = dict(type=code, message=obj["error"]["message"])
            if self.sse:
                return await self.event("error", error=item, end=True)
            obj = dict(type="error", error=item)
        if not self.started:
            self.start(status)
        if self.sse:
            await self.send(b"data: "+dump(obj)+b"\n\n", end=True)
        else:
            await self.send(dump(obj), end=True)

    async def probe(self):
        if self.writer.is_closing() or self.reader.exception():
            raise ConnectionError("Disconnected")
        # A read FIN can be shutdown(SHUT_WR). Never commit a non-stream
        # HTTP 200 to probe it before parsing the final model response.
        if self.sse and (self.reader.at_eof() or time.monotonic()-self.last >= 1):
            await self.send(b": alive\n\n")


async def complete(http, worker, codec, model, chat, prompt, reuse, session=b"default", path=b"/v1/chat/completions"):
    base = {"id": "chatcmpl-"+uuid.uuid4().hex, "created": int(time.time()), "model": model}
    parser = Parser(chat)
    messages = Messages(http, model, len(prompt)) if http.messages else None
    truncated = False
    count = cached = 0
    finish = "length"
    t_start = time.monotonic()
    t_first = None
    cancelled = False
    tool_calls = 0

    async def emit(delta, reason=None):
        if messages:
            return await messages.emit(delta)
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        event = dict(base, object="chat.completion.chunk", choices=[choice])
        if chat.usage:
            event["usage"] = None
        await http.send(b"data: "+dump(event)+b"\n\n")

    if chat.stream and not messages:
        http.start(200, sse=True)
        await emit({"role": "assistant"})

    async def consume(hit, ids):
        nonlocal count, cached, finish, truncated, t_first
        cached = hit
        if messages and chat.stream and not http.started:
            await messages.start(hit)
        await http.probe()
        if ids and t_first is None:
            t_first = time.monotonic()
        for token in ids:
            count += 1
            if token == EOS:
                finish = "stop"
                break
            for delta in parser.feed(codec.piece(token)):
                if chat.stream:
                    await emit(delta)
            if parser.stopped:
                # Never publish, cache or bill the remainder of this block.
                finish = "stop"
                return False
            if chat.thinking_budget and count >= chat.thinking_budget and parser.state == "reasoning_content":
                # Cannot force a closing tag into a committed native block.
                truncated = True
                return False
        return True

    reason = finish
    try:
        await worker.run(prompt, chat.limit, reuse, consume, chat.sampling)
        deltas, reason, message = parser.finish(finish)
        tool_calls = len(message.get("tool_calls") or []) if isinstance(message, dict) else 0
        reusable = not truncated and not parser.stopped and (reason == "tool_calls" or parser.state in parser.text)
        if worker.prefix_chunk and reusable and finish == "stop":
            suffix = await asyncio.to_thread(codec.history_suffix, chat, message)
            await worker.cache_history(prompt, suffix, http.probe)
        if messages:
            if chat.stream:
                for delta in deltas:
                    await emit(delta)
            await messages.finish(message, reason, parser.stop_sequence, cached, count)
            return reusable
        usage = {"prompt_tokens": len(prompt), "completion_tokens": count,
                 "total_tokens": len(prompt)+count, "prompt_tokens_details": {"cached_tokens": cached}}
        if not chat.stream:
            choice = {"index": 0, "message": message, "finish_reason": reason}
            await http.reply(200, dict(base, object="chat.completion", choices=[choice], usage=usage))
            return reusable
        for delta in deltas:
            await emit(delta)
        await emit({}, reason)
        if chat.usage:
            event = dict(base, object="chat.completion.chunk", choices=[], usage=usage)
            await http.send(b"data: "+dump(event)+b"\n\n")
        await http.send(b"data: [DONE]\n\n", end=True)
        return reusable
    except BaseException:
        cancelled = True
        raise
    finally:
        t_end = time.monotonic()
        total_ms = round((t_end - t_start) * 1000.0, 1)
        ttft_ms = round((t_first - t_start) * 1000.0, 1) if t_first is not None else None
        dec_s = (t_end - t_first) if t_first is not None else 0.0
        prefill_s = (t_first - t_start) if t_first is not None else 0.0
        new_prompt = max(len(prompt) - cached, 0)
        info = getattr(worker, "info", {}) or {}
        record_telemetry({
            "ts": round(time.time(), 3),
            "endpoint": path.decode("ascii", "replace"),
            "session": session.decode("ascii", "replace"),
            "profile": getattr(worker, "profile", None),
            "lora": info.get("lora"),
            "effort": chat.effort,
            "prompt_tokens": len(prompt),
            "cached_tokens": cached,
            "cache_hit_pct": round(cached * 100.0 / len(prompt), 2) if prompt else 0.0,
            "completion_tokens": count,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "prefill_tok_s": round(new_prompt / prefill_s, 1) if prefill_s > 0.005 else None,
            "decode_tok_s": round(count / dec_s, 1) if dec_s > 0.005 and count > 0 else None,
            "finish_reason": "cancelled" if cancelled else reason,
            "tool_calls": tool_calls,
            "cancelled": cancelled,
        })


class Service:
    def __init__(self, worker, codec, model="Hy4.1-flash-INT4", tower=None, *, allow_profile_morph=False):
        self.allow_profile_morph = allow_profile_morph
        self.tower = tower
        self.worker, self.codec, self.model = worker, codec, model
        self.active = False
        self.domain = None
        self.clients = set()

    async def route(self, http):
        # Allow up to 16 MiB for long-context agent sessions; token count is checked below.
        long_text = not self.worker.vision and self.worker.capacity > 32*1024
        request, body = await asyncio.wait_for(http.read(MAX_BODY if long_text else (4 << 20)), 30)
        path = request.target.split(b"?", 1)[0]
        if request.method == b"OPTIONS":
            http.start(204)
            return await http.send(end=True)
        if request.method == b"GET" and path == b"/v1/models":
            model = {"id": self.model, "object": "model", "owned_by": "tencent", "created": 0}
            return await http.reply(200, {"object": "list", "data": [model]})
        if request.method == b"GET" and path in (b"/health/live", b"/health/ready"):
            ok = path == b"/health/live" or (self.worker.ready and not self.active)
            return await http.reply(200 if ok else 503, {"ok": ok})
        morph = self.allow_profile_morph and path == b"/v1/expert-profile"
        if request.method != b"POST" or not (morph or path in (b"/v1/chat/completions", b"/v1/messages")):
            return await http.reply(404, error(404, "Unknown endpoint"))
        if self.active:
            return await http.reply(429, error(429, "One active sequence; retry later"))
        if not self.worker.ready:
            return await http.reply(503, error(503, "Target unavailable"))
        headers = dict(request.headers)
        mime = headers.get(b"content-type", b"application/json").split(b";", 1)[0]
        require(mime.strip().lower() == b"application/json", "Expected application/json")
        session = headers.get(b"x-hy-session") or b"default"
        require(len(session) <= 128, "Session key too long")
        self.active = True
        try:
            data = loads(body.decode("utf-8"))
            if morph:
                require(b"content-type" in headers and b"origin" not in headers,
                        "Local JSON client required")
                require(isinstance(data, dict) and data.keys() <= {"profile", "expected_epoch"}
                        and data.get("profile") in PROFILES, "Expected a known profile")
                require(getattr(self.worker, "profile", None), "Start with --profile first")
                expected = data.get("expected_epoch", self.worker.epoch)
                require(type(expected) is int and expected >= 0, "Invalid expected_epoch")
                if expected != self.worker.epoch:
                    return await http.reply(409, error(409, "Stale profile epoch"))
                await http.probe()
                if data["profile"] != self.worker.profile:
                    self.domain = None
                result = await self.worker.morph(data["profile"])
                return await http.reply(200, result)
            adapter = parse_messages if http.messages else parse
            chat = await asyncio.to_thread(adapter, data, self.model,
                                           vision=getattr(self.worker, "vision", False))
            if chat.sampling.active:
                require(self.worker.info.get("sampling") is True,
                        "Sampling requires a sampling-capable worker without serial check")
            def cancelled():
                return http.writer.is_closing() or http.reader.exception() is not None
            prompt = await asyncio.to_thread(prepare, chat, self.codec, self.worker.capacity,
                                             self.tower, cancelled)
            require(prompt and len(prompt) < self.worker.capacity, "Context limit exceeded")
            if len(prompt) + chat.limit > self.worker.capacity:
                chat.limit = self.worker.capacity - len(prompt)
            await http.probe()
            # Never match by pad IDs. Both sides retire image turns; no
            # image KV is reusable even by the same session.
            domain = None
            if session and chat.image is None:
                domain = (session, chat.effort, path, getattr(self.worker, "epoch", 0))
            reuse = domain is not None and domain == self.domain
            # A confirmed long-text checkpoint contains only input tiles
            # (plus fully parsed history). Even on disconnect it is safe
            # to match exact IDs, but never inherit a previous domain's tip.
            checkpoint = self.worker.checkpoint
            self.domain = None
            try:
                if await complete(http, self.worker, self.codec, self.model, chat, prompt, reuse, session=session, path=path):
                    self.domain = domain
            finally:
                if self.worker.ready and self.worker.checkpoint != checkpoint:
                    self.domain = domain
        finally:
            self.active = False

    async def connect(self, reader, writer):
        if len(self.clients) >= MAX_CONNECTIONS:
            writer.close()
            return
        self.clients.add(writer)
        http = HTTP(reader, writer)
        try:
            try:
                await self.route(http)
            except TooLarge:
                await http.reply(413, error(413, "Request too large"))
            except (Invalid, UnicodeDecodeError, h11.RemoteProtocolError) as exc:
                print("hy4 400:", repr(exc), file=sys.stderr, flush=True)
                await http.reply(400, error(400, str(exc) if isinstance(exc, Invalid) else "Bad request"))
            except OutputError as exc:
                print("hy4 502:", repr(exc), file=sys.stderr, flush=True)
                await http.reply(502, error(502, f"Malformed model output: {exc}"))
            except asyncio.TimeoutError:
                status = 504 if http.started else 408
                await http.reply(status, error(status, "Deadline exceeded"))
            except (ValueError, RuntimeError, OSError, ImportError, ArithmeticError) as exc:
                if isinstance(exc, ConnectionError):
                    raise
                print("hy4 503:", repr(exc), file=sys.stderr, flush=True)
                await http.reply(503, error(503, "Target unavailable"))
        except (OSError, h11.ProtocolError):
            pass  # Peer left. Worker.run drains before propagating a failed write.
        finally:
            self.clients.discard(writer)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), 2)
            except (OSError, asyncio.TimeoutError):
                writer.transport.abort()

    async def listen(self, port, host="127.0.0.1"):
        return await asyncio.start_server(self.connect, host, port, limit=MAX_HEAD)
