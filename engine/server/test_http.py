"""Run python -m unittest discover -s engine/server from the repository root.
Optional HY4_TEST_MODEL points at the tokenizer/template directory. To test
the native pipe too, set HY4_TEST_CPU to test_decode from make -C engine/target
cpu-check or the equivalent C++17 Windows build. The image test uses CPU
torch, Pillow, numpy and a fake tower. HY4_TEST_SDK=1 enables local loopback
calls using the openai and anthropic packages. No test needs a GPU.
"""
import asyncio
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import unittest

from engine.server.backend import Worker
from engine.server.codec import END_THINK, EOS, HyCodec
from engine.server.service import MAX_BODY, Service
from engine.server.test_codec import ARGS, MULTI, request, tools


class ByteCodec:
    def encode(self, chat):
        return list(chat.template["messages"][-1]["content"].encode())

    def piece(self, token):
        return bytes([token])


class Scripted:
    """Each byte is one committed token. Suspend at a real append boundary."""
    ready = True
    capacity = 4096

    def __init__(self):
        self.text = "hello"
        self.block = 1
        self.calls = self.cancelled = 0
        self.waiting = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()
        self.drained = asyncio.Event()

    async def run(self, prompt, limit, reuse, consume):
        self.calls += 1
        try:
            self.waiting.set()
            await self.resume.wait()
            await consume(0, [])
            ids = [*self.text.encode(), EOS][:limit]
            for i in range(0, len(ids), self.block):
                if not await consume(0, ids[i:i+self.block]):
                    self.cancelled += 1
                    return
                await asyncio.sleep(0)
        except ConnectionError:
            self.cancelled += 1
            raise
        finally:
            self.drained.set()


def pipe_worker():
    # CPU protocol peer for the real asyncio subprocess adapter.
    tip = []
    print('{"capacity":4096,"profile":"global","profile_epoch":0,"expert_slots":[1265,4339,15388]}')
    epoch = 0
    print("ready 4096")
    for line in sys.stdin:
        if line.startswith("profile "):
            _, name, expected = line.split()
            assert int(expected) == epoch
            tip = []
            if name == "code":
                return  # Pipe lost after accepting the request; outcome unknown.
            if name == "math":
                print("profile-error", name, epoch)
            elif name == "en":
                print("profile-error", name, epoch+1)
            elif name == "zh":
                print("profile", name, epoch+1, 1266, 1)
            else:
                epoch += 1
                print("profile", name, epoch + (name == "chat"), 30, 150)
            continue
        limit, reuse, *prompt = map(int, line.split())
        n = 0
        while reuse and n+1 < len(prompt) and n < len(tip) and prompt[n] == tip[n]:
            n += 1
        print("begin", n)
        tip = []
        output = [65, 66, EOS][:limit]
        empty = [[]]*((len(prompt)-n-1)//8)
        for block in empty+[output[:1]]+([output[1:]] if len(output) > 1 else []):
            print("block", *block)
            if input() == "cancel":
                break
        else:
            tip = prompt+output[:-1]
        print("done", len(tip))


def events(data):
    frames = data.decode().split("\n\n")
    assert not frames.pop()
    values = [s.removeprefix("data: ") for s in frames if not s.startswith(":")]
    assert values.pop() == "[DONE]"
    return [json.loads(s) for s in values]


def named_events(data):
    frames = []
    for item in data.decode().strip().split("\n\n"):
        if item.startswith(":"):
            continue
        name, body = item.splitlines()
        frame = json.loads(body.removeprefix("data: "))
        assert name == "event: "+frame["type"]
        frames.append(frame)
    return frames


class HTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = Scripted()
        self.app = Service(self.worker, ByteCodec(), "hy")
        self.server = await self.app.listen(0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.worker.resume.set()
        self.server.close()
        await self.server.wait_closed()
        for writer in list(self.app.clients):
            writer.close()

    async def send(self, data=None, path="/v1/chat/completions", session=None, half_close=False):
        def send():
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=6)
            try:
                headers = {"Content-Type": "application/json"}
                if session:
                    headers["X-Hy-Session"] = session
                body = json.dumps(data).encode() if isinstance(data, dict) else data
                conn.request("GET" if body is None else "POST", path, body, headers)
                if half_close:
                    conn.sock.shutdown(socket.SHUT_WR)
                with conn.getresponse() as resp:
                    return resp.status, resp.getheader("Content-Type"), resp.read()
            finally:
                conn.close()
        return await asyncio.to_thread(send)

    async def test_admission(self):
        status, _, body = await self.send(path="/v1/models")
        self.assertEqual((status, json.loads(body)["data"][0]["id"]), (200, "hy"))
        self.assertEqual((await self.send(path="/missing"))[0], 404)
        for bad in (b"\xff", b"{", request(stream=True, temperature=.2),
                    request(stream=True, max_tokens=4096), request(stream=True, model="x")):
            status, mime, body = await self.send(bad)
            self.assertEqual(status, 400)
            self.assertIn("application/json", mime)
            self.assertIn("error", json.loads(body))
        self.worker.ready = False
        self.assertEqual((await self.send(request(stream=True)))[0], 503)
        self.assertEqual(self.worker.calls, 0)

    async def test_body_limit_before_upload(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: "+
                     str(MAX_BODY+1).encode()+b"\r\n\r\n")
        self.assertIn(b" 413 ", await asyncio.wait_for(reader.readline(), 3))
        writer.close()
        await writer.wait_closed()
        self.assertFalse(self.worker.calls)

    async def test_stream_and_json(self):
        self.worker.text = "原因🙂"+END_THINK+"正文"+MULTI
        options = dict(tools=tools(), max_completion_tokens=2048)
        status, mime, wire = await self.send(request(stream=True, stream_options={"include_usage": True},
                                                     **options))
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", mime)
        frames = events(wire)
        self.assertEqual(len({(f["id"], f["model"], f["created"]) for f in frames}), 1)
        self.assertTrue(all(f["object"] == "chat.completion.chunk" for f in frames))
        self.assertEqual(frames[-1]["choices"], [])
        self.assertEqual(frames[-1]["usage"]["completion_tokens"], len(self.worker.text.encode())+1)
        choices = [f["choices"][0] for f in frames[:-1]]
        self.assertEqual(choices[0]["delta"], {"role": "assistant"})
        self.assertTrue(all(c["finish_reason"] is None for c in choices[:-1]))
        self.assertEqual(choices[-1], {"index": 0, "finish_reason": "tool_calls", "delta": {}})
        status, _, raw = await self.send(request(**options))
        full = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(full["object"], "chat.completion")
        self.assertEqual(full["usage"], frames[-1]["usage"])
        msg = full["choices"][0]["message"]
        self.assertEqual(full["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), ARGS)
        for k in ("reasoning_content", "content"):
            self.assertEqual("".join(c["delta"].get(k, "") for c in choices), msg[k])
        for i in range(2):
            parts = [p for c in choices for p in c["delta"].get("tool_calls", []) if p["index"] == i]
            self.assertEqual("".join(p["function"]["arguments"] for p in parts),
                             msg["tool_calls"][i]["function"]["arguments"])

    async def test_length_stop_and_half_close(self):
        self.worker.text = "a✓ENDtail"
        self.worker.block = 8
        params = dict(reasoning_effort="no_think")
        status, _, raw = await self.send(request(stop=["END"], **params), half_close=True)
        out = json.loads(raw)
        self.assertEqual((status, out["choices"][0]["message"]["content"]), (200, "a✓"))
        self.assertEqual(out["usage"]["completion_tokens"], len("a✓END".encode()))
        self.assertEqual(self.worker.cancelled, 1)
        status, _, wire = await self.send(request(max_tokens=4, stream=True, **params), half_close=True)
        stream = events(wire)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"], "length")
        self.assertEqual(stream[1]["choices"][0]["delta"]["content"], "a")
        self.assertNotIn("usage", stream[-1])

    async def test_disconnect_during_prefill(self):
        self.worker.resume.clear()
        self.worker.text = "a"*300
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        body = json.dumps(request(stream=True, max_tokens=300)).encode()
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: "+
                     str(len(body)).encode()+b"\r\n\r\n"+body)
        await asyncio.wait_for(self.worker.waiting.wait(), 3)
        self.assertIn(b"assistant", await asyncio.wait_for(reader.readuntil(b"assistant"), 3))
        self.assertEqual((await self.send(request()))[0], 429)
        self.assertEqual((await self.send(path="/v1/models"))[0], 200)
        writer.close()
        await writer.wait_closed()
        self.worker.resume.set()
        await asyncio.wait_for(self.worker.drained.wait(), 4)
        self.assertEqual(self.worker.cancelled, 1)
        self.assertFalse(self.app.active)
        self.assertEqual((await self.send(request()))[0], 200)

    async def test_malformed_tool_no_success(self):
        self.worker.text = END_THINK+"<tool_calls:opensource>"
        self.assertEqual((await self.send(request(tools=tools())))[0], 502)
        _, _, body = await self.send(request(stream=True, tools=tools()))
        self.assertIn(b'"error"', body)
        self.assertNotIn(b"[DONE]", body)

    async def test_profile_boundary(self):
        path = "/v1/expert-profile"
        self.assertEqual((await self.send({"profile": "code"}, path))[0], 404)
        self.app.allow_profile_morph = True
        self.assertEqual((await self.send({"profile": "code"}, path))[0], 400)
        cmd = [sys.executable, "-u", "-m", "engine.server.test_http", "--worker"]
        worker = await Worker.launch(cmd, 4096)
        self.addAsyncCleanup(worker.close)
        self.app.worker = worker
        for data in ({"profile": "../bad"}, {"profile": []}, {"profile": "zh", "other": 0}):
            self.assertEqual((await self.send(data, path))[0], 400)

        async def cached():
            data = request(messages=[dict(role="user", content="hello")], reasoning_effort="no_think")
            status, _, raw = await self.send(data, session="trusted")
            self.assertEqual(status, 200)
            return json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"]

        self.assertEqual(await cached(), 0)
        self.assertEqual(await cached(), 4)
        for bad in (False, -1, 0.0, "0"):
            self.assertEqual((await self.send({"profile": "code", "expected_epoch": bad}, path))[0], 400)
        self.assertEqual((await self.send({"profile": "code", "expected_epoch": 1}, path))[0], 409)
        self.assertEqual(await cached(), 4)
        status, _, raw = await self.send({"profile": "code_zh", "expected_epoch": 0}, path)
        self.assertEqual((status, json.loads(raw)),
                         (200, dict(profile="code_zh", epoch=1, swaps=[30, 150])))
        self.assertEqual(await cached(), 0)
        _, _, raw = await self.send({"profile": "code_zh"}, path)
        self.assertEqual(json.loads(raw), dict(profile="code_zh", epoch=1, swaps=[0, 0]))
        self.assertEqual(await cached(), 4)
        self.assertEqual((await self.send({"profile": "math"}, path))[0], 503)
        self.assertEqual((worker.profile, worker.epoch, worker.ready), ("code_zh", 1, True))
        self.assertEqual(await cached(), 0)
        self.assertEqual((await self.send({"profile": "chat"}, path))[0], 503)
        self.assertFalse(worker.ready)
        self.assertEqual(worker.epoch, 1)

    async def test_bad_profile_ack_retires_pipe(self):
        for name in ("zh", "en", "code"):
            with self.subTest(name=name):
                cmd = [sys.executable, "-u", "-m", "engine.server.test_http", "--worker"]
                worker = await Worker.launch(cmd, 4096)
                self.addAsyncCleanup(worker.close)
                with self.assertRaises(RuntimeError):
                    await worker.morph(name)
                self.assertFalse(worker.ready)
                self.assertEqual((worker.profile, worker.epoch), ("global", 0))
                self.assertIsNotNone(worker.proc.returncode)

    async def test_cancelled_profile_ack_retires_pipe(self):
        cmd = [sys.executable, "-u", "-m", "engine.server.test_http", "--worker"]
        worker = await Worker.launch(cmd, 4096)
        self.addAsyncCleanup(worker.close)
        sent = asyncio.Event()

        async def hold_ack():
            sent.set()
            await asyncio.Future()

        worker._read = hold_ack
        task = asyncio.create_task(worker.morph("code_zh"))
        await asyncio.wait_for(sent.wait(), 3)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(worker.ready)
        self.assertIsNotNone(worker.proc.returncode)
        with self.assertRaises(RuntimeError):
            await worker.morph("global")

    async def test_profile_blocks_both_apis(self):
        self.app.allow_profile_morph = True
        self.worker.profile, self.worker.epoch = "code", 0
        self.worker.resume.clear()

        async def paused(name):
            self.worker.waiting.set()
            await self.worker.resume.wait()
            self.worker.profile, self.worker.epoch = name, 1
            return dict(profile=name, epoch=1, swaps=[3, 5])

        self.worker.morph = paused
        path = "/v1/expert-profile"
        task = asyncio.create_task(self.send({"profile": "zh"}, path))
        try:
            await asyncio.wait_for(self.worker.waiting.wait(), 3)
            for endpoint in ("/v1/chat/completions", "/v1/messages", path):
                status, _, raw = await self.send({}, endpoint)
                self.assertEqual(status, 429)
                if endpoint == "/v1/messages":
                    self.assertEqual(json.loads(raw)["error"]["type"], "rate_limit_error")
            self.assertEqual((await self.send(path="/health/ready"))[0], 503)
            self.assertEqual((await self.send(path="/health/live"))[0], 200)
            self.assertEqual(self.worker.calls, 0)
        finally:
            self.worker.resume.set()
            status, _, _ = await task
        self.assertEqual(status, 200)
        self.assertEqual((await self.send(path="/health/ready"))[0], 200)

    async def test_profile_busy(self):
        self.app.allow_profile_morph = True
        self.worker.resume.clear()
        task = asyncio.create_task(self.send(request()))
        await asyncio.wait_for(self.worker.waiting.wait(), 3)
        try:
            status, _, _ = await self.send({"profile": "zh"}, "/v1/expert-profile")
            self.assertEqual(status, 429)
        finally:
            self.worker.resume.set()
            await task

    async def test_worker_reuse_and_drain(self):
        cmd = [sys.executable, "-u", "-m", "engine.server.test_http", "--worker"]
        worker = await Worker.launch(cmd, 4096)
        self.addAsyncCleanup(worker.close)
        self.app.worker = worker

        async def run(text, key="a", effort="no_think", **kwargs):
            data = request(messages=[dict(role="user", content=text)], reasoning_effort=effort, **kwargs)
            status, _, raw = await self.send(data, session=key)
            self.assertEqual(status, 200)
            return json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"]

        self.assertEqual(await run("hello"), 0)
        self.assertEqual(await run("helloAB?"), 7)
        self.assertEqual(await run("helloAB?", key="b"), 0)
        self.assertEqual(await run("helloAB?", key="b", effort="high"), 0)
        self.assertEqual(await run("hello", key=None), 0)
        self.assertEqual(await run("helloAB", key=None), 0)
        self.assertEqual(await run("hello", stop="A"), 0)
        self.assertEqual(await run("helloAB"), 0)

        # Same IDs, same session and effort, different API: cold first, then
        # report the exact native hit rather than charging the prompt twice.
        for hit in (0, 7):
            params = request(messages=[dict(role="user", content="helloAB?")], max_tokens=4, stream=True)
            status, _, raw = await self.send(params, "/v1/messages", session="a")
            self.assertEqual(status, 200)
            frames = named_events(raw)
            usage = frames[0]["message"]["usage"]
            self.assertEqual((usage["input_tokens"], usage["cache_read_input_tokens"]), (8-hit, hit))
            self.assertEqual(frames[-2]["usage"]["output_tokens"], 3)
        self.assertEqual(await run("helloAB?"), 0)

        # EOS can reveal a malformed envelope only after the worker sent
        # "done". A failed response must not authorize reuse of that tip.
        class Incomplete(ByteCodec):
            def piece(self, token):
                return b"<tool_calls:opensource>" if token == 65 else b""

        self.app.codec = Incomplete()
        status, _, _ = await self.send(request(messages=[dict(role="user", content="hello")],
                                               reasoning_effort="no_think", tools=tools()), session="a")
        self.assertEqual(status, 502)
        self.app.codec = ByteCodec()
        self.assertEqual(await run("helloAB?"), 0)

        async def fail(hit, ids):
            if ids:
                raise BrokenPipeError
            return True

        with self.assertRaises(BrokenPipeError):
            await worker.run(list(range(12)), 3, False, fail)
        self.assertTrue(worker.ready)
        self.assertEqual(await run("helloAB"), 0)

    async def test_text_only(self):
        from unittest.mock import patch
        chat = dict(type="image_url", image_url={"url": "data:image/png;base64,AAAA"})
        msg = dict(type="image", source=dict(type="base64", media_type="image/png", data="AAAA"))
        with patch("engine.server.vision.image_bytes", side_effect=AssertionError("decoded image")):
            for path, part in [("/v1/chat/completions", chat), ("/v1/messages", msg)]:
                body = request(messages=[dict(role="user", content=[part])], max_tokens=4)
                status, _, data = await self.send(body, path)
                self.assertEqual(status, 400)
                self.assertIn("Images disabled", json.loads(data)["error"]["message"])
        self.assertEqual(self.worker.calls, 0)

    @unittest.skipUnless(os.getenv("HY4_TEST_CPU"), "Optional compiled CPU worker")
    async def test_native_profile(self):
        fixture = Path(os.environ["HY4_TEST_CPU"]).resolve()
        worker = await Worker.launch([str(fixture), "_", "serve", "128", "--profile", "code"], 128)
        self.addAsyncCleanup(worker.close)
        self.assertEqual(worker.profile, "code")
        hits = []

        async def consume(keep, ids):
            hits.append(keep)
            return True

        for _ in range(2):
            await worker.run([1, 2, 3], 1, True, consume)
        self.assertEqual(await worker.morph("zh"), dict(profile="zh", epoch=1, swaps=[3, 5]))
        await worker.run([1, 2, 3], 1, True, consume)
        self.assertEqual(hits, [0, 2, 0])

    @unittest.skipUnless(os.getenv("HY4_TEST_MODEL") and os.getenv("HY4_TEST_CPU"),
                         "Optional Hy tokenizer and compiled test_decode fixture")
    async def test_native_cpu_turns(self):
        model = os.environ["HY4_TEST_MODEL"]
        fixture = Path(os.environ["HY4_TEST_CPU"]).resolve()
        self.assertEqual(fixture.stem, "test_decode")
        worker = await Worker.launch([str(fixture), model, "serve", "256"], 256)
        self.addAsyncCleanup(worker.close)
        self.app.worker = worker
        self.app.codec = await asyncio.to_thread(HyCodec, model)
        history = [dict(role="user", content="Hello")]
        body = request(messages=history, max_tokens=10)
        status, _, raw = await self.send(body, session="test")
        self.assertEqual(status, 200)
        first = json.loads(raw)
        msg = first["choices"][0]["message"]
        self.assertEqual(msg["content"], "Hello, world!")
        self.assertEqual(first["usage"]["completion_tokens"], 6)
        history.extend([msg, dict(role="user", content="And again?")])
        status, _, raw = await self.send(dict(body, stream=True, stream_options={"include_usage": True}),
                                         session="test")
        self.assertEqual(status, 200)
        frames = events(raw)
        self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(frames[-1]["usage"]["prompt_tokens_details"]["cached_tokens"],
                         first["usage"]["total_tokens"]-1)
        status, _, raw = await self.send(dict(body, reasoning_effort="no_think", stop="world"),
                                         session="test")
        self.assertEqual(status, 200)
        last = json.loads(raw)
        self.assertEqual(last["choices"][0]["message"]["content"], "Hello, ")
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertTrue(worker.ready)

    @unittest.skipUnless(os.getenv("HY4_TEST_MODEL") and os.getenv("HY4_TEST_CPU"),
                         "Optional tokenizer and compiled test_decode fixture")
    async def test_spec_probe(self):
        from engine.server.sse_probe import MODEL, PROMPTS, probe
        model = os.environ["HY4_TEST_MODEL"]
        fixture = Path(os.environ["HY4_TEST_CPU"]).resolve()
        self.assertEqual(fixture.stem, "test_decode")
        worker = await Worker.launch([str(fixture), model, "serve", "256", "--profile", "code"], 256)
        self.addAsyncCleanup(worker.close)
        self.app.worker, self.app.model = worker, MODEL
        self.app.codec = await asyncio.to_thread(HyCodec, model)
        for domain in PROMPTS:
            rows = [await asyncio.to_thread(probe, self.port, api, domain, 17)
                    for api in ("openai", "anthropic")]
            self.assertEqual(rows[0]["input_tokens"], rows[1]["input_tokens"])
            self.assertEqual(rows[0]["text_sha256"], rows[1]["text_sha256"])
            for row in rows:
                self.assertEqual(row["output_tokens"], 5)
                self.assertGreater(row["post_first_tok_s"], 0)
                self.assertLess(row["ttft_ms"], row["wall_ms"])

    async def test_messages_tools_thinking_and_replay(self):
        self.worker.text = "原因🙂"+END_THINK+"正文"+MULTI
        params = request(max_tokens=2048, system=[dict(type="text", text="help")],
                         thinking=dict(type="enabled", budget_tokens=1024),
                         tools=[dict(name=t["function"]["name"], input_schema=t["function"]["parameters"])
                                for t in tools()])
        path = "/v1/messages"
        status, _, raw = await self.send(params, path)
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw)
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual(msg["usage"]["output_tokens"], len(self.worker.text.encode())+1)
        self.assertEqual([b["type"] for b in msg["content"]], ["thinking", "text", "tool_use", "tool_use"])
        thinking, text, first, second = msg["content"]
        self.assertEqual((thinking["thinking"], text["text"], first["input"], second["input"]),
                         ("原因🙂", "正文", ARGS, {}))
        status, _, raw = await self.send(dict(params, stream=True), path)
        self.assertEqual(status, 200)
        frames = named_events(raw)
        self.assertEqual([e["type"] for e in frames if not e["type"].endswith("_delta")],
                         ["message_start"]+["content_block_start", "content_block_stop"]*4+["message_stop"])
        self.assertEqual(frames[0]["message"]["usage"]["input_tokens"], 13)
        self.assertEqual(frames[-2]["usage"]["output_tokens"], msg["usage"]["output_tokens"])
        self.assertEqual(frames[-2]["delta"], dict(stop_reason="tool_use", stop_sequence=None))
        for i, kind in enumerate(("thinking", "text", "tool_use", "tool_use")):
            parts = [f for f in frames if f.get("index") == i]
            self.assertEqual(parts[0]["content_block"]["type"], kind)
            self.assertEqual(parts[-1]["type"], "content_block_stop")
            if kind == "tool_use":
                self.assertEqual(json.loads("".join(e["delta"]["partial_json"] for e in parts[1:-1])),
                                 msg["content"][i]["input"])
            elif i == 0:
                self.assertEqual(parts[-2]["delta"]["signature"], thinking["signature"])

        self.worker.text = END_THINK+"ok"
        history = params["messages"]+[dict(role="assistant", content=msg["content"])]
        results = [dict(type="tool_result", tool_use_id=b["id"], content="answer") for b in (second, first)]
        def turn(items):
            return dict(params, messages=history+[dict(role="user", content=items)])
        status, _, raw = await self.send(turn(results), path)
        self.assertEqual((status, json.loads(raw)["stop_reason"]), (200, "end_turn"))
        for bad in [results[:1], results[:1]*2, results*2, [dict(results[0], tool_use_id="x"), results[1]],
                    [dict(type="text", text="before")]+results]:
            self.assertEqual((await self.send(turn(bad), path))[0], 400)
        thinking["thinking"] += "!"
        self.assertEqual((await self.send(turn(results), path))[0], 400)
        self.assertEqual(self.worker.calls, 3)

    async def test_stop_no_tool_exposure(self):
        self.worker.block = 8
        for anth in (False, True):
            path = "/v1/messages" if anth else "/v1/chat/completions"
            options = dict(tools=tools(), reasoning_effort="no_think")
            if anth:
                options = dict(tools=[dict(name=t["function"]["name"], input_schema=t["function"]["parameters"])
                                      for t in tools()])
            for stop in ("京", "clock", "TAIL", None):
                self.worker.text = MULTI+"TAIL"
                args = request(max_tokens=2048 if stop else len(MULTI.encode()), **options)
                if stop:
                    args["stop_sequences" if anth else "stop"] = [stop]
                for stream in (True, False):
                    status, _, wire = await self.send(dict(args, stream=stream), path)
                    self.assertEqual(status, 200, wire)
                    self.assertNotIn(b'"tool_calls"', wire)
                    self.assertNotIn(b'"tool_use"', wire)
                    self.assertNotIn(b'"input_json_delta"', wire)
                    if anth:
                        last = named_events(wire)[-2]["delta"] if stream else json.loads(wire)
                        self.assertEqual(last["stop_reason"], "stop_sequence" if stop else "max_tokens")
                        self.assertEqual(last["stop_sequence"], stop)
                    else:
                        last = events(wire)[-1] if stream else json.loads(wire)
                        self.assertEqual(last["choices"][0]["finish_reason"], "stop" if stop else "length")
            self.worker.text = MULTI.replace("clock", "not_declared")
            status, _, wire = await self.send(request(max_tokens=2048, stream=True, **options), path)
            self.assertEqual(status, 200)
            self.assertNotIn(b'"tool_use"', wire)
            self.assertNotIn(b'"tool_calls"', wire)
            self.assertNotIn(b'message_stop', wire)
            self.assertNotIn(b'[DONE]', wire)
            self.assertIn(b'"error"', wire)
            if anth:
                self.assertEqual(named_events(wire)[-1]["type"], "error")
            status, _, wire = await self.send(request(max_tokens=2048, **options), path, half_close=True)
            self.assertEqual(status, 502)

    async def test_missing_completion_fence(self):
        class LostAck(Scripted):
            async def run(self, *args):
                await super().run(*args)
                raise RuntimeError("lost native done after EOS")

        self.app.worker = backend = LostAck()
        backend.block = 8
        backend.text = MULTI
        for path, params in [
            ("/v1/chat/completions", dict(reasoning_effort="no_think", tools=tools())),
            ("/v1/messages", dict(tools=[dict(name=t["function"]["name"],
                                               input_schema=t["function"]["parameters"]) for t in tools()]))
        ]:
            status, _, wire = await self.send(request(max_tokens=2048, stream=True, **params),
                                               path, session="a")
            self.assertEqual(status, 200)
            self.assertIn(b'"error"', wire)
            for item in (b'"tool_calls"', b'"tool_use"', b'"input_json_delta"', b'message_stop', b'[DONE]'):
                self.assertNotIn(item, wire)
            self.assertIsNone(self.app.domain)

    async def test_messages_validation(self):
        path = "/v1/messages"
        for params in (request(), request(max_tokens=2, temperature=1), request(max_tokens=3, stop_sequences="!"),
                       request(max_tokens=3, thinking={"type": "enabled", "budget_tokens": 3}),
                       request(max_tokens=3, tool_choice={"type": "any"}),
                       request(max_tokens=3, tools=[dict(name="x", input_schema={"$ref":"file:///x"})])):
            status, _, raw = await self.send(params, path)
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(raw)["type"], "error")
        self.assertEqual(self.worker.calls, 0)
        params = request(max_tokens=12, thinking=dict(type="enabled", budget_tokens=3))
        status, _, raw = await self.send(params, path)
        result = json.loads(raw)
        self.assertEqual((status, result["content"][0]["thinking"], result["stop_reason"]),
                         (200, "hel", "max_tokens"))

    @unittest.skipUnless(os.getenv("HY4_TEST_MODEL") and os.getenv("HY4_TEST_CPU"), "native image pipe")
    async def test_native_vision(self):
        from base64 import b64encode
        from io import BytesIO
        import torch
        from PIL import Image
        from engine.server.codec import parse
        from engine.server.vision import prepare

        class Tower:
            calls = 0
            def encode(inner, pixels, cancelled):
                self.assertFalse(cancelled())
                self.assertEqual(tuple(pixels.shape), (64, 96, 3))
                self.assertTrue(torch.allclose(pixels[0, 0], torch.tensor([1., -1., -1.]), atol=.01))
                inner.calls += 1
                return torch.arange(8*3072, dtype=torch.float32).reshape(8, 3072)

        def encode(size, fmt):
            f = BytesIO()
            Image.new("RGB", size, "red").save(f, fmt)
            return b64encode(f.getvalue()).decode()
        model = os.environ["HY4_TEST_MODEL"]
        worker = await Worker.launch([os.environ["HY4_TEST_CPU"], model, "serve", "256"], 256)
        self.addAsyncCleanup(worker.close)
        self.app.worker = worker
        self.app.codec = await asyncio.to_thread(HyCodec, model)
        self.app.tower = Tower()
        data = encode((96, 64), "PNG")
        uri = "data:image/png;base64,"+data
        part = dict(type="image_url", image_url=dict(url=uri))
        source = dict(type="image", source=dict(type="base64", media_type="image/jpeg",
                                                data=encode((96, 64), "JPEG")))
        def body(*items):
            content = [dict(type="text", text="left"), *items, dict(type="text", text="right")]
            return request(messages=[dict(role="user", content=content)], max_tokens=10)
        prompt = prepare(parse(body(part), "hy"), self.app.codec, 256, self.app.tower, lambda: False)
        self.assertEqual(prompt[prompt.start-1:prompt.start+9], [120118]+[120120]*8+[120119])
        self.assertEqual(prompt.grid, (2, 4))
        self.assertEqual(prompt.features[-1, -1], 8*3072-1)
        for path, block in [("/v1/chat/completions", part), ("/v1/messages", source)]:
            status, _, raw = await self.send(body(block), path, session="a")
            self.assertEqual(status, 200, raw)
            response = json.loads(raw)
            if "choices" in response:
                self.assertEqual(response["usage"]["prompt_tokens"], len(prompt))
            else:
                self.assertEqual(response["usage"]["cache_read_input_tokens"], 0)
            self.assertIsNone(self.app.domain)
            # Even an identical repeated image must not inherit the previous
            # tip by matching text IDs and a run of indistinguishable PADs.
            req = dict(body(block), stream=True)
            if block is part:
                req["stream_options"] = dict(include_usage=True)
            status, _, raw = await self.send(req, path, session="a")
            self.assertEqual(status, 200)
            if block is part:
                self.assertEqual(events(raw)[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            else:
                self.assertEqual(named_events(raw)[0]["message"]["usage"]["cache_read_input_tokens"], 0)
            self.assertIsNone(self.app.domain)
        for url in ("file:///x", "http://localhost/", "data:image/jpeg;base64,"+data,
                    uri+"?", "data:image/png;base64,"+encode((2048,2048), "PNG")):
            self.assertEqual((await self.send(body(dict(part, image_url=dict(url=url)))))[0], 400)
        self.assertEqual((await self.send(body(part, part)))[0], 400)
        self.assertEqual((await self.send(body(dict(part, image_url=dict(url=uri, detail="high")))))[0], 400)
        self.assertEqual(self.app.tower.calls, 5)

        class BrokenTower:
            def encode(self, pixels, cancelled):
                raise EOFError("short weight read")

        self.app.tower = BrokenTower()
        self.assertEqual((await self.send(body(source), "/v1/messages"))[0], 503)
        self.assertTrue(worker.ready)
        self.assertEqual((await self.send(request(max_tokens=10), session="a"))[0], 200)

    @unittest.skipUnless(os.getenv("HY4_TEST_SDK"), "optional real Python SDK clients")
    async def test_sdk_roundtrip(self):
        from anthropic import AsyncAnthropic
        from openai import AsyncOpenAI
        url = f"http://127.0.0.1:{self.port}"
        self.worker.text = "reason"+END_THINK+"visible"+MULTI
        self.worker.block = 8
        async with AsyncAnthropic(api_key="local", base_url=url, max_retries=0) as client:
            opts = request(max_tokens=2048, thinking=dict(type="enabled", budget_tokens=1024),
                           tools=[dict(name=t["function"]["name"], input_schema=t["function"]["parameters"])
                                  for t in tools()])
            async with client.messages.stream(**opts) as messages:
                msg = await messages.get_final_message()
            self.assertEqual(msg.stop_reason, "tool_use")
            self.assertEqual(msg.content[0].thinking, "reason")
            self.assertEqual(msg.content[2].input, ARGS)
            self.assertEqual(msg.usage.output_tokens, len(self.worker.text.encode())+1)
            self.worker.text = END_THINK+"done"
            opts["messages"].extend([dict(role="assistant", content=msg.content),
                                     dict(role="user", content=[
                                         dict(type="tool_result", tool_use_id=b.id, content="result")
                                         for b in msg.content[2:]])])
            result = await client.messages.create(**opts)
            self.assertEqual(result.content[0].text, "done")
        async with AsyncOpenAI(api_key="local", base_url=url+"/v1", max_retries=0) as client:
            self.worker.text = END_THINK+MULTI
            api = client.chat.completions
            opts = request(max_tokens=2048, tools=tools())
            full = await api.create(**opts)
            self.assertEqual(full.choices[0].finish_reason, "tool_calls")
            self.assertEqual(json.loads(full.choices[0].message.tool_calls[0].function.arguments), ARGS)
            stream = await api.create(**opts, stream=True)
            valid = [c.choices[0] async for c in stream]
            self.assertEqual(valid[-1].finish_reason, "tool_calls")
            group, = [c.delta.tool_calls for c in valid if c.delta.tool_calls]
            self.assertEqual([(f.index, f.function.name, json.loads(f.function.arguments)) for f in group],
                             [(0, "weather", ARGS), (1, "clock", {})])
            stream = await api.create(**opts, stream=True, stop=["clock"], stream_options={"include_usage": True})
            chunks = [c async for c in stream]
            self.assertFalse(any(c.choices[0].delta.tool_calls for c in chunks[:-1]))
            self.assertEqual(chunks[-2].choices[0].finish_reason, "stop")
            self.assertGreater(chunks[-1].usage.completion_tokens, 0)

    async def test_invalid_worker_retires_pipe(self):
        peer = """print('{"capacity":4096}')
print('ready 4096')
input()
print('begin 0')
print('block 42')
import sys
sys.stdin.readline()
"""
        worker = await Worker.launch([sys.executable, "-u", "-c", peer], 4096)
        self.addAsyncCleanup(worker.close)
        consumed = []

        async def consume(hit, ids):
            consumed.append(ids)
            return True

        with self.assertRaisesRegex(RuntimeError, "protocol"):
            await worker.run(list(range(9)), 1, False, consume)
        self.assertFalse(consumed)
        self.assertFalse(worker.ready)
        self.assertIsNotNone(worker.proc.returncode)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    pipe_worker()
