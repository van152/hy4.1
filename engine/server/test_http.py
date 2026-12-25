"""Run python -m unittest discover -s engine/server from the repository root.
Optional HY4_TEST_MODEL points at the tokenizer/template directory. To test
the native pipe too, set HY4_TEST_CPU to test_decode from make -C engine/target
cpu-check or the equivalent C++17 Windows build. Neither test needs a GPU.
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
    print('{"capacity":4096,"profile":"global","profile_epoch":0}')
    epoch = 0
    print("ready 4096")
    for line in sys.stdin:
        if line.startswith("profile "):
            _, name = line.split()
            tip = []
            if name == "math":
                print("profile-error")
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
        status, _, raw = await self.send({"profile": "code_zh"}, path)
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

    async def test_profile_busy(self):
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
