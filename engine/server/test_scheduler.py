"""Build with make -C engine/target cpu-check before running unittest discover."""
import asyncio
import json
import os
from pathlib import Path
import sys
import unittest

from engine.server.backend import Worker
from engine.server.service import Service
from engine.server.test_codec import request
from engine.server import test_http

binary = "test_sessions.exe" if os.name == "nt" else "test_sessions"
fixture = Path(os.getenv("HY4_TEST_SESSIONS", Path(__file__).resolve().parents[1]/"target"/"build"/binary))


def body(text, n=6, **kwargs):
    return request(messages=[dict(role="user", content=text)], max_tokens=n,
                   reasoning_effort="no_think", **kwargs)


def cached(response):
    return response["usage"]["prompt_tokens_details"]["cached_tokens"]


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_unsafe_configuration(self):
        for options in [dict(dfly=1), dict(dfly=0, chunk=8), dict(dfly=0, max_batch=3),
                        dict(dfly=0, topology="B25")]:
            info = dict(capacity=256, protocol=2, max_batch=2)
            info.update(options)
            script = f"import sys; print({json.dumps(info)!r}); print('ready 256'); sys.stdin.readline()"
            with self.assertRaisesRegex(RuntimeError, "Unsafe"):
                await Worker.launch([sys.executable, "-u", "-c", script], 256)

    async def test_wrong_slot_fails_closed(self):
        script = """print('{"protocol":2,"max_batch":2,"dfly":0,"capacity":256}')
print("ready 256")
input()
print("begin 0 0")
input()
print("block 1 77")
import sys
sys.stdin.readline()
"""
        worker = await Worker.launch([sys.executable, "-u", "-c", script], 256)
        self.addAsyncCleanup(worker.close)
        with self.assertRaisesRegex(RuntimeError, "protocol"):
            await worker.scheduler.run([1], 1, None, self.fail, self.fail)
        self.assertFalse(worker.ready)


@unittest.skipUnless(fixture.is_file(), "Build test_sessions with cpu-check")
class NativeTests(unittest.IsolatedAsyncioTestCase):
    send = test_http.HTTPTests.send

    async def asyncSetUp(self):
        self.worker = await Worker.launch([str(fixture), "--worker", "2"], 256)
        self.app = Service(self.worker, test_http.ByteCodec(), "hy")
        self.listener = await self.app.listen(0)
        self.port = self.listener.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.listener.close()
        await self.listener.wait_closed()
        await self.worker.close()

    async def run_http(self, text, key="repo", **kwargs):
        status, _, data = await self.send(body(text, **kwargs), session=key)
        self.assertEqual(status, 200, data)
        # EndOfMessage precedes the publish/drain ACK. Do not start a
        # sequential reuse assertion while the previous HTTP turn is retiring.
        async def retired():
            while self.app.active:
                await asyncio.sleep(.001)
        await asyncio.wait_for(retired(), 3)
        return json.loads(data)

    async def test_domains_and_delivery(self):
        first = await self.run_http("abcd123", n=3)
        answer = first["choices"][0]["message"]["content"]
        self.assertEqual(cached(first), 0)
        self.assertEqual(cached(await self.run_http("abcd123", "other")), 0)
        self.assertEqual(cached(await self.run_http("abcd123"+answer+"?", n=1)), 9)
        self.assertEqual(cached(await self.run_http("abcd123", None)), 0)
        self.assertEqual(cached(await self.run_http("abcdXYZ")), 4)
        self.assertEqual(cached(await self.run_http("abcd123")), 6)
        self.assertEqual(cached(await self.run_http("abcd123", "repo2")), 0)
        self.assertTrue(self.worker.ready)

    async def test_http_two_slots_and_overflow(self):
        # Suspend both consumers inside the actual HTTP handler. Neither
        # holds the pipe; after releasing, both next anchors are ready.
        scheduler = self.worker.scheduler
        original = scheduler.run
        arrived = asyncio.Queue()
        release = asyncio.Event()

        async def intercept(prompt, n, domain, consume, deliver):
            first = True

            async def pause(hit, ids):
                nonlocal first
                if first and ids:
                    first = False
                    await arrived.put(True)
                    await release.wait()
                return await consume(hit, ids)

            await original(prompt, n, domain, pause, deliver)

        scheduler.run = intercept
        one = asyncio.create_task(self.run_http("request-1", n=9))
        await asyncio.wait_for(arrived.get(), 5)
        self.assertEqual((await self.send(path="/health/ready"))[0], 200)
        two = asyncio.create_task(self.send(body("second", n=5, stream=True,
                                                 stream_options={"include_usage": True})))
        try:
            await asyncio.wait_for(arrived.get(), 5)
            self.assertEqual((await self.send(path="/health/ready"))[0], 503)
            self.assertEqual((await self.send(body("third")))[0], 429)
        finally:
            release.set()
        result, (status, _, wire) = await asyncio.gather(one, two)
        self.assertEqual(status, 200)
        frames = test_http.events(wire)
        self.assertEqual(result["usage"]["completion_tokens"], 9)
        self.assertEqual(frames[-1]["usage"]["completion_tokens"], 5)
        self.assertGreater(scheduler.pair_ticks, 0)
        self.assertNotEqual(frames[0]["id"], result["id"])
        scheduler.run = original
        # Compare both streams to the native C=1 drive path, same histories.
        serial = await Worker.launch([str(fixture), "--worker", "1"], 256)
        self.addAsyncCleanup(serial.close)
        self.app.worker = serial
        expected = await self.run_http("request-1", n=9)
        self.assertEqual(expected["choices"], result["choices"])
        expected = await self.run_http("second", n=5)
        streamed = "".join(f["choices"][0]["delta"].get("content", "") for f in frames[:-1])
        self.assertEqual(streamed, expected["choices"][0]["message"]["content"])

    async def test_backpressure_cancel_and_failure(self):
        s = self.worker.scheduler
        reached = asyncio.Event()
        blocked = asyncio.Event()
        domain = (b"repo", "no_think")

        async def slow(hit, ids):
            reached.set()
            await blocked.wait()
            return True

        async def fail():
            raise BrokenPipeError

        stale = asyncio.create_task(s.run(list(b"unfinished"), 7, domain, slow, fail))
        await asyncio.wait_for(reached.wait(), 3)
        # A slow prefill ACK may not prevent the other request from finishing.
        result = await asyncio.wait_for(self.run_http("peer!", n=6), 4)
        self.assertEqual(result["usage"]["completion_tokens"], 1)
        stale.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await stale
        self.assertEqual(cached(await self.run_http("unfinished?")), 0)

        async def consume(hit, ids):
            return True

        with self.assertRaises(BrokenPipeError):
            await s.run(list(b"failed"), 3, domain, consume, fail)
        self.assertEqual(cached(await self.run_http("failed?")), 0)
        self.assertEqual(s.free, {0, 1})
        self.assertTrue(self.worker.ready)

    async def test_cancel_with_reply_in_flight(self):
        scheduler = self.worker.scheduler
        received = asyncio.Event()
        release = asyncio.Event()
        read = self.worker._read

        async def pause_reply():
            line = await read()
            if line.startswith("block 0 ") and not received.is_set():
                received.set()
                await release.wait()
            return line

        self.worker._read = pause_reply
        stale = asyncio.create_task(scheduler.run(list(b"lost"), 3, (b"repo", "no_think"),
                                                  self.fail, self.fail))
        try:
            await asyncio.wait_for(received.wait(), 3)
            stale.cancel()
            await asyncio.sleep(0)
            self.assertEqual(scheduler.free, {1})
            self.assertFalse(stale.done())
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(stale, 3)
        self.assertEqual(scheduler.free, {0, 1})
        self.assertEqual(cached(await self.run_http("lost?")), 0)
        self.assertTrue(self.worker.ready)

    async def test_simultaneous_branches_and_serial_replay(self):
        prefix = "a"*63
        serial = await Worker.launch([str(fixture), "--worker", "1"], 256)
        self.addAsyncCleanup(serial.close)

        async def generate(worker, text, count):
            output, hits = [], set()

            async def consume(hit, ids):
                hits.add(hit)
                output.extend(ids)
                return True

            async def deliver():
                return True

            await worker.scheduler.run(list(text.encode()), count, (b"repo", "high"),
                                       consume, deliver)
            self.assertEqual(len(output), count)
            self.assertEqual(len(hits), 1)
            return hits.pop(), output

        # Both turns start cold, then publish divergent suffixes crossing a page.
        a, b = prefix+"ABC", prefix+"XYZ"
        results = await asyncio.gather(generate(self.worker, a, 7), generate(self.worker, b, 4))
        for (hit, tokens), text in zip(results, (a, b)):
            self.assertEqual(hit, 0)
            _, reference = await generate(serial, text, len(tokens))
            self.assertEqual(tokens, reference)
            hit, replay = await generate(self.worker, text, len(tokens))
            self.assertEqual(hit, len(text)-1)
            self.assertEqual(replay, reference)

    async def test_stop_and_effort(self):
        plain = await self.run_http("early", None)
        first = plain["choices"][0]["message"]["content"][0]
        stopped = await self.run_http("early", stop=first)
        self.assertEqual(stopped["usage"]["completion_tokens"], 1)
        self.assertEqual(cached(await self.run_http("early?")), 0)
        alternate = body("early?more")
        alternate["reasoning_effort"] = "high"
        status, _, raw = await self.send(alternate, session="repo")
        self.assertEqual(status, 200)
        self.assertEqual(cached(json.loads(raw)), 0)
