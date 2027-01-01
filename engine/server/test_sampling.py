"""Offline request and wire checks: python -m unittest engine.server.test_sampling."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .backend import Worker
from .codec import EOS, Invalid, Sampling, parse
from .messages import parse_messages


class Requests(unittest.TestCase):
    data = dict(model="local", messages=[dict(role="user", content="X")], max_tokens=8)

    def both(self, **kw):
        data = dict(self.data, **kw)
        return (parse(data, "local").sampling,
                parse_messages(dict(data, thinking=dict(type="enabled", budget_tokens=4)), "local").sampling)

    @patch.dict(os.environ, HY4_AGENT="1", HY4_DRAFT="auto", HY4_THINK_SAMPLING="1", HY4_THINK_RESERVE="1")
    def test_defaults_and_overrides(self):
        chat, messages = self.both(seed=123)
        self.assertEqual(chat, Sampling(.6, .95, 1.08, 0, 123, True))
        self.assertEqual(messages, Sampling(.6, .95, 1.08, 0, 123))
        self.assertEqual(chat.think_limit(4096), 2730)
        self.assertEqual(chat.think_limit(511), 0)
        self.assertEqual(chat.think_limit(8192), 6143)
        self.assertEqual(messages.think_limit(8192), 0)
        with patch.dict(os.environ, HY4_THINK_RESERVE="0"):
            self.assertEqual(self.both(seed=123)[0], messages)
        for s in self.both(temperature=0):
            self.assertFalse(s.active)
        for s in self.both(temperature=.42, top_p=.83, repetition_penalty=1.02,
                           presence_penalty=-.3, seed=-1):
            self.assertEqual(s, Sampling(.42, .83, 1.02, -.3, 2**64-1))
        self.assertFalse(parse_messages(self.data, "local").sampling.active)
        with patch.dict(os.environ, HY4_DRAFT="check"):
            self.assertFalse(parse(self.data, "local").sampling.active)

    def test_invalid(self):
        for key, value in (("temperature", True), ("temperature", float("nan")),
                           ("top_p", 0), ("top_p", 1.1), ("top_p", "1"),
                           ("repetition_penalty", -1), ("presence_penalty", 2.1),
                           ("seed", False), ("seed", 2**64)):
            for adapter in (parse, parse_messages):
                with self.subTest(key=key, value=value, adapter=adapter), self.assertRaises(Invalid):
                    adapter(dict(self.data, **{key: value}), "local")


class Wire(unittest.IsolatedAsyncioTestCase):
    async def test_request_scope(self):
        worker = Worker(SimpleNamespace(returncode=None), 64)
        worker.healthy, worker.chunk, worker.prefix_chunk = True, 0, 0
        sent = []

        async def send(line):
            sent.append(line)

        async def read():
            return next(replies)

        async def consume(cached, ids):
            self.assertEqual(ids, [EOS])
            return True

        worker._send, worker._read = send, read
        for s in (Sampling(.6, .95, 1.08, .3, 42), Sampling()):
            replies = iter(["begin 0", f"block {EOS}", "done 2"])
            await worker.run([1, 2], 8, False, consume, s)
        self.assertEqual(sent, ["sample 0.6 0.95 1.08 0.3 42 0 8 0 1 2", "go", "8 0 1 2", "go"])
