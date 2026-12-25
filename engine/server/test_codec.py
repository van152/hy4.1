import json
import os
import unittest

from engine.server.codec import END_THINK, EOS, THINK, HyCodec, Invalid, loads, parse
from engine.server.parser import (CALL, CALLS, END_CALL, END_CALLS, END_KEY, END_VALUE, KEY,
                                  VALUE, OutputError, Parser)


def request(**kwargs):
    body = {"model": "hy", "messages": [{"role": "user", "content": "Hello, world!"}]}
    return dict(body, **kwargs)


def tools():
    types = dict(city="string", ok="boolean", count="integer", temp="number", options="object",
                 days="array", missing="null")
    params = {"type": "object", "properties": {k: {"type": v} for k, v in types.items()},
              "required": ["city"], "additionalProperties": False}
    return [{"type": "function", "function": {"name": "weather", "parameters": params}},
            {"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}]


def arg(key, value):
    return KEY+key+END_KEY+VALUE+value+END_VALUE


ARGS = {"city": '北"京\\\n🛰', "ok": True, "count": 2, "temp": -3.5, "days": [1, 3],
        "options": {"units": "°C", "nested": [None]}, "missing": None}
MULTI = (CALLS+CALL+"weather"+"".join(arg(k, v if isinstance(v, str) else json.dumps(v))
                                     for k, v in ARGS.items())+END_CALL+"\n"+CALL+"clock"+END_CALL+END_CALLS)


def parsed(chunks, reason="stop", **options):
    p = Parser(parse(request(**options), "hy"))
    ds = []
    for chunk in chunks:
        ds.extend(p.feed(chunk))
    tail, reason, message = p.finish(reason)
    return ds+tail, reason, message


class CodecTests(unittest.TestCase):
    def test_validation(self):
        for bad in [dict(model="wrong"), dict(max_tokens=0), dict(max_tokens=True), dict(n=2),
                    dict(temperature=1), dict(top_p=.7), dict(stream=1), dict(stop=[""]),
                    dict(stop=["x"]*5), dict(stream_options={"include_usage": True}),
                    dict(max_completion_tokens=1, max_tokens=2), dict(reasoning_effort=None),
                    dict(chat_template_kwargs={"reasoning_effort": "low"}),
                    dict(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "no_think"}),
                    dict(tool_choice="required"), dict(tool_choice={"type": "function"}),
                    dict(tools=tools()*2), dict(messages=[]), dict(messages=[{"role": "assistant"}]),
                    dict(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
                    dict(messages=[{"role": "tool", "tool_call_id": "x", "content": "a"}])]:
            with self.subTest(bad=bad), self.assertRaises(Invalid):
                parse(request(**bad), "hy")
        for text in ['{"x":1,"x":2}', "NaN", "1e999", r'"\ud800"', "["*34+"0"+"]"*34]:
            with self.assertRaises(Invalid):
                loads(text)

    def test_normalize(self):
        chat = parse(request(tools=tools(), tool_choice="none", temperature=0, max_tokens=5,
                             max_completion_tokens=5, chat_template_kwargs={"reasoning_effort": "no_think"}),
                     "hy")
        self.assertEqual((chat.limit, chat.effort, chat.schemas, chat.template["tools"]),
                         (5, "no_think", {}, []))
        self.assertEqual(parse(request(), "hy").effort, "high")

    def test_history(self):
        def hist():
            return [{"role": "user", "content": "ask"},
                    {"role": "assistant", "content": None, "reasoning_content": "plan",
                     "tool_calls": [{"type": "function", "id": "a",
                                     "function": {"name": "clock", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "a", "content": "UTC"}]
        parsed_history = parse(request(messages=hist()), "hy").template["messages"]
        self.assertEqual(parsed_history[1]["tool_calls"][0]["function"]["arguments"], {})
        for bad in ('[]', 'NaN', '{'):
            raw = hist()
            raw[1]["tool_calls"][0]["function"]["arguments"] = bad
            with self.assertRaises(Invalid):
                parse(request(messages=raw), "hy")
        with self.assertRaises(Invalid):
            parse(request(messages=hist()[:-1]), "hy")

    def test_every_split(self):
        source = ("推理🙂"+END_THINK+"看 < x"+MULTI).encode()
        chunks = [[source[:i], source[i:]] for i in range(len(source)+1)]
        chunks.append([bytes([v]) for v in source])
        for pieces in chunks:
            ds, reason, msg = parsed(pieces, tools=tools())
            self.assertEqual(reason, "tool_calls")
            self.assertEqual(msg["reasoning_content"], "推理🙂")
            self.assertEqual(msg["content"], "看 < x")
            for k in ("content", "reasoning_content"):
                self.assertEqual("".join(d.get(k, "") for d in ds), msg[k])
            self.assertEqual(len(msg["tool_calls"]), 2)
            self.assertNotEqual(*[c["id"] for c in msg["tool_calls"]])
            for i, (name, args) in enumerate([("weather", ARGS), ("clock", {})]):
                parts = [c for d in ds for c in d.get("tool_calls", []) if c["index"] == i]
                self.assertEqual(parts[0]["function"]["name"], name)
                self.assertEqual(parts[0]["id"], msg["tool_calls"][i]["id"])
                self.assertTrue(all("id" not in p and "name" not in p["function"] for p in parts[1:]))
                raw = "".join(p["function"]["arguments"] for p in parts)
                self.assertEqual(json.loads(raw), args)
                self.assertEqual(raw, msg["tool_calls"][i]["function"]["arguments"])

    def test_incremental_and_truncation(self):
        p = Parser(parse(request(tools=tools(), reasoning_effort="no_think"), "hy"))
        delta = p.feed((CALLS+CALL+"weather"+KEY).encode())
        self.assertEqual(delta[0]["tool_calls"][0]["function"]["name"], "weather")
        self.assertEqual(p.feed(("city"+END_KEY+VALUE+"123").encode()), [])
        self.assertIn('"123"', str(p.feed(END_VALUE.encode())))
        _, reason, message = p.finish("length")
        self.assertEqual(reason, "length")
        self.assertNotIn("tool_calls", message)
        self.assertEqual(parsed([MULTI.encode()], reason="length", tools=tools(),
                                reasoning_effort="no_think")[1], "length")
        for malformed in (CALLS+CALL+"unknown"+END_CALL+END_CALLS, MULTI[:-1],
                          MULTI.replace(arg("count", "2"), arg("count", "true")),
                          MULTI.replace(arg("count", "2"), arg("city", "x")),
                          CALLS+CALL+"weather"+END_CALL+END_CALLS, CALLS+END_CALLS):
            with self.assertRaises(OutputError):
                parsed([malformed.encode()], tools=tools(), reasoning_effort="no_think")

    def test_utf8_stop_and_partial_tags(self):
        raw = ("先"+END_THINK+"🙂result终止!not visible").encode()
        for i in range(len(raw)+1):
            ds, reason, msg = parsed([raw[:i], raw[i:]], "length", stop=["终止!", "never"])
            self.assertEqual((reason, msg["content"], msg["reasoning_content"]), ("stop", "🙂result", "先"))
            self.assertNotIn("终", str(ds))
        _, _, msg = parsed([b"hidden</thi"], "length")
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("hidden</thi", ""))
        self.assertEqual(parsed([b"alpha ab"], stop="abc", reasoning_effort="no_think")[2]["content"],
                         "alpha ab")
        self.assertEqual(parsed([b"<tool_call>"], reasoning_effort="no_think")[2]["content"], "<tool_call>")
        self.assertEqual(parsed(["🧡".encode()[:2]], "length", reasoning_effort="no_think")[2]["content"],
                         "\ufffd")

    @unittest.skipUnless(os.getenv("HY4_TEST_MODEL"), "Optional local tokenizer/template")
    def test_real_template(self):
        codec = HyCodec(os.environ["HY4_TEST_MODEL"])

        def render(**opts):
            ids = codec.encode(parse(request(**opts), "hy"))
            return ids, b"".join(codec.piece(i) for i in ids).decode()

        ids, text = render()
        self.assertEqual(ids[15:19], [12433, 11, 3048, 0])
        self.assertEqual((ids[0], ids[-1], ids.count(EOS)), (120000, 120029, 2))
        self.assertTrue(text.endswith(THINK))
        self.assertTrue(render(reasoning_effort="no_think")[1].endswith(THINK+END_THINK))
        messages = [{"role": "user", "content": "你好，世界！🙂"},
                    {"role": "assistant", "content": None, "reasoning_content": "thought",
                     "tool_calls": [{"type": "function", "id": k,
                                     "function": {"name": "clock", "arguments": "{}"}} for k in "ab"]},
                    {"role": "tool", "tool_call_id": "b", "content": "second_response"},
                    {"role": "tool", "tool_call_id": "a", "content": "first_response"}]
        _, text = render(messages=messages, tools=tools())
        self.assertIn("你好，世界！🙂", text)
        self.assertIn("thought", text)
        self.assertLess(text.index("first_response"), text.index("second_response"))
        self.assertNotIn("thought", render(messages=messages, tools=tools(), reasoning_effort="no_think")[1])
