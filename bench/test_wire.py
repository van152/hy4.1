import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from .probes import ARGS, SCHEMAS, raw_wire, wire_case
from .wire import Client, events, hy4, parse

DONE = b"data: [DONE]\r\n\r\n"


def frame(rows, **kwargs):
    payload = dict(id="r1", model="test", choices=rows, **kwargs)
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\r\n\r\n").encode()


def choice(i=0, finish=None, **delta):
    return {"index": i, "delta": delta, "finish_reason": finish}


def usage():
    return frame([], usage={"prompt_tokens": 42, "completion_tokens": 5, "total_tokens": 47})


def tool(index, name, value):
    return {
        "index": index,
        "id": "c" + str(index),
        "type": "function",
        "function": {"name": name, "arguments": value},
    }


def fragments(data):
    return (data[i : i + 1] for i in range(len(data)))


def role():
    return frame([choice(role="assistant")])


def tools():
    prefix = '{"city":"广'
    rest = '州","days":2,"metric":true,"note":null}'
    return (
        frame([choice(tool_calls=[tool(0, "lookup", prefix), tool(1, "clock", "{")])])
        + frame(
            [
                choice(
                    tool_calls=[
                        {"index": 1, "function": {"arguments": "}"}},
                        {"index": 0, "function": {"arguments": rest}},
                    ]
                )
            ]
        )
        + frame([choice(finish="tool_calls")])
    )


class WireTests(unittest.TestCase):
    def test_raw(self):
        self.assertEqual(raw_wire()["calls"], 2)
        half = "计算</think:open"
        self.assertEqual(hy4(fragments(half.encode()), "high", {}), (half, "", []))
        self.assertEqual(hy4([b"text"], "no_think", {}), ("", "text", []))
        missing = b"<tool_calls:opensource><tool_call:opensource>clock"
        self.assertEqual(hy4([missing], "no_think", SCHEMAS, "length"), ("", "", []))
        for raw in (
            missing,
            missing + b"</tool_calls:opensource>",
            b"<tool_call:opensource>unknown</tool_call:opensource>",
        ):
            with self.assertRaises(ValueError):
                hy4([raw], "no_think", SCHEMAS)

    def test_sse(self):
        stream = (
            b": heartbeat\r\n\r\n"
            + frame([choice(role="assistant"), choice(1, role="assistant")])
            + frame([choice(1, reasoning="思考🤔"), choice(content="中")])
            + frame([choice(1, content='\\n"好'), choice(content="文")])
            + frame([choice(1, "length"), choice(finish="stop")])
            + usage()
            + DONE
        )
        rows, counts, times = parse(fragments(stream), n=2, usage=True)
        self.assertEqual(rows[0].content, "中文")
        self.assertEqual(rows[1].content, '\\n"好')
        self.assertEqual(rows[1].reasoning, "思考🤔")
        self.assertEqual(rows[1].finish, "length")
        self.assertEqual(counts["prompt_tokens"], 42)
        self.assertLessEqual(times["first_delta_ms"], times["first_content_ms"])
        self.assertEqual(list(events(fragments(b"data:a\rdata: b\r\r"))), ["a\nb"])

    def test_dual_calls(self):
        stream = role() + tools() + DONE
        rows, _, _ = parse(fragments(stream), schemas=SCHEMAS)
        self.assertEqual([c["id"] for c in rows[0].calls], ["c0", "c1"])
        self.assertEqual(json.loads(rows[0].calls[0]["function"]["arguments"]), ARGS)
        self.assertEqual(rows[0].calls[1]["function"]["arguments"], "{}")

    def test_no_action_on_truncation(self):
        pending = role() + frame([choice(tool_calls=[tool(0, "clock", "{")])])
        rows, _, _ = parse([pending, frame([choice(finish="length")]), DONE], schemas=SCHEMAS)
        self.assertEqual(rows[0].calls, [])
        for finish in ("stop", "tool_calls"):
            with self.assertRaises(ValueError):
                parse([pending, frame([choice(finish=finish)]), DONE], schemas=SCHEMAS)
        with self.assertRaises(EOFError):
            parse([pending], schemas=SCHEMAS)

    def test_schema(self):
        for name, args in [
            ("other", "{}"),
            ("clock", "[]"),
            ("lookup", "{}"),
            ("lookup", json.dumps(dict(ARGS, days=True))),
            ("clock", '{"a":0,"a":1}'),
            ("clock", '{"x":NaN}'),
        ]:
            with self.assertRaises(ValueError):
                parse(
                    [role(), frame([choice(finish="tool_calls", tool_calls=[tool(0, name, args)])]), DONE],
                    schemas=SCHEMAS,
                )

    def test_bad_order(self):
        end = frame([choice(finish="stop")])
        for stream in [
            role() + end,
            end + DONE,
            role() + role() + end + DONE,
            role() + end + end + DONE,
            role() + DONE,
            role() + usage() + end + DONE,
            role() + end + DONE + DONE,
            role() + end.replace(b"r1", b"r2") + DONE,
            role() + b"data: \xf0",
            role() + frame([choice(content="<tool_calls:opensource>")]) + end + DONE,
            role() + frame([choice(reasoning="a", reasoning_content="a")]) + end + DONE,
        ]:
            with self.assertRaises((ValueError, EOFError)):
                parse(fragments(stream))
        with self.assertRaises(EOFError):
            parse([role(), end, DONE], usage=True)

    def test_cancel(self):
        def interrupted():
            yield role()
            yield tools()
            raise ConnectionResetError

        with self.assertRaises(ConnectionResetError):
            parse(interrupted(), schemas=SCHEMAS, usage=True)

    def test_http(self):
        seen = []
        replies = [
            role()
            + frame([choice(reasoning_content="五加七")])
            + frame([choice(content="12", finish="stop")])
            + DONE,
            role() + tools() + usage() + DONE,
            role() + frame([choice(content="SUNNY 12:00", finish="stop")]) + usage() + DONE,
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                for part in fragments(replies.pop(0)):
                    self.wfile.write(part)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                client = Client(f"http://127.0.0.1:{server.server_port}", "test")
                wire_case(client)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(path == "/v1/chat/completions" for path, _ in seen))
        self.assertEqual(seen[0][1]["chat_template_kwargs"]["reasoning_effort"], "high")
        self.assertNotIn("stream_options", seen[0][1])
        self.assertEqual([m.get("tool_call_id") for m in seen[2][1]["messages"][-3:-1]], ["c1", "c0"])
