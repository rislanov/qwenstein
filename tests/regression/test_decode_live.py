"""Regression expression and streamed Chat evidence contracts."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from types import SimpleNamespace
from time import monotonic, perf_counter, sleep
import unittest

import http_cases as c


@contextmanager
def server(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers.get("X-Qwenstein-Session"), json.loads(body)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                respond(self.wfile)
            except OSError:
                pass  # The timeout test expects the client to close.

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as listener:
        worker = Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            yield listener.server_port, requests
        finally:
            listener.shutdown()
            worker.join(timeout=2)


def event(value):
    return ("data: " + json.dumps({"model": "qwen4-local"} | value) + "\n\n").encode()


def delta(value, finish=None, key="reply"):
    return event(dict(id=key, choices=[dict(index=0, delta=value, finish_reason=finish)], usage=None))


USAGE = dict(prompt_tokens=9, completion_tokens=4, total_tokens=13,
             prompt_tokens_details=dict(cached_tokens=3))
BODY = {"model": "qwen4-local", "max_tokens": 12, "chat_template_kwargs": {"enable_thinking": False}}
START = delta(dict(role="assistant"))
USAGE_FRAME = event(dict(id="reply", choices=[], usage=USAGE))
DONE = b"data: [DONE]\n\n"
ANSWER = delta(dict(content="OK"))
COMPLETE = ANSWER + delta({}, "stop") + USAGE_FRAME + DONE
SIGNATURE = "def adjusted_count(count, damaged, replacements):\n    return "


class DecodeTimingTest(unittest.TestCase):
    def check_expression(self, expression):
        c.checked_function(SIGNATURE + "count - damaged + replacements", expression)
        with self.assertRaises(ValueError):
            c.checked_function(SIGNATURE + "count + damaged - replacements", expression)

    def test_code_uses_only_checked_return_expression(self):
        self.check_expression(c.expression)
        for expression in ("f()", "count.__class__", "count * 1 - damaged + replacements",
                           "count + True", "(count := 1)", "not count", "count + other"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                c.checked_function(SIGNATURE + expression, c.expression)

    def test_exchange_preserves_sse_evidence_and_tool_deltas(self):
        calls = [
            delta(dict(tool_calls=[dict(index=0, id="call", type="function",
                                        function=dict(name="reg", arguments='{"tag":'))])),
            delta(dict(tool_calls=[dict(index=0, function=dict(name="istry", arguments='"blue"}'))])),
        ]
        output = START + b": keep-alive\n\n" + b"".join(calls) + delta({}, "tool_calls") + USAGE_FRAME + DONE
        body = BODY | {"messages": [], "stream": True, "stream_options": {"include_usage": True}}
        with server(lambda wire: wire.write(output)) as (port, requests):
            row = c.streaming(SimpleNamespace(deadline=monotonic()+2), port, body, c.exchange, "session")
        reply = row["reply"]
        c.check_reply(row["request"], row, reply)
        self.assertEqual(requests, [("/v1/chat/completions", "session", body)])
        self.assertEqual((row["http_status"], row["id"], row["usage"]), (200, "reply", USAGE))
        expected = dict(role="assistant", content=None, tool_calls=[
            dict(id="call", type="function", function=dict(name="registry", arguments='{"tag":"blue"}'))])
        self.assertEqual(reply, dict(message=expected, finish_reason="tool_calls"))
        raw_events = row["raw_events"]
        self.assertEqual("".join(e["line"] for e in raw_events).encode(), output.replace(b": keep-alive\n\n", b""))
        clocks = [e["elapsed_s"] for e in raw_events]
        self.assertEqual(clocks, sorted(clocks))
        self.assertEqual(row["semantic_ttft_s"], clocks[3])
        self.assertGreaterEqual(row["request_wall_s"], clocks[-1])

    def test_exchange_rejects_invalid_streams(self):
        cases = {
            "wrong model": START.replace(b"qwen4-local", b"other") + COMPLETE,
            "unexpected thinking": START + delta({"reasoning_content": "why"}) + COMPLETE,
            "no DONE": START + COMPLETE[:-len(DONE)],
            "mixed id": START + delta(dict(content="OK"), key="other") + COMPLETE[len(ANSWER):],
            "no usage": START + ANSWER + delta({}, "stop") + DONE,
            "early DONE": START + DONE + COMPLETE,
            "double usage": START + COMPLETE[:-len(DONE)] + USAGE_FRAME + DONE,
            "bad usage": START + COMPLETE[:-len(USAGE_FRAME + DONE)]
            + event(dict(id="reply", choices=[], usage=USAGE | {"total_tokens": 14})) + DONE,
        }
        for count in (0, 13):
            usage = USAGE | dict(completion_tokens=count, total_tokens=9 + count)
            cases[f"budget {count}"] = START + ANSWER + delta({}, "stop") + event(
                dict(id="reply", choices=[], usage=usage)) + DONE
        for name, output in cases.items():
            row = {}
            with self.subTest(name=name), server(lambda wire: wire.write(output)) as (port, _):
                with self.assertRaises(ValueError):
                    c.exchange(port, BODY, None, perf_counter() + 2, row)
            self.assertGreater(row["request_wall_s"], 0)
            self.assertTrue(row["raw_events"])

    def test_exchange_deadline_beats_trickle(self):
        def respond(wire):
            wire.write(START)
            for _ in range(20):
                wire.write(b": keep-alive\n\n")
                sleep(0.05)
        row = {}
        with server(respond) as (port, _):
            start = perf_counter()
            with self.assertRaises(TimeoutError):
                c.exchange(port, BODY, None, start + 0.25, row)
            self.assertLess(perf_counter() - start, 0.8)
        self.assertEqual(row["raw_events"][0]["line"], START.splitlines(keepends=True)[0].decode())
        self.assertGreater(row["request_wall_s"], 0)
