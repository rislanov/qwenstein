from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest

from quick_probe import probe


MESSAGES = [{"role": "user", "content": "Development fixture"}]


def event(value):
    return b"data: " + json.dumps(value).encode() + b"\r\n\r\n"


def chunk(delta, finish=None):
    return event({"id": "test", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def counters(prompt=4096, completion=128, cached=0, *, native_cache=0):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    times = {"prompt_ms": 5.0, "predicted_ms": 40.0, "prompt_n": prompt - (cached or 0),
             "predicted_n": completion}
    if native_cache is not None:
        times["cache_n"] = native_cache
    return event({"id": "test", "choices": [], "usage": usage, "timings": times})


ROLE = chunk({"role": "assistant", "content": None}) + b": ping\n\n"
CONTENT = ROLE + chunk({"content": "code"})
FINISH = chunk({}, "length")
DONE = b"data: [DONE]\n\n"
VALID = CONTENT + FINISH + counters() + DONE


@contextmanager
def server(respond, *, chunked=False, length=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            try:
                respond(self.wfile)
            except OSError:
                pass  # The deadline test expects the client to disconnect.

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as listener:
        thread = Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield listener.server_port, requests
        finally:
            listener.shutdown()
            thread.join(timeout=2)


class QuickProbeTest(unittest.TestCase):
    def test_two_identical_cold_requests_and_evidence(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)

            def respond(wire):
                pending = out / f"request-{len(requests)}.json"
                self.assertEqual(json.loads(pending.read_text())["status"], "started")
                wire.write(ROLE)
                sleep(0.04)
                wire.write(VALID[len(ROLE):])

            with server(respond) as (port, requests):
                rows = probe(port, "local", MESSAGES, out, 2)
            self.assertEqual([row["status"] for row in rows], ["ok", "ok"])
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(requests[0][0], "/v1/chat/completions")
            body = json.loads(requests[0][1])
            self.assertEqual(body["messages"], MESSAGES)
            self.assertEqual(body["model"], "local")
            self.assertEqual(body["max_tokens"], 128)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["n"], 1)
            self.assertTrue(body["stream"])
            self.assertTrue(body["stream_options"]["include_usage"])
            self.assertFalse(body["cache_prompt"])
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("tools", body)
            for i, row in enumerate(rows, 1):
                self.assertEqual(row["prompt_tokens"], 4096)
                self.assertEqual(row["cached_tokens"], 0)
                self.assertEqual(row["completion_tokens"], 128)
                self.assertGreaterEqual(row["ttft_ms"], 30)
                self.assertEqual(row["native_timings"]["predicted_ms"], 40)
                self.assertEqual((out / f"request-{i}.sse").read_bytes(), VALID)
                self.assertEqual(json.loads((out / f"request-{i}.json").read_text()), row)

    def test_rejects_unproven_or_invalid_responses(self):
        cases = {
            "cache hit": CONTENT + FINISH + counters(cached=1, native_cache=1) + DONE,
            "cache missing": CONTENT + FINISH + counters(cached=None, native_cache=None) + DONE,
            "cache conflict": CONTENT + FINISH + counters(native_cache=1) + DONE,
            "duplicate cache key": VALID.replace(b'"cached_tokens": 0',
                                                  b'"cached_tokens": 9, "cached_tokens": 0'),
            "wrong input": CONTENT + FINISH + counters(prompt=4095) + DONE,
            "early EOS": CONTENT + chunk({}, "stop") + counters(completion=127) + DONE,
            "EOS at output limit": CONTENT + chunk({}, "stop") + counters() + DONE,
            "different model": event({"model": "other", "choices": []}) + VALID,
            "contradictory timings": event({"timings": {"prompt_n": 2048}, "choices": []}) + VALID,
            "usage conflict": CONTENT + FINISH + counters() + counters(completion=127) + DONE,
            "native output conflict": CONTENT + FINISH + counters().replace(
                b'"predicted_n": 128', b'"predicted_n": 127') + DONE,
            "overflowing timing": CONTENT + FINISH + counters().replace(b"5.0", b"1e999") + DONE,
            "reasoning": chunk({"reasoning_content": "thought"}) + VALID,
            "tool": chunk({"tool_calls": [{"index": 0}]}) + VALID,
            "truncation": event({"truncated": True, "choices": []}) + VALID,
            "malformed": b"data: {bad json}\n\n" + DONE,
            "missing visible content": chunk({"role": "assistant"}) + FINISH + counters() + DONE,
            "missing finish": CONTENT + counters() + DONE,
        }
        for name, reply in cases.items():
            with self.subTest(name=name), TemporaryDirectory() as temp:
                out = Path(temp)
                with server(lambda wire: wire.write(reply)) as (port, requests):
                    rows = probe(port, "local", MESSAGES, out, 2)
                self.assertEqual(len(requests), 2)
                self.assertEqual([row["status"] for row in rows], ["invalid", "invalid"])
                self.assertTrue(all(row["reason"] for row in rows))
                self.assertEqual((out / "request-1.sse").read_bytes(), reply)

    def test_invalid_stream_is_drained_before_next_request(self):
        first = chunk({"reasoning_content": "thought"})
        tail = VALID
        sent_tail = []

        def respond(wire):
            if len(requests) == 1:
                wire.write(first)
                sleep(0.08)
                sent_tail.append(True)
                wire.write(tail)
            else:
                self.assertTrue(sent_tail)
                wire.write(VALID)

        with TemporaryDirectory() as temp:
            out = Path(temp)
            with server(respond) as (port, requests):
                rows = probe(port, "local", MESSAGES, out, 2)
            self.assertEqual([row["status"] for row in rows], ["invalid", "ok"])
            self.assertEqual((out / "request-1.sse").read_bytes(), first + tail)

    def test_delayed_error_after_done_is_rejected(self):
        tail = event({"error": "late server failure"})

        def respond(wire):
            wire.write(VALID)
            sleep(0.04)
            wire.write(tail)

        with TemporaryDirectory() as temp, server(respond) as (port, requests):
            out = Path(temp)
            rows = probe(port, "local", MESSAGES, out, 2)
            self.assertEqual(len(requests), 2)
            self.assertEqual([row["status"] for row in rows], ["invalid", "invalid"])
            self.assertEqual((out / "request-1.sse").read_bytes(), VALID + tail)

    def test_http_content_length_defines_end_of_stream(self):
        with (TemporaryDirectory() as temp,
              server(lambda wire: wire.write(VALID), length=len(VALID)) as (port, _)):
            rows = probe(port, "local", MESSAGES, Path(temp), 2)
            self.assertEqual([row["status"] for row in rows], ["ok", "ok"], rows)

    def test_stops_after_incomplete_stream_and_keeps_partial_bytes(self):
        cases = (
            (False, CONTENT + FINISH, CONTENT + FINISH),
            (True, b"1000\r\ndata: {\"choices\"", b"data: {\"choices\""),
        )
        for chunked, reply, saved in cases:
            with self.subTest(chunked=chunked), TemporaryDirectory() as temp:
                out = Path(temp)
                with server(lambda wire: wire.write(reply), chunked=chunked) as (port, requests):
                    rows = probe(port, "local", MESSAGES, out, 2)
                self.assertEqual(len(requests), 1)
                self.assertEqual(len(rows), 1)
                self.assertIn(rows[0]["status"], ("invalid", "error"))
                self.assertEqual((out / "request-1.sse").read_bytes(), saved)

    def test_silent_stall_obeys_total_deadline(self):
        for prefix in (CONTENT, VALID):
            with self.subTest(after_done=prefix == VALID):
                def respond(wire):
                    wire.write(prefix)
                    sleep(1)

                with TemporaryDirectory() as temp, server(respond) as (port, requests):
                    start = monotonic()
                    rows = probe(port, "local", MESSAGES, Path(temp), 0.25)
                    self.assertLess(monotonic() - start, 0.8)
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(rows[0]["status"], "error")
                    self.assertIn("deadline", rows[0]["reason"])

    def test_trickle_obeys_total_deadline_and_stops(self):
        def respond(wire):
            wire.write(CONTENT)
            for _ in range(25):
                wire.write(b": ping\n\n")
                wire.flush()
                sleep(0.05)
            wire.write(FINISH + counters() + DONE)

        with TemporaryDirectory() as temp:
            out = Path(temp)
            with server(respond) as (port, requests):
                start = monotonic()
                rows = probe(port, "local", MESSAGES, out, 0.35)
                elapsed = monotonic() - start
            self.assertLess(elapsed, 1)
            self.assertEqual(len(requests), 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "error")
            self.assertIn("deadline", rows[0]["reason"])
            self.assertIn(b": ping", (out / "request-1.sse").read_bytes())
            self.assertFalse((out / "request-2.json").exists())


if __name__ == "__main__":
    unittest.main()
