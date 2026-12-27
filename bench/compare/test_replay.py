import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from time import monotonic, sleep
import unittest

import replay


def event(delta, finish=None):
    chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(chunk).encode() + b"\r\n\r\n"


DONE = b"data: [DONE]\n\n"
TEXT = event({"content": "ok"}) + event({}, "stop") + DONE
CALL = {"index": 0, "id": "i", "type": "function",
        "function": {"name": "read", "arguments": '{"x":'}}
BODY = {"model": "orig", "stream": True, "messages": [{"role": "user", "content": "λ"}],
        "tools": [{"type": "function", "function": {"name": "read"}}]}
TURN = {"endpoint": "/v1/chat/completions", "body": BODY, "session": "slot"}


class ReplayTest(unittest.TestCase):
    def setUp(self):
        replies, requests = [], []
        self.replies, self.requests = replies, requests

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((raw, self.headers.get("X-Qwenstein-Session"), self.path))
                wire = replies.pop(0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                if wire is None:
                    for _ in range(80):
                        try:
                            self.wfile.write(b":")
                        except OSError:
                            break
                        sleep(.025)
                else:
                    self.wfile.write(wire)

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        self.port = server.server_port
        threading.Thread(target=server.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(server.shutdown)
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def play(self, turns, seconds=3, model="alias"):
        out = self.out / str(len(self.requests))
        out.mkdir(exist_ok=True)
        return replay.run(self.port, turns, out, monotonic() + seconds, model)

    def test_frozen_tool_chain(self):
        wire = (event({"role": "assistant"}) + event({"reasoning_content": "think"})
                + event({"tool_calls": [CALL]})
                + event({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]})
                + event({}, "tool_calls")
                + b'data: {"choices":[],"usage":{"prompt_tokens":21,"completion_tokens":9,'
                  b'"prompt_tokens_details":{"cached_tokens":18}}}\n\n' + DONE)
        self.replies.extend([wire, TEXT, TEXT])
        messages = BODY["messages"] + [{"role": "assistant", "tool_calls": [
            CALL | {"function": {"name": "read", "arguments": '{"x":2}'}}]},
            {"role": "tool", "tool_call_id": "i", "content": "old result"}]
        second = TURN | {"body": BODY | {"messages": messages}}
        tape = self.out / "recording.json"
        tape.write_text(json.dumps({"capacity": 123, "turns": [
            TURN | {"generated_ids_sha256": "a"*64}, second]}), encoding="utf-8")
        report = self.play(replay.load(tape))
        self.assertEqual(report["status"], "PASS", report)
        first, last = report["turns"]
        self.assertFalse(first["next_assistant_match"])
        self.assertEqual(last["content"], "ok")
        self.assertEqual(first["completion_tokens_per_wall_s"], 9 / first["elapsed_s"])
        self.assertIsNone(last["completion_tokens_per_wall_s"])
        self.assertTrue(last["post_tool"])
        self.assertIsNone(last["cached_tokens"])
        self.assertEqual((first["prompt_tokens"], first["completion_tokens"], first["cached_tokens"]), (21, 9, 18))
        self.assertLessEqual(first["reasoning_ttft_s"], first["ttft_s"])
        self.assertLessEqual(first["ttft_s"], first["complete_tool_call_s"])
        self.assertEqual((self.out / "0/http-01.sse").read_bytes(), wire)
        raw = (self.out / "0/http-02.request.json").read_bytes()
        self.assertEqual(self.requests[1], (raw, "slot", TURN["endpoint"]))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), last["body_sha256"])
        self.assertEqual(json.loads(raw), second["body"] | {"model": "alias"})
        other = self.play([TURN], model="another")["turns"][0]
        self.assertEqual(first["input_sha256"], other["input_sha256"])
        self.assertNotEqual(first["body_sha256"], other["body_sha256"])

    def test_stream_errors_stop_without_retry(self):
        for wire in [TEXT[:-len(DONE)], event({}, "stop") + DONE, event({"content": "x"}) + DONE,
                     event({"tool_calls": [CALL]}, "tool_calls") + DONE, TEXT.replace(b"stop", b"tool_calls"),
                     TEXT.replace(b"stop", b"bad"), b'data: {"error":{}}\n\n' + TEXT,
                     event({"content": "x"}, "stop") + TEXT]:
            with self.subTest(wire=wire):
                self.replies.append(wire)
                expected = len(self.requests) + 1
                self.assertEqual(self.play([TURN, TURN])["status"], "FAIL")
                self.assertEqual(len(self.requests), expected)

    def test_invalid_argument_json_or_wrong_tool(self):
        for name, arguments in [("read", '{"x":NaN}'), ("read", "[]"), ("undeclared", "{}")]:
            bad = CALL | {"function": {"name": name, "arguments": arguments}}
            self.replies.append(event({"tool_calls": [bad]}, "tool_calls") + DONE)
            self.assertEqual(self.play([TURN])["status"], "FAIL", arguments)

    def test_completion_at_cap_and_after_partial_usage(self):
        self.replies.append(TEXT.replace(b"stop", b"length").replace(
            DONE, b'data: {"usage":{"prompt_tokens":123}}\n\n' + DONE))
        result = self.play([TURN])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["turns"][0]["prompt_tokens"], 123)
        self.assertIsNone(result["turns"][0]["completion_tokens"])

    def test_invalid_tape_never_sent(self):
        for bad in [{"endpoint": "http://example.invalid/"}, {"body": BODY | {"stream": False}},
                    {"session": "x\r\nx: leak"}]:
            self.assertEqual(self.play([TURN, TURN | bad])["status"], "INVALID")
        self.assertFalse(self.requests)

    def test_drip_feed_cannot_extend_deadline(self):
        self.replies.append(None)
        start = monotonic()
        self.assertEqual(self.play([TURN], .15)["status"], "FAIL")
        self.assertLess(monotonic() - start, 1.25)


if __name__ == "__main__":
    unittest.main()
