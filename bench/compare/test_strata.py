"""Both optional launch recipes against a loopback server, without model or GPU."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import engines
import strata
import test_engines


FAKE = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, sys, time
mode = sys.argv[2]
if mode == "startup":
    sys.exit(2)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/v1/models"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"qwen4-local"}]}')
    def do_POST(self):
        assert self.path == '/v1/chat/completions'
        obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert obj['model'] == "qwen4-local" and obj['stream']
        cold = obj["max_tokens"] == 64
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        if mode == "timeout":
            time.sleep(10)
        content = " blue"*64 if cold else "ORCHID"
        event = dict(choices=[dict(delta=dict(content=content), finish_reason="length" if cold else "stop")])
        if mode == "thinking":
            event["choices"][0]["delta"]["reasoning_content"] = "PRIVATE"
        if mode != "missing":
            event['usage'] = dict(prompt_tokens=3632, completion_tokens=64 if cold else 3,
                                  prompt_tokens_details=dict(cached_tokens=0 if cold else 3500))
        if mode == "short":
            event["usage"]["prompt_tokens"] = 128
        if mode in ("small", "full") and not cold:
            event["usage"]["prompt_tokens_details"]["cached_tokens"] = 123 if mode == "small" else 3632
        if mode == "miss":
            event["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        if mode == "overflow":
            event["usage"]["completion_tokens"] = 65
        self.wfile.write(b'data: '+json.dumps(event).encode()+b'\\n\\n')
        if mode != "malformed":
            self.wfile.write(b'data: [DONE]\\n\\n')
print("loaded qwen4-local", flush=True)
HTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
"""


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(test_engines.EngineTests.cleanup_temp, temp)
        self.base = Path(temp.name)
        self.mock = self.base / "fake.py"
        self.mock.write_text(FAKE)
        self.fixture = self.base / "4096.json"
        self.fixture.write_text(json.dumps({key: dict(messages=[dict(role="user", content="PRIVATE")],
            stream=True, max_tokens=cap, temperature=0, stream_options={"include_usage": True})
            for key, cap in (("cold", 64), ("warm", 16))}))
        self.enterContext(patch.dict(strata.FIXTURES, {4096: engines.digest(self.fixture)}))
        self.paths = {}
        (self.base / "terminal/serve").mkdir(parents=True)
        (self.base / "venv/Scripts").mkdir(parents=True)
        (self.base / "venv/Lib/site-packages").mkdir(parents=True)
        (self.base / "venv/Lib/site-packages/dep.py").write_bytes(b"pass")
        for name in ("exe", "trunk", "profile", "python", "server", "first", "second"):
            file = self.base / {"server": "terminal/serve/server.py", "python": "venv/Scripts/python"}.get(name, name)
            file.write_bytes(name.encode())
            self.paths[name] = str(file)
        for name in ("pack", "tokenizer"):
            folder = self.base / name
            folder.mkdir()
            for child in ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json"):
                (folder / child).write_bytes(b"tokenizer")
            self.paths[name] = str(folder)
        self.shards = [Path(self.paths.pop(key)) for key in ("first", "second")]
        self.entries = [dict(size=p.stat().st_size, sha256=engines.digest(p)) for p in self.shards]
        self.enterContext(patch.object(strata.quick, "model_files", return_value=(self.shards, self.entries)))

    def pin(self, kind):
        spec = dict(engine=kind, revision=strata.REVISIONS[kind], capacity=4096, fixture=str(self.fixture),
                    model_dir=str(self.base), exe=self.paths['exe'])
        if kind == "strata":
            spec.update(self.paths)
        return strata.register(spec)

    def test_pinning(self):
        for kind in strata.REVISIONS:
            pin = self.pin(kind)
            self.assertEqual(pin, self.pin(kind))
            if kind == "rustingstrata":
                self.assertEqual(pin["cfg"].get("ready_log"), "loaded qwen4-local")
            with self.assertRaises(ValueError):
                strata.register(pin["spec"] | dict(revision="0"*40))
            with self.assertRaises(ValueError):
                strata.register(pin["spec"] | dict(capacity=4097))
            with self.assertRaisesRegex(ValueError, "wrong fixture"):
                strata.register(pin["spec"] | dict(capacity=131072))
            exe = Path(self.paths["exe"])
            exe.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                strata.verify(pin)
            exe.write_bytes(b"exe")
        pin = self.pin("strata")
        (self.base / "terminal/import.py").write_bytes(b"pass")
        with self.assertRaisesRegex(ValueError, "changed"):
            strata.verify(pin)
        pin = self.pin("strata")
        (Path(self.paths["pack"]) / "extra").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "changed"):
            strata.verify(pin)
        self.shards[0].write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Size mismatch"):
            self.pin("rustingstrata")

    def exercise(self, kind, mode):
        pin = self.pin(kind)
        out = self.base / (kind + "-" + mode)
        real = engines.server

        @contextmanager
        def substitute(cfg, capacity, output, timeout):
            self.assertEqual(cfg["model"], "qwen4-local")
            self.assertIn("{port}", " ".join(cfg["argv"]))
            if kind == "strata":
                self.assertIn(self.paths["trunk"], cfg["strata"]["args"])
                self.assertIn(str(self.shards[1]), cfg["strata"]["args"])
                self.assertIn("--config", cfg["argv"])
                self.assertIn("--offline", cfg["argv"])
                self.assertEqual(cfg["strata"]["drafting"], "off")
                self.assertIs(cfg["strata"]["mtp"], False)
                self.assertEqual(cfg["strata"]["qwen4_mtp_mode"], "off")
            else:
                self.assertIn(str(self.shards[0]), cfg["argv"])
                self.assertIn("--gpu", cfg["argv"])
            args = [sys.executable, "-B", str(self.mock), "{port}", mode]
            actual = cfg | dict(argv=args)
            if kind == "rustingstrata":
                actual["sha256"] = engines.digest(Path(sys.executable))
            with real(actual, capacity, output, timeout) as port:
                # Simulate the Windows job PID list on non-Windows test hosts.
                launch = output / "launch.json"
                record = json.loads(launch.read_text(encoding="utf-8"))
                if mode == "modules_error":
                    record["modules_error"] = "PRIVATE"
                    launch.write_text(json.dumps(record), encoding="utf-8")
                if "job_pids" not in record:
                    record["job_pids"] = [record["pid"]]
                    launch.write_text(json.dumps(record), encoding="utf-8")
                yield port

        observations = {
            "again": [{"GPU-private"}, set()],
            "modules_error": [{"GPU-private"}, set()],
            "unknown_release": [{"GPU-private"}, None],
            "ambiguous": [{"GPU-private", "GPU-other"}, set()],
        }.get(mode, [None])
        with (patch.object(engines, "server", substitute),
              patch.object(strata.quick, "device", return_value=dict(busy=0)),
              patch.object(strata, "gpu_rows", side_effect=observations),
              patch.object(engines, "find_spec", return_value=True)):
            result = strata.run(pin, out, timeout=2 if mode == "timeout" else 5)
        self.assertIsInstance(json.loads((out / "launch.json").read_text())["exit_code"], int)
        if kind == "strata":
            native = json.loads((out / "strata.json").read_text())
            self.assertIn("4096", native["args"])
            self.assertEqual((out / "expert-profile.bin").read_bytes(), b"profile")
        self.assertFalse(result["scoreable"])
        self.assertNotIn("GPU-private", json.dumps(result))
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertNotIn(str(self.base), json.dumps(result))
        strata.export(out, result)
        self.assertFalse(json.loads((out / "manifest.json").read_bytes())["scoreable"])
        rows = (out / "attempts.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), len(result["turns"]))
        self.assertEqual(len((out / "attempts.csv").read_text().splitlines()), len(rows) + 1)
        for line in rows:
            self.assertNotIn("PRIVATE", line)
            self.assertIsNone(json.loads(line)["steps"])
            if mode == "again":
                self.assertRegex(json.loads(line)["output_sha256"], r"^[a-f0-9]{64}$")
        return result

    def test_cold_warm_and_reset(self):
        for kind in strata.REVISIONS:
            for mode in ("no_gpu_evidence", "again", "unknown_release", "ambiguous", "modules_error"):
                result = self.exercise(kind, mode)
                self.assertEqual(result["status"], "complete" if mode == "again" else "incomplete")
                self.assertEqual(result["turns"][1]["cached_tokens"], 3500)
                if mode in ("again", "ambiguous", "modules_error"):
                    self.assertGreater(result["ready_s"], 0)
                    self.assertTrue(result["gpu_released"])
                else:
                    self.assertIsNone(result["gpu_released"])

    def test_failed_or_incomplete_attempts(self):
        for kind in strata.REVISIONS:
            for mode in ("startup", "missing", "malformed", "overflow", "miss", "timeout", "small", "short", "full", "thinking"):
                with self.subTest(engine=kind, mode=mode):
                    result = self.exercise(kind, mode)
                    self.assertEqual(result["status"], "incomplete" if mode == "missing" else "failed")
                    if mode == "missing":
                        self.assertIsNone(result["turns"][0]["prompt_tokens"])
                    elif mode == "thinking":
                        self.assertEqual(result["failure"], "output")
                    elif mode in ("small", "full", "miss"):
                        self.assertEqual(result["failure"], "cache")
                        self.assertIn(result["turns"][1]["cached_tokens"], (0, 123, 3632))
                    elif mode in ("short", "overflow"):
                        self.assertEqual(result["failure"], "counts")
                        self.assertIsNotNone(result["turns"][0]["prompt_tokens"])
                    elif mode in ("timeout", "malformed"):
                        self.assertEqual(result["failure"], "timeout" if mode == "timeout" else "stream")
                        self.assertGreater(result["turns"][0]["wall_s"], 0)
                    else:
                        self.assertEqual(result["failure"], "startup" if mode == "startup" else "stream")

    def test_placement(self):
        with patch.object(strata.subprocess, "check_output", return_value="47, GPU-aaa\n23, GPU-bbb\n"):
            self.assertEqual(strata.gpu_rows({23}), {"GPU-bbb"})
            self.assertEqual(strata.gpu_rows({8}), set())
        with patch.object(strata.subprocess, "check_output", return_value="[N/A]"):
            self.assertIsNone(strata.gpu_rows({23}))

class CrossoverTests(unittest.TestCase):
    def test_registration_and_noise(self):
        import strata_report as stats
        from strata_pairs import R, S, schedule

        slots = list(schedule())
        self.assertEqual(len(slots), 135)
        self.assertEqual([s["phase"] for s in slots], ["warmup"]*9 + ["aa"]*54 + ["paired"]*72)
        group = [dict(s, case="cold", status="pass", placement=1, output_sha256="same",
                      wall_s=1 if s["engine"] == R else 2) for s in slots if s["capacity"] == 4096]
        record = stats.compare(group, R, "wall_s")
        self.assertEqual(record["ratio"], [.5]*6)
        self.assertEqual(record["verdict"], "B lower")
        self.assertNotIn("ratio", stats.compare(group, S, "wall_s"))
        self.assertNotIn("ratio", stats.compare([dict(r, case="warm") for r in group], R, "wall_s"))
        self.assertEqual(stats.ratio_summary([1.01]*6, 1.02)["verdict"], "inconclusive")
        self.assertEqual(stats.ratio_summary([.8, 1.3]*3, 1)["verdict"], "inconclusive")
        for change in (dict(status="timeout"), dict(wall_s=None), dict(placement=2), dict(modules=["changed"])):
            altered = [dict(r) for r in group]
            next(r for r in altered if r["engine"] == R and r["phase"] == "paired").update(change)
            self.assertNotIn("ratio", stats.compare(altered, R, "wall_s"))

    def test_public_series(self):
        import strata_report as stats
        from strata_pairs import engines

        root = Path(__file__).resolve().parent / "strata-pairs"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            stats.report(root, out)
            self.assertEqual((root / "summary.md").read_bytes(), (out / "summary.md").read_bytes())
            self.assertEqual((root / "pairs.csv").read_bytes(), (out / "pairs.csv").read_bytes())
            rows = stats.load(root)
            self.assertEqual(len(rows), 270)
            trial = Path(tmp) / "changed"
            trial.mkdir()
            for name in ("manifest.json", "attempts.jsonl", "verified.json"):
                (trial / name).write_bytes((root / name).read_bytes())
            attempts = trial / "attempts.jsonl"
            lines = attempts.read_bytes().splitlines(keepends=True)
            lines[-1] = lines[-2]
            attempts.write_bytes(b"".join(lines))
            with self.assertRaisesRegex(ValueError, "unverified"):
                stats.load(trial)
            check = trial / "verified.json"
            check.write_text(json.dumps(json.loads(check.read_bytes()) | {"attempts_sha256": engines.digest(attempts)}))
            with self.assertRaisesRegex(ValueError, "out of order"):
                stats.load(trial)

    def test_tokenize_deadline(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        import time
        import strata_pairs

        class Drip(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                try:
                    for byte in b'{"tokens": [1,2,3]}':
                        self.wfile.write(bytes([byte]))
                        time.sleep(.04)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Drip) as server:
            thread = threading.Thread(target=server.handle_request, daemon=True)
            server.timeout = 1
            thread.start()
            with self.assertRaises(TimeoutError):
                strata_pairs.tokenize(server.server_port, b"{}", timeout=.2)
            thread.join(2)
            self.assertFalse(thread.is_alive())
