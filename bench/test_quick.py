"""Offline tests for the preliminary Quick workflow."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import quick


COMMIT = "a12345bc" * 5
RELEASE = {"tag_name": "v1.2.0", "draft": False, "prerelease": False,
           "published_at": "2026-12-16T10:00:00Z", "html_url": "https://example.invalid/tag"}


class QuickTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "local model"
        self.base.mkdir()
        self.parts = [self.base / ("part%d.gguf" % i) for i in (1, 2)]
        self.entries = [{"path": p.name, "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest(),
                         "url": "https://example.invalid/" + p.name} for p in self.parts]
        for p in self.parts:
            p.write_bytes(b"abc")
        self.out = self.base / "evidence"

    def test_prepare_reuses_both_shards_and_fetches_only_missing(self):
        with patch.object(quick.restore, "urlopen", side_effect=lambda *a, **kw: self.parts[0].open("rb")) as get:
            quick.prepare(self.parts, self.entries, True)
            get.assert_not_called()
            self.parts[1].unlink()
            with self.assertRaises(FileNotFoundError):
                quick.prepare(self.parts, self.entries, False)
            quick.prepare(self.parts, self.entries, True)
            quick.prepare(self.parts, self.entries, True)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(get.call_args.args[0], self.entries[1]["url"])
            self.assertEqual(self.parts[1].read_bytes(), b"abc")

    def test_bad_existing_shard_stops_before_fetch(self):
        self.parts[0].unlink()
        self.parts[1].write_bytes(b"xyz")
        with patch.object(quick.restore, "urlopen") as get, self.assertRaises(ValueError):
            quick.prepare(self.parts, self.entries, True)
        get.assert_not_called()
        self.assertEqual(self.parts[1].read_bytes(), b"xyz")

    def test_bad_download_never_published(self):
        self.parts[1].unlink()
        self.parts[0].write_bytes(b"bad")
        with patch.object(quick.restore, "urlopen", return_value=self.parts[0].open("rb")), self.assertRaises(ValueError):
            quick.prepare(self.parts[1:], self.entries[1:], True)
        self.assertFalse(self.parts[1].exists())
        import io
        with patch.object(quick.restore, "urlopen", return_value=io.BytesIO(b"abc")):
            quick.prepare(self.parts[1:], self.entries[1:], True)
        self.assertEqual(self.parts[1].read_bytes(), b"abc")

    def test_verified_download_survives_publish_failure_and_retries(self):
        import io
        self.parts[1].unlink()
        publish = "rename" if quick.os.name == "nt" else "link"
        with (patch.object(quick.restore, "urlopen", return_value=io.BytesIO(b"abc")),
              patch.object(quick.os, publish, side_effect=OSError("publication failed")),
              self.assertRaises(OSError)):
            quick.prepare(self.parts, self.entries, True)
        self.assertEqual(self.parts[1].with_suffix(".gguf.partial").read_bytes(), b"abc")
        with patch.object(quick.restore, "urlopen", side_effect=AssertionError("download repeated")):
            quick.prepare(self.parts, self.entries, True)
        self.assertEqual(self.parts[1].read_bytes(), b"abc")

    def test_no_stable_release_requires_accessible_repository(self):
        miss = subprocess.CompletedProcess([], 1, "", "HTTP 404")
        empty = subprocess.CompletedProcess([], 0, "[]", "")
        for second, error in [(empty, ValueError), (miss, RuntimeError)]:
            with patch.object(subprocess, "run", side_effect=[miss, second]) as call, self.assertRaises(error):
                quick.release("Qwenstein")
            self.assertEqual(call.call_args.args[0][-1], "repos/rislanov/qwenstein/releases?per_page=1")

    def test_release_and_commit_gate(self):
        with patch.object(quick, "github", side_effect=[RELEASE, {"sha": COMMIT}]):
            self.assertEqual(quick.release("llama.cpp")["commit"], COMMIT)
        for bad in ({"draft": True}, {"tag_name": "nightly"}, {"prerelease": True}, {"tag_name": "v2-rc1"}, {"tag_name": "b12345"}):
            with patch.object(quick, "github", return_value=RELEASE | bad):
                with self.assertRaises(ValueError):
                    quick.release("llama.cpp")

    def test_offline_plan_does_not_change_checkout_or_contact_github(self):
        before = quick.REGISTRY.read_bytes()
        run = subprocess.run([sys.executable, "-B", quick.__file__, "plan", "--offline",
                              "--model-dir", self.base], text=True, timeout=15, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        plan = json.loads(run.stdout)
        self.assertEqual(len(plan["engines"]), 4)
        self.assertTrue(all(row["release"] == "unchecked" for row in plan["engines"].values()))
        self.assertFalse(plan["scoreable"])
        self.assertEqual(quick.REGISTRY.read_bytes(), before)

    def test_download_deadline_before_eof(self):
        import io
        self.parts[1].unlink()
        with (patch.object(quick.restore, "urlopen", return_value=io.BytesIO(b"abc")),
              patch.object(quick.restore, "monotonic", side_effect=[0, 1, 15000]),
              self.assertRaises(ValueError)):
            quick.prepare(self.parts, self.entries, True)
        self.assertFalse(self.parts[1].exists())

    def test_wrong_binary_not_executed(self):
        with patch.object(quick.subprocess, "run") as run, self.assertRaises(ValueError):
            quick.check_binary(self.parts[0], "0"*64, COMMIT)
        run.assert_not_called()

    def test_stale_binary_refused(self):
        with patch.object(quick.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout="version: 1.2.0 (build 123, commit deadbeef)", stderr="")), self.assertRaises(ValueError):
            quick.check_binary(self.parts[0], self.entries[0]["sha256"], COMMIT)

    def test_matching_binary_and_uppercase_digest(self):
        version = "version: 1.2.0 (build 123, commit a12345bc)"
        with patch.object(quick.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout="", stderr=version)):
            self.assertEqual(quick.check_binary(self.parts[0], self.entries[0]["sha256"].upper(), COMMIT), version)

    def test_offline_report_requires_complete_evidence(self):
        self.out.mkdir()
        quick.save(self.out / "diagnostic.json", dict(mode="probe", scoreable=False, status="complete"))
        for n in (1, 2):
            quick.save(self.out / f"request-{n}.json", dict(status="ok", attempt=n, reason="",
                       prompt_tokens=4096, completion_tokens=128, cached_tokens=0, ttft_ms=1, finish_reason="length"))
        with self.assertRaises(ValueError):
            quick.report(self.out)

    def test_report_requires_approved_cuda_module_for_shared_build(self):
        self.out.mkdir()
        approved = self.base / "bundle"
        backend = str(approved / "ggml-cuda.dll")
        exe = str(approved / "llama-server.exe")
        static = {exe: "c" * 64}
        shared = static | {str(approved / "ggml.dll"): "a" * 64}
        outside = str(self.base / "ggml-cuda.dll")
        meta = dict(mode="probe", scoreable=False, status="complete", server_sha256="c" * 64)
        for n in (1, 2):
            quick.save(self.out / f"request-{n}.json", dict(status="ok", attempt=n, reason="",
                       prompt_tokens=4096, completion_tokens=128, cached_tokens=0, ttft_ms=1, finish_reason="length"))
            (self.out / f"request-{n}.sse").touch()
        (self.out / "fixture.json").touch()
        (self.out / "server.log").touch()
        for case, evidence, status in (
            ("static", {"loaded_non_system_sha256": static}, "ok"),
            ("approved", {"loaded_non_system_sha256": shared | {backend: "b" * 64}}, "ok"),
            ("snapshot failed", {"modules_error": "denied"}, "failed"),
            ("snapshot missing", {}, "failed"),
            ("empty snapshot", {"loaded_non_system_sha256": {}}, "failed"),
            ("wrong executable hash", {"loaded_non_system_sha256": {exe: "d" * 64}}, "failed"),
            ("shared CPU only", {"loaded_non_system_sha256": shared}, "failed"),
            ("foreign DLL", {"loaded_non_system_sha256": shared | {outside: "b" * 64}}, "failed"),
            ("mixed DLLs", {"loaded_non_system_sha256": static | {backend: "b" * 64,
                          str(self.base / "llama.dll"): "a" * 64}}, "failed"),
            ("foreign mtmd", {"loaded_non_system_sha256": shared | {backend: "b" * 64,
                             str(self.base / "mtmd.dll"): "a" * 64}}, "failed"),
            ("foreign llama component", {"loaded_non_system_sha256": shared | {backend: "b" * 64,
                                        str(self.base / "llama-common.dll"): "a" * 64}}, "failed"),
        ):
            with self.subTest(case=case):
                quick.save(self.out / "launch.json", dict(path=exe, sha256="c" * 64, **evidence))
                meta["hashes"] = {p.name: quick.engines.digest(p) for p in self.out.iterdir()
                                  if p.name != "diagnostic.json"}
                quick.save(self.out / "diagnostic.json", meta)
                result = quick.report(self.out)
                self.assertEqual(result["status"], status)
                if status == "ok":
                    self.assertEqual(result["loaded_non_system_sha256"], evidence["loaded_non_system_sha256"])

    def test_context_and_build_must_match(self):
        props = {"default_generation_settings": {"n_ctx": 131072}, "total_slots": 1,
                 "build_info": "b999-a12345bc"}
        quick.check_props(props, COMMIT, "expected")
        for change in ({"default_generation_settings": {"n_ctx":4096}}, {"total_slots": 2},
                       {"build_info":"b999-bad00bad"}, {"build_info":"unknown"}, {"model_alias":"wrong"}):
            with self.assertRaises(ValueError):
                quick.check_props(props | change, COMMIT, "expected")

    def test_metadata_trickle_obeys_total_deadline(self):
        from test_quick_probe import server

        def respond(wire):
            wire.write(b"{}")
            for _ in range(30):
                wire.write(b" ")
                wire.flush()
                sleep(0.05)

        with server(respond) as (port, _):
            start = monotonic()
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                quick.api(port, "/tokenize", {}, start + 0.35)
            self.assertLess(monotonic() - start, 1)

    def test_offline_end_to_end_diagnostic_and_replay(self):
        from types import SimpleNamespace
        from test_quick_probe import VALID
        fake = self.base / "fixture server.py"
        fake.write_text(FAKE.replace("PROBE_RESPONSE", repr(VALID)), encoding="utf-8")
        args = SimpleNamespace(server=Path(sys.executable), server_sha256=quick.engines.digest(Path(sys.executable)),
                               out=self.out)
        original = quick.launch_args

        def command(*values):
            argv = original(*values)
            self.assertIn("--offline", argv)
            self.assertIn("--no-cache-prompt", argv)
            self.assertNotIn("--model-url", argv)
            return [sys.executable, "-I", "-B", str(fake), *argv[1:]]

        before = quick.REGISTRY.read_bytes()
        # The fake server does not need the machine-wide GPU lock.
        with (patch.object(quick, "socket"),
              patch.object(quick, "release", return_value={"tag":"v1.2.0", "commit":COMMIT}),
              patch.object(quick, "check_binary", return_value="mock"),
              patch.object(quick, "stand", return_value={"test":True}),
              patch.object(quick, "check_modules"),
              patch.object(quick, "launch_args", side_effect=command)):
            result = quick.diagnose(args, self.parts, self.entries)
            with self.assertRaises(FileExistsError):
                quick.diagnose(args, self.parts, self.entries)
        self.assertEqual(result["status"], "ok", result)
        with patch.object(quick, "check_modules"):
            self.assertEqual(result, quick.report(self.out))
        self.assertFalse(result["scoreable"])
        self.assertEqual(len(result["requests"]), 2)
        self.assertEqual(quick.REGISTRY.read_bytes(), before)
        launch = json.loads((self.out/"launch.json").read_text())
        self.assertIn("exit_code", launch)
        (self.out/"request-2.sse").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            quick.report(self.out)

    def test_failed_probe_preserves_diagnostic(self):
        from types import SimpleNamespace
        args = SimpleNamespace(out=self.out, server=Path(sys.executable), server_sha256="f"*64)
        with patch.object(quick, "socket"), patch.object(quick, "stand", side_effect=ValueError("busy")):
            result = quick.diagnose(args, self.parts, self.entries)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["scoreable"])
        self.assertIn("busy", result["reason"])
        self.assertEqual(quick.report(self.out), result)

    def test_fixture_fails_unreachable_length(self):
        def request(port, route, data, deadline):
            return {"prompt":"unchanged"} if route == "/apply-template" else {"tokens":[1]}
        with patch.object(quick, "api", side_effect=request):
            with self.assertRaises(ValueError):
                quick.fixture(1)


FAKE = r"""
import json, sys
from http.server import HTTPServer, BaseHTTPRequestHandler

def flag(key):
    return sys.argv[sys.argv.index(key) + 1]

class Handler(BaseHTTPRequestHandler):
    def reply(self, obj):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"data":[{"id":flag("--alias")}]})
        elif self.path == "/health":
            if getattr(self.server, "warming", True):
                self.server.warming = False
                self.send_error(503)
            else:
                self.server.ready = True
                self.reply({"status":"ok"})
        elif self.path == "/props":
            assert self.server.ready
            self.reply({"total_slots":1, "model_path":flag("--model"), "build_info":"b42-a12345bc",
                        "default_generation_settings":{"n_ctx":131072}, "model_alias":flag("--alias")})
        else:
            self.send_error(404)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        if self.path == "/apply-template":
            self.reply({"prompt":body["messages"][0]["content"]})
        elif self.path == "/tokenize":
            self.reply({"tokens":[1] * len(body["content"].split())})
        elif self.path == "/v1/chat/completions":
            assert len(body["messages"][0]["content"].split()) == 4096
            assert body["model"] == flag("--alias")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(PROBE_RESPONSE)
        else:
            self.send_error(404)

HTTPServer(("127.0.0.1",int(flag("--port"))),Handler).serve_forever()
"""
