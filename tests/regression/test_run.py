"""Offline tests of the portable regression entry point."""

from contextlib import nullcontext, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import http_cases
import run
from inputs import verify_tokenizer_tree
from validate import digest


class RunnerTest(unittest.TestCase):
    def test_cache_request_preserves_exhausted_deadline(self):
        runtime = SimpleNamespace(deadline=monotonic() - 1)
        with self.assertRaisesRegex(TimeoutError, "Regression deadline exceeded"):
            http_cases.send(runtime, 1, http_cases.request([]), http_cases.exchange)

    def test_g9_timeout_preserves_partial_turn(self):
        for expired in (True, False):
            with self.subTest(expired=expired), tempfile.TemporaryDirectory() as directory:
                runtime = SimpleNamespace(deadline=monotonic() + (-1 if expired else 1),
                                          server=lambda *_args, **_kwargs: nullcontext(1))
                out = Path(directory)
                fixture = {"request": http_cases.request([]) | {"tools": []}}
                partial = [{"line": ": keep-alive\n", "elapsed_s": 0.1}]

                def timed_out(_port, _body, _key, _deadline, row):
                    row["keepalive_events"] = partial
                    raise TimeoutError("Chat request deadline exceeded")

                with patch.object(http_cases, "exchange", timed_out), self.assertRaises(TimeoutError):
                    http_cases.g9(out, runtime, fixture, lambda *_args: [1])
                record = json.loads((out / "g9-turns.json").read_bytes())
                self.assertIs(record["pass"], False)
                self.assertIn("TimeoutError", record["error"])
                turn, = record["turns"]
                self.assertEqual(turn["expected_prompt_ids"], 1)
                self.assertEqual(turn.get("keepalive_events", []), [] if expired else partial)

    def test_control_requires_independent_full_sha(self):
        for rev in ["a" * 40, "b" * 7, "Z" * 40]:
            with self.assertRaisesRegex(ValueError, "distinct control"):
                run.control_files(None, None, None, rev, "a" * 40)

    def test_control_failure_keeps_a_failed_run_receipt(self):
        for error, status in ((ValueError("Control digest mismatch"), 1),
                              (subprocess.TimeoutExpired("control.exe", 270), 124),
                              (TimeoutError("Control deadline exceeded"), 124)):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                profile = root / "default.qprof"
                profile.write_text("profile")
                inputs = SimpleNamespace(profile=profile, corpus=root / "corpus.json", oracle=root / "oracle",
                                         g9=root / "g9.json", ref=root / "cpu", shards=[root / "a", root / "b"])
                out = root / "out"
                command = [run.__file__, str(out), "--inputs-root", str(root),
                           "--build-manifest", str(run.REFERENCE), "--control-manifest", str(root / "control.json"), "--control-sha", "b"*40,
                           "--source-sha", "a" * 40]
                with patch.object(sys, "argv", command), patch.object(sys, "platform", "win32"), \
                        patch.object(run, "load", return_value=inputs), patch.object(run, "verify_build"), \
                        patch.object(run, "control_files"), patch.object(run, "read", return_value={}), \
                        patch.object(run.shutil, "disk_usage", return_value=SimpleNamespace(free=21 << 30)), \
                        patch.object(run, "write_tapes", return_value={131072: root / "tape"}), \
                        patch.object(run, "Runtime"), patch.object(run, "fixed", side_effect=error), \
                        redirect_stderr(StringIO()), \
                        self.assertRaises(SystemExit) as stopped:
                    run.main()
                receipt = json.loads((out / "run.json").read_bytes())
                self.assertEqual((stopped.exception.code, receipt["exit"]), (status, status))
                self.assertIn(str(error), receipt["error"])
                self.assertFalse((out / "runtime.json").exists())

    def test_help_without_external_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-B", run.__file__, "--help"]
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--inputs-root", result.stdout)
        self.assertIn("--preflight", result.stdout)

    def test_generated_tapes_have_matching_prefixes_and_fixed_targets(self):
        from inputs import generated_tapes
        corpus = Path(run.ROOT) / "tests/quality/kld/corpus.json"
        tapes = generated_tapes(corpus)
        self.assertEqual(set(tapes), {65536, 131072, 262144})
        longest = json.loads(tapes[262144])
        self.assertEqual(len(longest["targets"]), 2048)
        self.assertGreater(len(set(longest["targets"])), 100)
        for depth, raw in tapes.items():
            tape = json.loads(raw)
            self.assertEqual(tape["capacity"], depth)
            self.assertEqual(len(tape["cold"]), depth - 4096)
            self.assertEqual(tape["cold"], longest["cold"][:depth - 4096])
            self.assertEqual(tape["targets"], longest["targets"])
        self.assertEqual(tapes, generated_tapes(corpus))

    def test_missing_input_fails_before_loading_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "inputs.lock.json"
            lock.write_text('{"files": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "GGUF weights"):
                run.load(root, lock)
            command = [sys.executable, "-O", "-B", run.__file__, str(root / "report"), "--inputs-root", str(root),
                       "--inputs-lock", str(lock), "--build-manifest", str(root / "build.json"),
                       "--control-manifest", str(root / "control.json"), "--control-sha", "b"*40, "--source-sha", "a" * 40, "--preflight"]
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=20)
            self.assertFalse((root / "report").exists())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checkout input lock", result.stderr)

    def test_regression_load_needs_only_the_three_quick_logit_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = run.ROOT / "inputs.lock.json"
            quick = json.loads((run.ROOT / "tests/quality/kld/corpus.json").read_bytes())["quick"]
            expected = {f"ref_cpu/{case}.bin" for case in quick}
            seen = set()
            def check(base, entry):
                path = Path(entry["path"])
                if entry["purpose"] == "Full KLD CPU logits":
                    seen.add("/".join(path.parts[-3:]))
                return base / path
            with patch("inputs.registered_input", side_effect=check), patch("inputs.verify_tokenizer_tree"), \
                    patch("inputs.load_encoder"):
                corpus = root / "qwenstein/tests/quality/kld/corpus.json"
                corpus.parent.mkdir(parents=True)
                corpus.write_text(json.dumps({"quick": quick}))
                data = run.load(root, lock)
            self.assertEqual(data.ref.name, "ref_cpu")
            self.assertEqual(seen, expected)

    def test_tokenizer_import_tree_has_only_verified_wheel_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            oracle = root / "oracle"
            deps = oracle / "deps"
            deps.mkdir(parents=True)
            code = b"value = 3\n"
            wheel = root / "dependency.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("dependency.py", code)
            installed = deps / "dependency.py"
            installed.write_bytes(code)
            entries = [{"source": "pypi", "path": wheel.name, "size": wheel.stat().st_size, "sha256": digest(wheel)}]
            verify_tokenizer_tree(root, entries, oracle)
            installed.write_bytes(b"value = 4\n")
            with self.assertRaisesRegex(ValueError, "dependency drift"):
                verify_tokenizer_tree(root, entries, oracle)
            installed.write_bytes(code)
            (deps / "extra.py").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Unexpected tokenizer dependency files"):
                verify_tokenizer_tree(root, entries, oracle)


if __name__ == "__main__":
    unittest.main()
