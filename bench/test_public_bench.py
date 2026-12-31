"""Unscored synthetic controls for the public runner."""
import json
from pathlib import Path
import tempfile
import unittest

import public_bench as bench


class PublicBench(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.plan = bench.plan([4096], 1, 60)
        self.plan["synthetic"] = True
        self.rows = list(bench.schedule(self.plan))
        for row in self.rows:
            row.update(status="pass", fitted=True, slots_per_pool=[1, 2, 3], cache_ram_active=True,
                       cache_ram_bytes=512, placement=bench.digest([True, [1, 2, 3]]), manifest_sha256=bench.digest(self.plan),
                       **self.counters(row["case"]))
            if row["case"] == "retry":
                row["interrupted_after"] = 2

    def counters(self, case, *, cached=None, source=None, prefill_s=0.1, **overrides):
        warm = case == "warm"
        wire = dict(request_id="fake", content="ORCHID" if warm else "blue " * 64,
                    finish_reason="stop" if warm else "length", prompt_tokens=3700,
                    completion_tokens=3 if warm else 64, cached_tokens=3500 if warm else 0,
                    ttft_s=0.25, elapsed_s=2, tool_calls=[])
        if cached is not None:
            wire["cached_tokens"] = cached
        timing = dict(request_id="fake", cache_source="active" if warm else "cold", prompt_ids=3700, generated_ids=wire["completion_tokens"],
                      new_ids=3700-wire["cached_tokens"], cached_ids=wire["cached_tokens"],
                      completed=True, decode_s=1, decode_steps=wire["completion_tokens"]-1,
                      prefill_s=prefill_s, first_token_s=0.2)
        if source is not None:
            timing["cache_source"] = source
        timing.update(overrides)
        return bench.measure(case, wire, timing)

    def test_retry_prefill_evidence(self):
        partial = self.rows[-1] | self.counters("retry", cached=3672, source="ram")
        self.assertTrue(bench.valid(partial))
        self.assertEqual(partial["prefill_tps"], 280)
        for change in (dict(cached=3701), dict(cached=3672), dict(source="ram"),
                       dict(new_ids=1), dict(new_ids=False), dict(prefill_s=1),
                       dict(prefill_s=False), dict(prefill_s=float("nan"))):
            kwargs = dict(cached=3700, source="ram-active", prefill_s=0) | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.counters("retry", **kwargs)
        full = self.rows[-1] | self.counters("retry", cached=3700, source="ram-active", prefill_s=0)
        self.assertTrue(bench.valid(full))
        for change in (dict(case="cold"), dict(case="warm", output=3, steps=2, decode_tps=2, s_per_token=.5),
                       dict(cached=3701), dict(cache_source="active"), dict(cache_ram_active=False),
                       dict(prefill_tps=0), dict(prefill_tps=5), dict(prefill_s=1), dict(new_ids=1)):
            with self.subTest(change=change):
                self.assertFalse(bench.valid(full | change))
        for row in [*self.rows, partial, full]:
            for key in bench.METRICS:
                self.assertFalse(bench.valid({k: v for k, v in row.items() if k != key}))
        for key in ("new_ids", "prefill_s"):
            self.assertFalse(bench.valid({k: v for k, v in full.items() if k != key}))

    def test_full_retry_report(self):
        import csv
        self.rows[-1].update(self.counters("retry", cached=3700, source="ram-active", prefill_s=0))
        summary = self.report(self.rows)
        self.assertTrue(bench.report(self.out))
        self.assertIn("A full retry hit skips prefill", summary)
        self.assertIsNone(json.loads((self.out / "attempts.jsonl").read_bytes().splitlines()[-1])["prefill_tps"])
        with (self.out / "attempts.csv").open(encoding="utf8") as f:
            retry = list(csv.DictReader(f))[-1]
        self.assertEqual((retry["status"], retry["prefill_tps"]), ("pass", ""))
        line = next(line for line in summary.splitlines() if "| retry |" in line)
        self.assertEqual(line.split("|")[7].strip(), "n/a")
        self.assertEqual(summary, (self.out / "summary.md").read_text(encoding="utf8"))
        del self.rows[-1]["prefill_tps"]
        self.assertIn("retry — invalid", self.report(self.rows))

    def test_fixtures(self):
        for capacity in bench.CAPACITIES:
            pair = bench.fixtures(capacity)
            self.assertEqual(pair, bench.fixtures(capacity))
            self.assertEqual(pair["warm"]["messages"][-1]["role"], "tool")
            self.assertEqual(pair["cold"]["messages"], pair["warm"]["messages"][:2])

    def test_sample_noise(self):
        import subprocess
        import sys
        folder = Path(bench.__file__).parent / "aa"
        result = self.out / "analysis"
        subprocess.run([sys.executable, "-I", "-B", folder / "noise.py", result], check=True)
        self.assertEqual((folder / "noise.csv").read_bytes(), (result / "noise.csv").read_bytes())
        self.assertIn("262144,cold,wall_s,4,", (result / "noise.csv").read_text(encoding="utf-8"))

        current = self.out / "current"
        subprocess.run([sys.executable, "-I", "-B", folder / "noise.py", current, "--current"], check=True)
        self.assertEqual((folder / "current/noise.csv").read_bytes(), (current / "noise.csv").read_bytes())
        lines = (current / "noise.csv").read_text(encoding="utf8").splitlines()[1:]
        self.assertEqual(len(lines), 48)
        self.assertTrue(all(line.split(",")[3] == "6" and "n/a" not in line for line in lines))

        quality = json.loads((folder / "current/quality.json").read_bytes())
        manifest = json.loads((current / "1a/manifest.json").read_bytes())
        for key in ("source", "profile_sha256", "gguf_sha256", "executable_sha256", "runtime_sha256"):
            self.assertEqual(quality[key], manifest[key])
        self.assertEqual(quality["control"], quality["kld"])
        self.assertEqual(quality["kld"]["count"], 43776)
        self.assertEqual(len({g["gate"] for g in quality["regression"] if g["pass"]}), 8)
        from aa import noise
        # Retry diagnostics may mix full and partial hits without changing cold/warm noise.
        current_path = current / "1a" / "attempts.jsonl"
        samples = list(map(json.loads, current_path.read_bytes().splitlines()))
        samples[4].update(cached=samples[4]["prompt"], cache_source="ram-active",
                          prefill_s=0, new_ids=0, prefill_tps=None)
        current_path.write_bytes(b"".join(bench.encode(r) + b"\n" for r in samples))
        noise.analyze(current)
        self.assertEqual((folder / "current/noise.csv").read_bytes(), (current / "noise.csv").read_bytes())
        path = result / "1a" / "attempts.jsonl"
        other = result / "1b" / "attempts.jsonl"
        previous = other.read_bytes()
        other.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            noise.analyze(result)
        other.write_bytes(previous)
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        for peak in (0, -1, float("inf")):
            rows[2]["vram_mib"] = peak
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            noise.analyze(result)
            self.assertIn("4096,cold,vram_mib,5,n/a", (result / "noise.csv").read_text())

    def test_report(self):
        self.plan["failed_checks"] = ["kld"]
        for r in self.rows:
            r["manifest_sha256"] = bench.digest(self.plan)
        self.rows[2]["status"] = "timeout"
        self.rows[3]["private"] = "/private/secret"
        self.rows[3]["machine_id"] = "machine-secret"
        self.rows[0]["visible_s"] = 1.7
        summary = self.report(self.rows[:-1])
        self.assertIn("Failed checks reported by operator: kld", summary)
        self.assertIn("timeout", summary)
        self.assertIn("missing", summary)
        self.assertIn("synthetic", summary)
        self.assertIn("| 4096 | cold | 0 / 1 | n/a", summary)
        csv = (self.out / "attempts.csv").read_bytes()
        self.assertNotIn(b"secret", csv)
        self.assertEqual(summary, self.report(self.rows[:-1]))
        self.assertEqual(csv, (self.out / "attempts.csv").read_bytes())

    def report(self, rows):
        bench.save(self.out / "manifest.json", self.plan)
        (self.out / "attempts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        bench.report(self.out)
        return (self.out / "summary.md").read_text(encoding="utf-8")

    def test_invalid_evidence(self):
        for key, value in (("visible_s", float("nan")), ("prompt", -2),
                           ("output", 1), ("cached", 100), ("steps", 10000),
                           ("first_token_s", 500), ("output_sha256", "/private")):
            with self.subTest(key=key):
                rows = list(self.rows)
                rows[2] = rows[2] | {key: value}
                self.assertIn("invalid", self.report(rows))
        with self.assertRaises(ValueError):
            self.report(self.rows + self.rows[:1])

    def test_evidence_validation(self):
        cold = self.rows[2].copy()
        self.rows[2].update(slots_per_pool=[3, 2, 1], placement=bench.digest([True, [3, 2, 1]]))
        self.assertIn("mixed_placement", self.report(self.rows))
        for change in (dict(cache_ram_active=False), dict(cache_ram_bytes=1024)):
            self.rows[2] = cold | change
            self.assertIn("mixed_placement", self.report(self.rows))
        self.rows[2] = cold | dict(steps=64, decode_tps=64)
        self.assertIn("mixed_workload", self.report(self.rows))
        self.rows[2] = cold | dict(prefill_retries=1)
        self.assertIn("cold — invalid", self.report(self.rows))
        self.rows[2] = cold
        self.assertIn("warm — invalid", self.report(self.rows[:2] + self.rows[3:]))
        for change in (dict(steps=1, decode_tps=1), dict(cache_source="disk"),
                       dict(slots_per_pool=[]), dict(cache_ram_active=None)):
            self.assertFalse(bench.valid(cold | change))
        self.rows[-1].update(slots_per_pool=[3, 2, 1], placement=bench.digest([True, [3, 2, 1]]))
        self.assertNotIn("mixed_placement", self.report(self.rows))
        self.rows[2] = cold | dict(prompt=3699, new_ids=3699, prefill_tps=36990)
        self.assertIn("warm — mixed_workload", self.report(self.rows))
        self.rows[2] = cold
        del self.rows[-1]["interrupted_after"]
        self.assertIn("retry — invalid", self.report(self.rows))
        self.plan["synthetic"] = False
        with self.assertRaisesRegex(ValueError, "build"):
            self.report([])

    def test_output_and_reuse(self):
        cold, warm = self.rows[2:4]
        self.assertFalse(bench.valid(cold | {"output": 63, "steps": 62}))
        self.assertFalse(bench.valid(warm | {"cached": 0}))
        for case, text, finish in (("cold", "blue " * 64, "stop"), ("warm", "wrong", "stop")):
            wire = dict(request_id="id", content=text, finish_reason=finish, tool_calls=[],
                        prompt_tokens=3700, cached_tokens=3500, completion_tokens=3, ttft_s=.2, elapsed_s=1)
            log = dict(request_id="id", cache_source="active", completed=True, prompt_ids=3700, cached_ids=3500,
                       generated_ids=3, new_ids=200, decode_steps=3, decode_s=.6, prefill_s=.1, first_token_s=.1)
            sample = bench.measure(case, wire, log)
            self.assertFalse(sample["correct"])
            self.assertEqual(sample["s_per_token"], .3)

    def test_build_identity(self):
        source = "7" * 40
        folder = self.out / "bin"
        folder.mkdir()
        exe = folder / "qwenstein.exe"
        files = {}
        for name in (exe.name, "qwenstein_backend.dll", "qwenstein_ggml.dll", "cudart64_13.dll"):
            (folder / name).write_bytes(source.encode())
            files[name] = dict(sha256=bench.engines.digest(folder / name))
        bench.save(self.out / "package-inputs.json", dict(files=files, source_sha=source))
        self.assertEqual(bench.build_hashes(exe, source)[0], files[exe.name]["sha256"])
        with self.assertRaises(ValueError):
            bench.build_hashes(exe, "0" * 40)
        (folder / "qwenstein_backend.dll").write_bytes(b"stale")
        with self.assertRaises(ValueError):
            bench.build_hashes(exe, source)

    def test_interrupted_file(self):
        self.report(self.rows)
        with (self.out / "attempts.jsonl").open("ab") as f:
            f.write(b'{"partial":')
        self.assertFalse(bench.report(self.out))
        self.rows[0]["manifest_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.report(self.rows)

    def test_collect(self):
        from unittest.mock import patch
        import sys
        server = self.out / "stub.py"
        server.write_text(STUB, encoding="utf-8")
        cfg = dict(argv=[sys.executable, "-I", "-B", str(server), "{port}"])
        with patch.object(bench, "sample", return_value=None):
            self.assertTrue(bench.collect(cfg, self.plan, self.out / "bundle"))
        public = self.out / "bundle/public"
        rows = list(map(json.loads, (public / "attempts.jsonl").read_bytes().splitlines()))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[-1]["interrupted_after"], 1)
        self.assertEqual(rows[-1]["cached"], rows[-1]["prompt"])
        self.assertIsNone(rows[-1]["prefill_tps"])
        self.assertEqual(rows[0]["output_sha256"], rows[2]["output_sha256"])
        for file in public.iterdir():
            data = file.read_bytes()
            for secret in (b"private-id", b"local-path", b"ORCHID"):
                self.assertNotIn(secret, data)

        self.assertEqual([r["prefill_retries"] for r in rows], [0] * 5)
        server.write_text(STUB.replace("        print('qwenstein request timing'",
                                       """        if warm: print('prefill retry {}', flush=True)
        print('qwenstein request timing'"""), encoding="utf-8")
        with patch.object(bench, "sample", return_value=None):
            self.assertFalse(bench.collect(cfg, self.plan, self.out / "recovered"))
        rows = list(map(json.loads, (self.out / "recovered/public/attempts.jsonl").read_bytes().splitlines()))
        self.assertEqual(rows[1]["status"], "prefill_recovered")
        self.assertEqual(rows[1]["prefill_retries"], 1)

    def test_terminal_timeout_and_cancel_recovery(self):
        from unittest.mock import patch
        import sys
        server = self.out / "terminal.py"
        server.write_text(STUB.replace('        def send(**kwargs):', """        if not cancel and 'retry' not in os.getcwd():
            print('CPU timeout {"class":"finished_late","private":"secret"}')
            print('prefill retry {}')
            print('CPU timeout {"class":"finished_late"}')
            print('qwenstein request timing', json.dumps(dict(request_id=request, completed=False)), flush=True)
            self.send_error(500)
            return
        if cancel:
            print('prefill retry {}', flush=True)
        def send(**kwargs):"""), encoding='utf-8')
        cfg = dict(argv=[sys.executable, "-I", "-B", str(server), "{port}"])
        with patch.object(bench, 'sample', return_value=None):
            self.assertFalse(bench.collect(cfg, self.plan, self.out / 'terminal'))
        data = (self.out / 'terminal/public/attempts.jsonl').read_bytes()
        self.assertNotIn(b'secret', data)
        cold, warm, _, _, retry = map(json.loads, data.splitlines())
        self.assertEqual(cold['status'], 'cpu_timeout')
        self.assertEqual((cold['prefill_retries'], cold['cpu_timeouts']), (1, 2))
        self.assertEqual(warm['status'], 'skipped')
        self.plan['retry_accounting'] = 'per-request'
        for r in self.rows:
            r.update(manifest_sha256=bench.digest(self.plan), prefill_retries=0)
        self.assertIn("retry — invalid", self.report(self.rows))
        self.rows[-1]["interrupted_prefill_retries"] = 0
        del self.rows[2]["prefill_retries"]
        self.assertIn("cold — invalid", self.report(self.rows))
        self.assertEqual(retry['status'], 'prefill_recovered')
        self.assertEqual((retry['interrupted_prefill_retries'], retry['prefill_retries']), (1, 0))

        server.write_text(server.read_text(encoding="utf8").replace(
            "if not cancel and 'retry' not in os.getcwd():", "if cancel:"), encoding="utf8")
        with patch.object(bench, "sample", return_value=None):
            self.assertFalse(bench.collect(cfg, self.plan, self.out / "early"))
        last = json.loads((self.out / "early/public/attempts.jsonl").read_bytes().splitlines()[-1])
        self.assertEqual(last["status"], "cpu_timeout")
        self.assertEqual((last["interrupted_prefill_retries"], last["cpu_timeouts"]), (1, 2))
        self.assertNotIn("prefill_retries", last)

    def test_peak_evidence(self):
        import csv
        for count, peak in [(0, 100), (True, 100), (1, 0), (1, -1)]:
            self.rows[2].update(samples=count, vram_mib=peak)
            self.report(self.rows)
            with (self.out / 'attempts.csv').open(encoding='utf8') as f:
                self.assertEqual(list(csv.DictReader(f))[2]['vram_mib'], '')

    def test_teardown_after_failed_cold(self):
        from contextlib import contextmanager
        from unittest.mock import patch

        @contextmanager
        def broken(*args, **kwargs):
            yield 1234
            raise TimeoutError("teardown")

        def fail(port, launch, row, body, timeout):
            row["status"] = "invalid"

        policy = dict(capacity=4096, fitted=True, slots_per_pool=[1, 2, 3],
                      cache_ram_active=True, cache_ram_bytes=512)
        with (patch.object(bench.engines, "server", broken),
              patch.object(bench, "log_entry", return_value=policy),
              patch.object(bench, "attempt", fail),
              self.assertRaisesRegex(TimeoutError, "teardown")):
            bench.collect({}, self.plan, self.out / "bundle")
        data = (self.out / "bundle/public/attempts.jsonl").read_bytes()
        cold, warm = map(json.loads, data.splitlines())
        self.assertEqual(cold["status"], "invalid")
        self.assertEqual(warm["measurement_status"], "skipped")
        self.assertEqual(warm["status"], "teardown_failed")

    def test_startup_failure(self):
        cfg = dict(argv=["missing"])
        self.assertFalse(bench.collect(cfg, self.plan, self.out / "bundle"))
        rows = (self.out / "bundle/public/attempts.jsonl").read_bytes().splitlines()
        self.assertEqual([json.loads(r)["status"] for r in rows],
                         ["failed", "skipped", "failed", "skipped", "failed"])


STUB = r"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json, os, sys

print('qwenstein server policy', json.dumps(dict(capacity=4096, fitted=True,
      cache_ram_active=True, cache_ram_bytes=512, slots_per_pool=[1,2,3], profile='local-path')), flush=True)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"qwen4-local"}]}')

    def do_POST(self):
        self.server.count += 1
        request = 'private-id-%d-%d' % (os.getpid(), self.server.count)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        warm = body["messages"][-1]["role"] == "tool"
        cancel = "retry" in os.getcwd() and self.server.count == 1
        full = "retry" in os.getcwd() and not cancel
        cached, generated = (3500, 3) if warm else (0, 1 if cancel else 64)
        if full:
            cached = 3700
        def send(**kwargs):
            data = json.dumps(dict(id=request, **kwargs))
            self.wfile.write(b"data: " + data.encode() + b"\n\n")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        send(choices=[dict(delta={"content": "ORCHID" if warm else "blue " * 64})])
        if not cancel:
            send(choices=[dict(delta={}, finish_reason="stop" if warm else "length")])
            send(choices=[], usage=dict(prompt_tokens=3700, completion_tokens=generated,
                 prompt_tokens_details=dict(cached_tokens=cached)))
            self.wfile.write(b"data: [DONE]\n\n")
        print('qwenstein request timing', json.dumps(dict(request_id=request, completed=not cancel,
              cache_source="ram-active" if full else "active" if cached else "cold",
              prompt_ids=3700, cached_ids=cached, generated_ids=generated, new_ids=3700-cached,
              decode_s=1, decode_steps=generated-1, first_token_s=.000001, prefill_s=0 if full else .0000005)), flush=True)

server = HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler)
server.count = 0
server.serve_forever()
"""
