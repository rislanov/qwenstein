import json
import os
from pathlib import Path
import http.client
import struct
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import engines


FAKE = """
import http.server, os, sys
assert 'QWEN_ON_DEMAND' not in os.environ
assert 'QWENSTEIN_ENGINE_REPLAY_IDS' not in os.environ
assert sys.argv[2] == '131072'
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/v1/models'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(sys.argv[3].encode())
http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""


class EngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.cleanup_temp, temp)
        self.out = Path(temp.name)
        script = self.out / "fake server.py"
        script.write_text(FAKE)
        self.cfg = dict(argv=[sys.executable, "-B", str(script), "{port}", "{capacity}",
                              '{"data":[{"id":"qwen4-local"}]}'])

    @staticmethod
    def cleanup_temp(temp):
        # Windows may briefly retain inherited file handles after process exit.
        deadline = monotonic() + 2
        while True:
            try:
                temp.cleanup()
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or monotonic() >= deadline:
                    raise
                sleep(0.05)

    @patch.dict(os.environ, QWEN_ON_DEMAND="1", QWENSTEIN_ENGINE_REPLAY_IDS="1")
    def test_ready_cleanup_on_client_error(self):
        with self.assertRaisesRegex(ValueError, "client"):
            with engines.server(self.cfg, 131072, self.out, 5) as port:
                record = json.loads((self.out / "launch.json").read_text())
                self.assertEqual(record["port"], port)
                self.assertEqual(len(record["sha256"]), 64)
                raise ValueError("client")
        record = json.loads((self.out / "launch.json").read_text())
        self.assertIsInstance(record["exit_code"], int)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            with self.assertRaises((OSError, http.client.HTTPException)):
                connection.request("GET", "/v1/models")
                connection.getresponse()
        finally:
            connection.close()
        self.assertIn("/v1/models", (self.out / "server.log").read_text())

    def test_wrong_alias_cannot_be_ready(self):
        self.cfg["argv"][-1] = '{"data":[{"id":"another"}]}'
        with self.assertRaises(TimeoutError):
            with engines.server(self.cfg, 131072, self.out, 0.8):
                self.fail("accepted a different model")

    def test_windows_job_close_reaps_server(self):
        if os.name != "nt":
            # Exercise the setup contract against a fake kernel on other hosts.
            kernel = Mock()
            kernel.CreateJobObjectW.return_value = 42

            def set_limits(job, info_class, address, size):
                self.assertEqual((job.value, info_class), (42, 9))
                self.assertEqual(struct.unpack_from("<I", engines.ct.string_at(address, size), 16), (0x2000,))
                return 1

            kernel.SetInformationJobObject.side_effect = set_limits
            self.assertEqual(engines.windows_job(kernel).value, 42)
            kernel.SetInformationJobObject.assert_called_once()
            return
        kernel = engines.ct.WinDLL("kernel32", use_last_error=True)
        with subprocess.Popen([sys.executable, "-I", "-B", "-c", "input()"],
                              stdin=subprocess.PIPE) as process:
            try:
                job = engines.windows_job(kernel)
                try:
                    assigned = kernel.AssignProcessToJobObject(job, engines.ct.c_void_p(int(process._handle)))
                    self.assertTrue(assigned)
                finally:
                    kernel.CloseHandle(job)
                process.wait(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=3)

    def test_bad_hash_does_not_launch(self):
        self.cfg["sha256"] = "0" * 64
        self.assertFalse(engines.inventory(self.cfg)["available"])
        with self.assertRaisesRegex(engines.Unavailable, "SHA"):
            with engines.server(self.cfg, 131072, self.out, 2):
                self.fail("launched despite mismatched SHA")

    def test_seed_only_compiled_cuda_code(self):
        cubin = self.out / "fixture.cubin"
        cubin.write_bytes(b"compiled kernel")
        self.cfg["rusting_cubin"] = str(cubin)
        with engines.server(self.cfg, 131072, self.out, 5):
            seeded = self.out / "server-home" / "rusting_strata"
            self.assertEqual(list(seeded.iterdir()), [seeded / cubin.name])
            self.assertEqual((seeded / cubin.name).read_bytes(), cubin.read_bytes())
        self.assertIn(str(cubin), engines.inventory(self.cfg)["artifacts"])

    def test_registered_pack(self):
        pack = self.out/"pack"
        pack.mkdir()
        (pack/"data").write_bytes(b"source")
        self.cfg["required"] = [str(pack)]
        self.cfg["registration"] = engines.inventory(self.cfg)
        (pack/"extra").write_bytes(b"new")
        with self.assertRaisesRegex(engines.Unavailable, "inventory"):
            with engines.server(self.cfg,131072,self.out,2):
                self.fail("changed pack accepted")

    def test_load(self):
        data = {"qwenstein": {"role": "candidate", "argv": ["{first}", "{second}"]}}
        configs = engines.load(data, ("first.gguf", "second.gguf"))
        self.assertEqual(set(configs), {"qwenstein"})
        self.assertEqual(configs["qwenstein"]["argv"], ["first.gguf", "second.gguf"])
        self.assertEqual(configs["qwenstein"]["role"], "candidate")
        json.dumps(configs)
