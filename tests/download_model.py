"""Windows Level 0 test, launched by verification_tests.rs."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading


class Loopback(BaseHTTPRequestHandler):
    def do_GET(self):
        start = int(self.headers.get("Range", "bytes=0-")[6:-1])
        calls.append((self.path, start))
        if self.path == "/short":
            # A valid HTTP response whose body is smaller than the pinned shard.
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ab")
            return
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-5/6")
        self.send_header("Content-Length", str(6 - start))
        self.end_headers()
        if self.path == "/b" and len(calls) == 2:
            self.wfile.write(b"ab")
        else:
            self.wfile.write(b"abcdef"[start:])


def launch(assignment=False):
    cmd = ["pwsh", "-NoProfile"]
    if assignment:
        cmd += ["-Command", "$ErrorActionPreference='Stop'; $modelDir = & ./scripts/download-model.ps1 "
                "-ModelDir './модель one'; if (@($modelDir).Count -ne 1) {throw 'stream'}; $modelDir"]
    else:
        cmd += ["-File", "scripts/download-model.ps1", "-ModelDir", str(folder)]
    return subprocess.Popen(cmd, cwd=root, env=dict(os.environ, LOCALAPPDATA=str(root)),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def check(proc, success):
    out, err = proc.communicate(timeout=30)
    assert (proc.returncode == 0) == success, (out, err)
    if success:
        assert any(out.decode(enc, "replace").splitlines() == [str(folder)] for enc in ("utf8", "oem")), out
        lines = [line for line in err.splitlines() if b"GGUF shard" in line]
        assert len(lines) == 4, err
        assert err.count(b"verified") == 2
    else:
        assert not out, out
    return err


calls = []
with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Loopback) as http:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    root = Path(tmp)
    folder = root / "модель one"
    (root / "scripts").mkdir()
    shutil.copy("scripts/download-model.ps1", root / "scripts")
    files = [dict(purpose="GGUF weights", path="dir/" + name, size=6,
                  sha256=sha256(b"abcdef").hexdigest(), url=f"http://127.0.0.1:{http.server_port}/{name}")
             for name in "ab"]
    lock = root / "inputs.lock.json"
    a, b = folder / "a", folder / "b"
    part = folder / "a.part"
    folder.mkdir()
    short = dict(files[0], url=f"http://127.0.0.1:{http.server_port}/short")
    lock.write_text(json.dumps(dict(files=[short, files[1]])))
    error = check(launch(), False)
    assert calls == [("/short", 0)], calls
    assert b"Size mismatch" in error and b"checking" not in error, error
    assert part.read_bytes() == b"ab" and not a.exists()
    part.unlink()
    calls.clear()
    lock.write_text(json.dumps(dict(files=files)))
    for oversized in (part, folder / "b.part"):
        oversized.write_bytes(b"oversize")
        assert b"Size mismatch" in check(launch(), False) and not calls
        oversized.unlink()
    check(launch(), False)
    assert part.read_bytes() == b"abcdef" and not a.exists()
    assert (folder / "b.part").read_bytes() == b"ab"
    procs = [launch(), launch(True)]
    for p in procs:
        check(p, True)
    assert calls == [("/a", 0), ("/b", 0), ("/b", 2)], calls
    part.write_bytes(b"stale")
    check(launch(True), True)
    assert part.read_bytes() == b"stale"
    receipt = root / "qwenstein/verified.json"
    receipt.parent.mkdir()
    for file in (b, a):
        file.write_bytes(b"x")
        receipt.write_bytes(b"old")
        error = check(launch(True), False)
        assert b"Size mismatch" in error and b"checking" not in error, error
        assert not receipt.exists()
        file.write_bytes(b"abcdef")
    for data in (b"broken", b"x"):
        a.write_bytes(data)
        receipt.write_bytes(b"old")
        with receipt.open("rb"):
            assert b"stale" in check(launch(), False)
        check(launch(), False)
        assert not receipt.exists()
    a.unlink()
    for data in (b"broken", b"oversize"):
        part.write_bytes(data)
        check(launch(), False)
        assert not a.exists() and part.read_bytes() == data
    b.write_bytes(b"x")
    receipt.write_bytes(b"old")
    error = check(launch(True), False)
    assert b"Size mismatch" in error and b"checking" not in error and not receipt.exists()
    b.write_bytes(b"abcdef")
    part.unlink()
    part.hardlink_to(b)
    check(launch(), False)
    assert b.read_bytes() == b"abcdef" and not a.exists() and len(calls) == 3
    http.shutdown()
