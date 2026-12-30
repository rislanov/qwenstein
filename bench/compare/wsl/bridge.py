"""Relay only model requests between the private WSL job and the local recorder."""

import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import urllib.parse


def convert(b):
    out = []
    for line in b.splitlines(keepends=True):
        if line.startswith(b"{"):
            event = json.loads(line)
            if event.get("type") == "tool_use":
                params = event["part"]["state"].get("input")
                if not isinstance(params, dict):
                    out.append(line)
                    continue
                for field in ("path", "filePath", "workdir"):
                    value = params.get(field)
                    if field == "workdir" and value == "/tmp/job/project":
                        params[field] = "."
                    elif field != "workdir" and value in (
                        "/tmp/job/project/" + n
                        for n in ("solution.py", "remaining.py", "README.txt", "check.py")
                    ):
                        params[field] = value.split("/")[-1]
                line = json.dumps(event, ensure_ascii=False).encode() + b"\n"
        out.append(line)
    return b"".join(out)


def enc(b):
    return base64.b64encode(b).decode()


def dec(s):
    return base64.b64decode(s)


cwd = Path.cwd()
if not (cwd / "opencode.jsonc").is_file():
    raise ValueError("missing test project")
root = Path(__file__).parent
files = {p.name: enc(p.read_bytes()) for p in cwd.iterdir()}
if not (set(files) <= {"solution.py", "remaining.py", "README.txt", "opencode.jsonc", "check.py"}):
    raise ValueError("isolation check failed")
cfg = json.loads(dec(files["opencode.jsonc"]))
url = urllib.parse.urlparse(cfg["providers"]["qwenstein"]["settings"]["baseURL"])
if not (url.scheme == "http" and url.hostname == "127.0.0.1" and url.path == "/v1"):
    raise ValueError("isolation check failed")
env = {
    k: v
    for k, v in os.environ.items()
    if k.startswith("OPENCODE_DISABLE_")
    or k in ["PYTHONUTF8", "GIT_CONFIG_NOSYSTEM", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"]
}
script = (root / "guest.py").read_text(encoding="utf8")
command = [
    str(Path(os.environ["SystemRoot"]) / "System32/wsl.exe"),
    "-d",
    "QwensteinBench29",
    "--cd",
    "/",
    "--exec",
    "unshare",
    "-nmpf",
    "--kill-child",
    "--mount-proc",
    "python3",
    "-I",
    "-B",
    "-c",
    script,
]
proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def send(o):
    proc.stdin.write(json.dumps(o, separators=(",", ":")).encode() + b"\n")
    proc.stdin.flush()


send(
    dict(
        files=files,
        input=enc(sys.stdin.buffer.read()),
        args=sys.argv[1:],
        port=url.port,
        env=env,
        digest="a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544",
    )
)
while True:
    line = proc.stdout.readline()
    if not line:
        sys.exit(proc.wait() or 125)
    msg = json.loads(line)
    if "exit" in msg:
        break
    method, path = msg["method"], msg["path"]
    if not ((method, path) in [("POST", "/v1/chat/completions"), ("GET", "/v1/models")]):
        raise ValueError("isolation check failed")
    b = dec(msg["body"])
    with socket.create_connection(("127.0.0.1", url.port), 900) as s:
        s.sendall(
            f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{url.port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode()
            + b
        )
        while block := s.recv(65536):
            send(enc(block))
        send(None)
if not (proc.wait(timeout=10) == 0):
    raise ValueError("isolation check failed")
sys.stdout.buffer.write(convert(dec(msg["stdout"])))
sys.stderr.buffer.write(dec(msg["stderr"]))
if not (set(msg["files"]) == set(files)):
    raise ValueError("isolation check failed")
for name in files:
    if name not in ("solution.py", "remaining.py") and msg["files"][name] != files[name]:
        raise ValueError("protected file changed")
    (cwd / name).write_bytes(dec(msg["files"][name]))
if msg["checks"] is not None:
    (cwd.parent / "checks.jsonl").write_bytes(dec(msg["checks"]))
sys.exit(msg["exit"])
