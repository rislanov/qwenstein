"""Inside an ephemeral mount, network and PID namespace. No grader enters this process."""

import os, sys, subprocess, base64, json, hashlib, socket, selectors
from pathlib import Path


def send(o):
    print(json.dumps(o, separators=(",", ":")), flush=True)


def receive():
    line = sys.stdin.buffer.readline()
    if not line:
        os._exit(123)
    return json.loads(line)


def enc(b):
    return base64.b64encode(b).decode()


def dec(s):
    return base64.b64decode(s)


data = receive()
if not (hashlib.sha256(Path("/usr/local/bin/opencode").read_bytes()).hexdigest() == data["digest"]):
    raise ValueError("isolation check failed")
for name in ["/tmp", "/mnt", "/run", "/home", "/sys"]:
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=768m,nosuid,nodev", "tmpfs", name], check=True)
subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
if not (len(socket.if_nameindex()) == 1 and not Path("/mnt/c").exists()):
    raise ValueError("isolation check failed")
os.environ.clear()
scratch = Path("/tmp/job")
project = scratch / "project"
project.mkdir(parents=True)
if not set(data["files"]) <= {"solution.py", "remaining.py", "README.txt", "opencode.jsonc", "check.py"}:
    raise ValueError("unexpected input")
for name, b in data["files"].items():
    (project / name).write_bytes(dec(b))
env = data["env"]
env.update(
    PATH="/usr/local/bin:/usr/bin:/bin",
    SHELL="/bin/bash",
    USER="nobody",
    LANG="C.UTF-8",
    OPENCODE_CONFIG=str(project / "opencode.jsonc"),
)
for k in "HOME TEMP TMP XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME".split():
    loc = scratch / k.lower()
    loc.mkdir()
    env[k] = str(loc)
for path in [scratch, *scratch.rglob("*")]:
    os.chown(path, 65534, 65534)
server = socket.socket()
server.bind(("127.0.0.1", data["port"]))
server.listen(10)
with (scratch / "input").open("wb") as f:
    f.write(dec(data["input"]))
# File redirects prevent client output from entering the control channel.
with (scratch / "input").open("rb") as inp, Path("/tmp/stdout").open("wb") as out, Path(
    "/tmp/stderr"
).open("wb") as err:
    proc = subprocess.Popen(
        [
            "setpriv",
            "--reuid=65534",
            "--regid=65534",
            "--clear-groups",
            "--no-new-privs",
            "opencode",
            *data["args"],
        ],
        cwd=project,
        env=env,
        stdin=inp,
        stdout=out,
        stderr=err,
        start_new_session=True,
    )
sel = selectors.DefaultSelector()
sel.register(sys.stdin.buffer, selectors.EVENT_READ, "parent")
sel.register(server, selectors.EVENT_READ, "new")


def close(s):
    sel.unregister(s)
    s.close()


while proc.poll() is None:
    for key, _ in sel.select(0.1):
        if key.data == "parent":
            os._exit(123)  # Recorder disconnected between requests.
        if key.data == "new":
            sock, _ = server.accept()
            sock.settimeout(900)
            sel.register(sock, selectors.EVENT_READ, "http")
            continue
        conn = key.fileobj
        try:
            fp = conn.makefile("rb")
            line = fp.readline(8192)
            if not line:
                continue
            verb, path, version = line.decode("ascii").strip().split()
            headers = {}
            while True:
                h = fp.readline(8192)
                if h in (b"", b"\r\n"):
                    break
                k, v = h.decode("latin1").split(":", 1)
                headers[k.lower()] = v.strip()
            count = int(headers.get("content-length", "0"))
            if not (0 <= count < 8000000):
                raise ValueError("isolation check failed")
            body = fp.read(count)
            send(dict(method=verb, path=path, body=enc(body)))
            while chunk := receive():
                conn.sendall(dec(chunk))
        finally:
            fp.close()
            close(conn)
if proc.returncode is None:
    raise ValueError("client still active")


def file(p):
    if not (p.is_file() and not p.is_symlink() and p.stat().st_size < 16000000):
        raise ValueError("isolation check failed")
    return enc(p.read_bytes())


if not (not project.is_symlink() and not scratch.is_symlink()):
    raise ValueError("isolation check failed")
files = {p.name: file(p) for p in project.iterdir()}
checks = scratch / "checks.jsonl"
send(
    dict(
        exit=proc.returncode,
        stdout=file(Path("/tmp/stdout")),
        stderr=file(Path("/tmp/stderr")),
        files=files,
        checks=file(checks) if checks.exists() else None,
    )
)
