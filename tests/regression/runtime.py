"""Windows child processes and loaded-module evidence for regression."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

from validate import RuntimeFiles, check_modules, required_dlls, SERVER, TESTS, digest, require, test_log

CTRL_BREAK = """
import ctypes, sys
k = ctypes.windll.kernel32
k.FreeConsole()
if not k.AttachConsole(int(sys.argv[1])):
    raise ctypes.WinError()
@ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)
def handler(_event):
    return 1
if not k.SetConsoleCtrlHandler(handler, 1) or not k.GenerateConsoleCtrlEvent(1, 0):
    raise ctypes.WinError()
"""


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def remaining(deadline, limit):
    budget = min(deadline - monotonic(), limit)
    if budget <= 0:
        raise TimeoutError("Regression deadline exceeded")
    return budget


def terminate(child):
    if child.poll() is None:
        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        child.wait(timeout=15)


def binding(pid, exe, expected, deadline):
    command = f"(Get-Process -Id {pid} -ErrorAction Stop).Modules | ForEach-Object FileName"
    stop = monotonic() + remaining(deadline, 20)
    while monotonic() < stop:
        result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", command],
                                capture_output=True, text=True, timeout=remaining(stop, 5))
        paths = [Path(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        files = {path.name.lower(): path for path in paths}
        check_modules(expected, files)
        for path in paths:
            if path.name.lower() in expected:
                require(path.resolve() == (exe.parent / path.name).resolve(), "Loaded module path differs")
        if required_dlls(expected) | {exe.name.lower()} <= files.keys():
            observed = {}
            for name in expected.keys() & files.keys():
                path = files[name]
                require(path.resolve() == (exe.parent / name).resolve(), f"Loaded module path differs: {name}")
                observed[name] = digest(path)
                require(observed[name] == expected[name], f"Loaded module digest differs: {name}")
            return observed
        sleep(0.1)
    raise RuntimeError(f"Required inference modules did not load for PID {pid}")


class Runtime:
    def __init__(self, files, shards, cwd, deadline):
        self.files = files
        self.log_prefix = "qwenstein "
        self.profile = "default.qprof"
        self.engine = "qwenstein"
        self.shards = shards
        self.cwd = cwd
        self.deadline = deadline
        self.images = {name: Path(files[name]["path"]).resolve() for name in (SERVER, TESTS)}
        self.env = {key: value for key, value in os.environ.items()
                    if not key.upper().startswith(("QWEN", "PYTHON", "LLAMA_ARG_"))}
        self.env["PATH"] = str(self.images[SERVER].parent) + os.pathsep + self.env["PATH"]

    def setting(self, key):
        return "QWENSTEIN_ENGINE_" + key

    def expected(self, binary):
        hashes = {name: item["sha256"] for name, item in self.files.items()
                  if name == binary or name.endswith(".dll")}
        return RuntimeFiles(hashes, getattr(self.files, "native", False))

    def test(self, folder, selector, env, timeout, handshake=True):
        folder.mkdir()
        exe = self.images[TESTS]
        admit = folder / "admit"
        if handshake:
            env = env | {"QWEN_ADMIT": str(admit)}
        command = [str(exe), selector, "--exact", "--ignored", "--nocapture", "--test-threads=1"]
        receipt = {"command": command, "environment": env}
        stop = monotonic() + remaining(self.deadline, timeout)
        with (folder / "run.log").open("wb") as log:
            child = subprocess.Popen(command, cwd=self.cwd if handshake else folder, stdout=log,
                                     stderr=subprocess.STDOUT, env=self.env | env,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            receipt["pid"] = child.pid
            try:
                receipt["loaded_sha256"] = binding(child.pid, exe, self.expected(TESTS), stop)
                if handshake:
                    admit.touch()
                receipt["exit"] = child.wait(timeout=remaining(stop, timeout))
            finally:
                terminate(child)
                write(folder / "receipt.json", receipt)
        return test_log(folder, self.files, selector)

    def server_command(self, depth, *, static=False):
        command = [str(self.images[SERVER]), "serve", *map(str, self.shards), "0", str(depth)]
        if static:
            command.extend(["--adapt", "0"])
        return command

    @contextmanager
    def server(self, folder, depth, ram=None, cache=None, strict=True, with_policy=False, *, static=False):
        folder.mkdir()
        exe = self.images[SERVER]
        command = self.server_command(depth, static=static)
        env = self.env | {self.setting("CACHE_DISK"): "0", self.setting("CACHE_DIR"): str(cache or folder / "cache")}
        if strict is not None:
            env[self.setting("BARE_BOOLEAN")] = "0" if strict else "1"
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        if ram is not None:
            env[self.setting("CACHE_RAM")] = ram
        if cache is not None:
            env.pop(self.setting("CACHE_DISK"))
        log = folder / "server.log"
        with log.open("wb") as stream:
            child = subprocess.Popen(command, cwd=self.cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                     startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE)
            write(folder / "launch.json", {"command": command, "pid": child.pid, "catalog": str(cache)})
            graceful = False
            try:
                stop = monotonic() + remaining(self.deadline, 85 if cache is not None else 180)
                while monotonic() < stop and child.poll() is None:
                    text = log.read_text(encoding="utf-8", errors="replace")
                    ready = re.search(r"diagnostic chat at http://127\.0\.0\.1:(\d+)", text)
                    if ready:
                        port = int(ready[1])
                        with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=remaining(stop, 3)) as response:
                            require(response.status == 200, "Server did not answer /v1/models")
                        modules = binding(child.pid, exe, self.expected(SERVER), stop)
                        write(folder / "loaded.json", modules)
                        if with_policy:
                            marker = self.log_prefix + "server policy "
                            policy, = [json.loads(line[len(marker):]) for line in text.splitlines()
                                       if line.startswith(marker)]
                            yield {"command": command, "pid": child.pid, "runtime": modules, "policy": policy}
                        else:
                            if cache is not None:
                                require(re.search(r'"cache_disk_bytes":(?!0)\d+', text), "Disk cache disabled")
                            yield port
                        graceful = cache is not None
                        return
                    sleep(0.1)
                raise RuntimeError(f"Server failed to start at depth {depth}; see {log}")
            finally:
                try:
                    if graceful and child.poll() is None:
                        subprocess.run([sys.executable, "-I", "-B", "-c", CTRL_BREAK, str(child.pid)],
                                       check=True, timeout=remaining(self.deadline, 10))
                        exit_code = child.wait(timeout=remaining(self.deadline, 80))
                        write(folder / "shutdown.json", {"graceful": exit_code == 0, "exit": exit_code})
                        require(exit_code == 0, "Disk cache server did not shut down cleanly")
                finally:
                    terminate(child)
