"""Readiness checks and unscored Quick diagnostics. No calibration or profile writes."""
import argparse
from functools import partial
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import secrets
import socket
import subprocess
import sys
from time import monotonic, sleep, time

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "bench/profiles/rtx-4070-ti-12gb-i5-14600kf.json"
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "bench/compare"), str(ROOT / "scripts")]
import engines
import quick_gpu
import quick_probe
import restore

REPOS = {"Qwenstein": "rislanov/qwenstein", "llama.cpp": "ggml-org/llama.cpp",
         "Strata": "Niko1221/Strata", "RustingStrata": "RustingStudio/RustingStrata"}
CAPACITY = 131072
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, http.client.HTTPException,
          subprocess.SubprocessError)


def github(path):
    run = subprocess.run(["gh", "api", path], capture_output=True, text=True,
                         encoding="utf-8", timeout=20)
    if run.returncode:
        if "HTTP 404" in run.stderr and path.endswith("/releases/latest"):
            github(path.removesuffix("/latest") + "?per_page=1")
            raise ValueError("no stable GitHub release")
        raise RuntimeError("GitHub lookup failed for " + path)
    return json.loads(run.stdout)


def release(engine):
    repo = "repos/" + REPOS[engine]
    data = github(repo + "/releases/latest")
    tag = data["tag_name"]
    if (data["draft"] is not False or data["prerelease"] is not False or not data["published_at"]
            or engine == "llama.cpp" and not re.fullmatch(r"v\d+\.\d+\.\d+", tag)
            or not re.fullmatch(r"[a-zA-Z0-9._+-]+", tag)
            or re.search(r"nightly|alpha|beta|preview|(?:^|[._-])rc\d*", tag, re.I)):
        raise ValueError("unconfirmed stable release")
    sha = github(repo + "/commits/" + tag)["sha"]
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("invalid release commit")
    return dict(tag=tag, commit=sha, published=data["published_at"], url=data["html_url"])


def model_files(directory):
    lock = json.loads((ROOT / "inputs.lock.json").read_text(encoding="utf-8"))
    entries = [f for f in lock["files"] if f["purpose"] == restore.GGUF]
    if len(entries) != 2:
        raise ValueError("expected two locked shards")
    paths = []
    for i, entry in enumerate(entries, 1):
        default = ROOT.parent / entry["path"]
        local = directory / default.name if directory else Path(os.getenv(f"QWENSTEIN_SHARD_{i}", default))
        paths.append(local.absolute())
    if paths[0].parent != paths[1].parent or any(
            path.name != Path(entry["path"]).name for path, entry in zip(paths, entries)):
        raise ValueError("llama-server requires both original shard names in one directory")
    return paths, entries


def prepare(paths, entries, fetch):
    missing = []
    for path, entry in zip(paths, entries, strict=True):
        if path.exists() or path.is_symlink():
            restore.verify(path, entry)
        else:
            missing.append((path, entry))
    if missing and not fetch:
        raise FileNotFoundError(f"missing {missing[0][0]} (prepare --fetch to download)")
    for path, entry in missing:
        if path.resolve().is_relative_to(ROOT):
            raise ValueError("keep model weights outside Git")
        restore.download_gguf(path, entry)


def check_binary(server, digest, commit):
    if engines.digest(server) != digest.lower():
        raise ValueError("llama-server SHA-256 mismatch")
    version = subprocess.run([server, "--version"], text=True, capture_output=True, timeout=15,
                             check=True, encoding="utf-8", errors="replace")
    text = version.stdout + version.stderr
    match = re.search(r"version: .*?\(build \d+, commit ([0-9a-f]{7,40})\)", text)
    if not match or not commit.startswith(match[1]):
        raise ValueError("llama-server --version does not match the latest stable commit")
    return text.strip()


def check_props(props, commit, alias):
    if props.get("model_alias", alias) != alias:
        raise ValueError("server returned another model alias")
    match = re.fullmatch(r"b\d+-([0-9a-f]{7,40})", props.get("build_info", ""))
    if not match or not commit.startswith(match[1]):
        raise ValueError("server build does not match stable release")
    if props["default_generation_settings"]["n_ctx"] != CAPACITY or props["total_slots"] != 1:
        raise ValueError("expected one slot with 128K capacity")


def plan(paths, entries, offline, gpu_uuid=None):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    info = dict(scoreable=False, os=platform.system(), cpu=platform.processor(), engines={}, shards=[])
    if platform.system() != "Windows":
        info["stand_blocker"] = "real probes require the Windows reference stand"
    try:
        _, _, info["gpu"] = quick_gpu.select(gpu_uuid)
    except ERRORS as error:
        info["gpu_error"] = str(error)
    for path, entry in zip(paths, entries):
        try:
            restore.verify(path, entry)
            status = "verified"
        except FileNotFoundError:
            status = "missing"
        except ERRORS as error:
            status = str(error)
        info["shards"].append(dict(path=str(path), bytes=entry["size"], status=status))
    for engine in REPOS:
        row = dict(release="unchecked", profile="saved" if registry["profiles"][engine] else "needs_calibration",
                   adapter="probe" if engine == "llama.cpp" else "pending")
        if not offline:
            try:
                row["release"] = release(engine)
            except ERRORS as error:
                row["blocked"] = str(error)
        info["engines"][engine] = row
    return info


def stand(requested):
    if platform.system() != "Windows":
        raise ValueError("the real probe requires the Windows reference stand")
    uuid, bus, gpu = quick_gpu.select(requested)
    return uuid, bus, dict(gpu=gpu, cpu=platform.processor(), os=platform.platform())


def launch_args(server, shard, alias):
    return [str(server), "--host", "127.0.0.1", "--port", "{port}", "--alias", alias,
            "--offline", "--model", str(shard), "--ctx-size", str(CAPACITY), "--parallel", "1",
            "--device", "CUDA0", "--log-verbosity", "3", "--log-colors", "off",
            "--fit", "on", "--threads", "6", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--flash-attn", "on", "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift",
            "--reasoning", "off", "--no-webui"]


def api(port, route, data, deadline):
    """Bound both connect and total time for the local metadata requests."""
    body = None if data is None else json.dumps(data).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=quick_probe._remaining(deadline))
    try:
        connection.connect()
        with quick_probe.watchdog(connection.sock, deadline):
            connection.request("GET" if body is None else "POST", route, body,
                               {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if route == "/health" and response.status == 503:
                    return {}
                if response.status != 200:
                    raise ValueError(f"{route} returned HTTP {response.status}")
                data = response.read(1024 * 1024 + 1)
                quick_probe._remaining(deadline)
                if len(data) > 1024 * 1024:
                    raise ValueError(f"{route} response too large")
                return json.loads(data)
    finally:
        connection.close()


def fixture(port):
    """Fit only this synthetic development prompt to the running server's tokenizer."""
    deadline = monotonic() + 30
    code = "".join(f"    {i}: ({i * i}, {i % 13}),\n" for i in range(192))
    prefix = "Continue this Python mapping through key 999. Output only the remaining lines.\n"
    padding = 0
    for _ in range(8):
        content = prefix + "# labels:" + " x" * padding + "\nsquares = {\n" + code
        messages = [dict(role="user", content=content)]
        prompt = api(port, "/apply-template", {"messages": messages,
                     "chat_template_kwargs": {"enable_thinking": False}}, deadline)["prompt"]
        ids = api(port, "/tokenize", dict(content=prompt, add_special=True, parse_special=True),
                  deadline)["tokens"]
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid server token list")
        if len(ids) == 4096:
            return dict(messages=messages, tokens=len(ids), source="server template and tokenizer",
                        input_ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
        padding += 4096 - len(ids)
        if not 0 <= padding <= 4096:
            break
    raise ValueError("cannot render the diagnostic prompt to exactly 4096 IDs")


def save(path, record):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def check_modules(launch, digest, *, live=False):
    if "modules_error" in launch:
        raise ValueError(f"loaded module snapshot failed: {launch['modules_error']}")
    location = launch.get("path", "")
    path_type = PureWindowsPath if PureWindowsPath(location).is_absolute() else PurePosixPath
    modules = launch.get("loaded_non_system_sha256")
    if not isinstance(modules, dict) or any(
            not path_type(path).is_absolute() or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)
            for path, sha in modules.items()):
        raise ValueError("missing or invalid loaded module hashes")
    files = {path_type(path): sha for path, sha in modules.items()}
    exe = path_type(location)
    if digest is None or launch.get("sha256") != digest or files.get(exe) != digest:
        raise ValueError("loaded executable does not match the pinned SHA-256")
    shared = [path for path in files if re.fullmatch(r"(?:(?:llama|ggml)(?:-.*)?|mtmd)\.dll", path.name, re.I)]
    backends = [path for path in shared if path.name.lower() == "ggml-cuda.dll"]
    if shared and len(backends) != 1:
        raise ValueError("shared build must load ggml-cuda.dll")
    if any(path.parent != exe.parent or live and Path(path).resolve(strict=True).parent != Path(exe).parent
           for path in shared):
        raise ValueError("llama and GGML DLLs must come from the approved binary directory")


def report(out):
    meta = json.loads((out / "diagnostic.json").read_text(encoding="utf-8"))
    if meta.get("scoreable") is not False or meta.get("mode") != "probe":
        raise ValueError("not a Quick diagnostic")
    if meta.get("status") not in ("complete", "failed", "incomplete"):
        raise ValueError("invalid diagnostic status")
    if meta["status"] == "complete":
        required = {"fixture.json", "launch.json", "server.log", "request-1.json", "request-1.sse"}
        if (out / "request-2.json").exists():
            required.update(("request-2.json", "request-2.sse"))
        if not required.issubset(meta.get("hashes", {})):
            raise ValueError("incomplete diagnostic manifest")
    for name, digest in meta.get("hashes", {}).items():
        if not re.fullmatch(r"(request-[12]\.(json|sse)|fixture\.json|launch\.json|server\.log)", name):
            raise ValueError("invalid artifact name")
        if engines.digest(out / name) != digest:
            raise ValueError(f"changed diagnostic artifact: {name}")
    rows = []
    readings = []
    for n in (1, 2):
        path = out / f"request-{n}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            readings.append(row.get("gpu_samples", []))
            rows.append({key: row[key] for key in ("attempt", "status", "reason", "prompt_tokens",
                         "cached_tokens", "completion_tokens", "ttft_ms", "finish_reason")})
    status, reason = meta["status"], meta.get("reason", "")
    launch = {}
    if "launch.json" in meta.get("hashes", {}):
        launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
    gpu = None
    if status == "complete":
        valid = len(rows) == 2 and all(row["status"] == "ok" for row in rows)
        status = "ok" if valid else "failed"
        if not valid:
            reason = next((row["reason"] for row in rows if row["reason"]), "incomplete requests")
        try:
            check_modules(launch, meta.get("server_sha256"))
            # Older unscored bundles predate explicit binding and have no placement evidence.
            argv = launch.get("argv", [])
            if valid and ("gpu_binding" in meta or "--device" in argv):
                if meta.get("gpu_binding") != "uuid" or not any(
                        arg == "--device" and value == "CUDA0" for arg, value in zip(argv, argv[1:])):
                    raise ValueError("missing Quick GPU binding")
                quick_gpu.check_placement((out / "server.log").read_text(encoding="utf-8"))
                gpu = dict(meta["host"]["gpu"], requests=[quick_gpu.summary(group) for group in readings])
        except ValueError as error:
            status, reason = "failed", str(error)
    return dict(mode="probe", engine="llama.cpp", release=meta.get("release"), scoreable=False, status=status,
                reason=reason, requests=rows, gpu=gpu,
                loaded_non_system_sha256=launch.get("loaded_non_system_sha256"))


def diagnose(args, paths, entries):
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("use an evidence directory outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(mode="probe", engine="llama.cpp", scoreable=False, status="incomplete", started_epoch_s=time(),
                gpu_binding="uuid", provenance="operator-pinned binary, self-reported build commit")
    record = out / "diagnostic.json"
    save(record, meta)
    log = out / "server.log"
    bus = None
    try:
        # A local, process-lifetime mutex prevents two Quick jobs sharing the GPU.
        with socket.socket() as lock:
            lock.bind(("127.0.0.1", 49327))
            uuid, _, _ = stand(args.gpu_uuid)
            prepare(paths, entries, False)
            meta["shards"] = [e["sha256"] for e in entries]
            meta["release"] = release("llama.cpp")
            commit = meta["release"]["commit"]
            exe = args.server.resolve(strict=True)
            digest = args.server_sha256.lower()
            meta["server_sha256"] = digest
            meta["version"] = quick_gpu.redact(check_binary(exe, digest, commit))
            # Shard verification and release lookup can take minutes. Recheck the same card.
            uuid, bus, meta["host"] = stand(uuid)
            alias = "quick-" + secrets.token_hex(8)
            config = dict(argv=launch_args(exe, paths[0], alias), model=alias,
                          sha256=digest, version=meta["release"]["tag"])
            save(record, meta)
            deadline = monotonic() + 180
            with engines.server(config, CAPACITY, out, 180, gpu_uuid=uuid) as port:
                launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
                check_modules(launch, digest, live=True)
                while api(port, "/health", None, deadline).get("status") != "ok":
                    sleep(0.2)
                props = api(port, "/props", None, monotonic() + 10)
                check_props(props, commit, alias)
                if not Path(props["model_path"]).samefile(paths[0]):
                    raise ValueError("unexpected active model")
                meta["build_info"] = props["build_info"]
                quick_gpu.check_placement(quick_gpu.redact(log.read_text(encoding="utf-8", errors="replace"), bus))
                sample = fixture(port)
                save(out / "fixture.json", sample)
                quick_probe.probe(port, alias, sample["messages"], out, 90,
                                  monitor=partial(quick_gpu.monitor, uuid))
            meta["status"] = "complete"
    except ERRORS as error:
        meta.update(status="failed", reason=quick_gpu.redact(str(error)))
    finally:
        if log.is_file():
            text = log.read_text(encoding="utf-8", errors="replace")
            log.write_text(quick_gpu.redact(text, bus), encoding="utf-8")
    meta["hashes"] = {p.name: engines.digest(p) for p in out.iterdir() if
                      p.name in ("server.log", "fixture.json", "launch.json") or
                      re.fullmatch(r"request-[12]\.(json|sse)", p.name)}
    save(record, meta)
    return report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="list local GPUs and private UUIDs")
    for name in ("plan", "prepare", "probe"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model-dir", type=Path)
        if name in ("plan", "probe"):
            cmd.add_argument("--gpu-uuid", help="full GPU UUID from devices")
        if name == "plan":
            cmd.add_argument("--offline", action="store_true")
        if name == "prepare":
            cmd.add_argument("--fetch", action="store_true")
        if name == "probe":
            cmd.add_argument("--server", type=Path, required=True)
            cmd.add_argument("--server-sha256", required=True)
            cmd.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "devices":
        print(json.dumps(quick_gpu.devices(), indent=2))
        return 0
    if args.command != "report":
        paths, entries = model_files(args.model_dir)
    if args.command == "report":
        result = report(args.out)
    elif args.command == "plan":
        result = plan(paths, entries, args.offline, args.gpu_uuid)
    elif args.command == "prepare":
        prepare(paths, entries, args.fetch)
        result = {"verified": [str(p) for p in paths]}
    else:
        result = diagnose(args, paths, entries)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result.get("status") in ("failed", "incomplete"))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit(f"Quick diagnostic blocked: {exc}")
