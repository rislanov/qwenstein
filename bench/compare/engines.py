"""local server recipes. Versions are declarations bound to binary digests."""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import http.client
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from plan import ROOT

ART = ROOT.parent / "qwenstein-artifacts"
HOST = "127.0.0.1"


class Unavailable(RuntimeError):
    pass


def expand(value, **paths):
    if isinstance(value, list):
        return [expand(item, **paths) for item in value]
    if isinstance(value, dict):
        return {key: expand(item, **paths) for key, item in value.items()}
    if isinstance(value, str):
        for key, path in paths.items():
            value = value.replace("{" + key + "}", str(path))
    return value


def load(data, paths):
    first, second = paths
    base = ROOT.parent
    if any(name in data for name in ("llama.cpp", "strata", "rustingstrata")):
        raise ValueError("expected a Qwenstein-only regression config")
    cfg = dict(data["qwenstein"])
    cfg.setdefault("model", "qwen4-local")
    return {"qwenstein": expand(cfg, root=ROOT, base=base, artifacts=ART, first=first, second=second)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifacts(cfg):
    # The Strata pack can be a directory. Track membership as well as file changes.
    result = {}
    paths = list(cfg.get("required", []))
    if "rusting_cubin" in cfg:
        cubin = Path(cfg["rusting_cubin"])
        if cubin.suffix != ".cubin" or not cubin.is_file():
            raise Unavailable("compiled RustingStrata CUDA cubin missing")
        paths.append(cubin)
    for filename in paths:
        path = Path(filename)
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        if not files:
            raise Unavailable(f"empty artifact directory {path}")
        for f in files:
            st = f.stat()
            result[str(f)] = [st.st_size, st.st_mtime_ns]
    return result


def inventory(cfg):
    argv = cfg.get("argv")
    info = dict(path=None, version=cfg.get("version"), sha256=None, available=False, reason=None)
    try:
        if cfg.get("unavailable"):
            raise Unavailable(cfg["unavailable"])
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise Unavailable("expected nonempty argv array")
        exe = Path(cfg.get("strata", {}).get("exe", argv[0]))
        info["path"] = str(exe)
        if not exe.is_absolute() or not Path(argv[0]).is_absolute():
            raise Unavailable("absolute executable path required")
        info["sha256"] = digest(exe)
        if cfg.get("sha256") and cfg["sha256"] != info["sha256"]:
            raise Unavailable(f"SHA-256 mismatch for {exe}")
        info["artifacts"] = artifacts(cfg)
        if "binding" in cfg:
            import binding
            info["runtime"] = binding.runtime(cfg["binding"])
            if Path(cfg["binding"]["exe"]) != exe:
                raise Unavailable("unregistered Qwenstein executable")
        if "strata" in cfg:
            info["launcher_sha256"] = digest(Path(argv[0]))
            info["script_sha256"] = digest(Path(argv[2]))
            tokenizer = Path(cfg["strata"]["tokenizer"])
            info["tokenizer_sha256"] = {name: digest(tokenizer / name) for name in
                ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")}
            info["profile_sha256"] = digest(Path(cfg["profile"]))
            packages = "jinja2 yaml regex psutil requests numpy PIL".split()
            if Path(argv[0]) == Path(sys.executable):
                missing = [name for name in packages if find_spec(name) is None]
                if missing:
                    raise Unavailable(f"Strata server missing Python dependencies {missing}")
    except (OSError, ValueError, KeyError, Unavailable) as error:
        info["reason"] = str(error)
    else:
        info["available"] = True
    return info


def windows_job(kernel):
    """Create a non-inheritable job that survives only as long as its owner."""
    class BasicLimits(ct.Structure):
        _fields_ = [("per_process_time", ct.c_int64), ("per_job_time", ct.c_int64),
                    ("flags", ct.c_uint32), ("min_working_set", ct.c_size_t),
                    ("max_working_set", ct.c_size_t), ("active_processes", ct.c_uint32),
                    ("affinity", ct.c_size_t), ("priority", ct.c_uint32),
                    ("scheduling_class", ct.c_uint32)]

    class ExtendedLimits(ct.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", ct.c_uint64 * 6),
                    ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                    ("peak_process_memory", ct.c_size_t), ("peak_job_memory", ct.c_size_t)]

    kernel.CreateJobObjectW.restype = ct.c_void_p
    job = ct.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ct.WinError(ct.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
        error = ct.WinError(ct.get_last_error())
        kernel.CloseHandle(job)
        raise error
    return job


def loaded_modules(kernel, job):
    """Snapshot application DLLs from this job only, including child processes."""
    class Pids(ct.Structure):
        _fields_ = [("total", ct.c_ulong), ("count", ct.c_ulong), ("ids", ct.c_size_t * 32)]

    pids = Pids()
    if not kernel.QueryInformationJobObject(job, 3, ct.byref(pids), ct.sizeof(pids), None):
        raise ct.WinError(ct.get_last_error())
    kernel.OpenProcess.restype = ct.c_void_p
    files = set()
    for pid in pids.ids[:pids.count]:
        handle = ct.c_void_p(kernel.OpenProcess(0x410, False, pid))
        if not handle:
            raise ct.WinError(ct.get_last_error())
        try:
            modules = (ct.c_void_p * 1024)()
            size = ct.c_ulong()
            if not kernel.K32EnumProcessModules(handle, modules, ct.sizeof(modules), ct.byref(size)):
                raise ct.WinError(ct.get_last_error())
            if size.value > ct.sizeof(modules):
                raise OSError("module list truncated")
            path = ct.create_unicode_buffer(32768)
            for module in modules[:size.value // ct.sizeof(ct.c_void_p)]:
                if not kernel.K32GetModuleFileNameExW(handle, ct.c_void_p(module), path, len(path)):
                    raise ct.WinError(ct.get_last_error())
                file = Path(path.value)
                if not file.is_relative_to(os.environ["SystemRoot"]):
                    files.add(file)
        finally:
            kernel.CloseHandle(handle)
    return {str(path): digest(path) for path in sorted(files)}


def ready(process, port, cfg, log, deadline):
    last = "not listening"
    while (remaining := deadline - time.monotonic()) > 0:
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode}, see {log}")
        conn = http.client.HTTPConnection(HOST, port, timeout=min(1, remaining))
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            last = f"HTTP {response.status}"
            if response.status == 200:
                models = json.loads(response.read(1 << 20))["data"]
                last = f"unexpected models or incomplete load: {models!r}"[:256]
                if any(item["id"] == cfg.get("model", "qwen4-local") for item in models):
                    marker = cfg.get("ready_log")
                    if not marker or marker.encode() in log.read_bytes():
                        if process.poll() is None and time.monotonic() < deadline:
                            return models
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as error:
            last = str(error)
        finally:
            conn.close()
        time.sleep(max(0, min(0.2, deadline - time.monotonic())))
    raise TimeoutError(f"/v1/models readiness timeout ({last}), see {log}")


@contextmanager
def server(cfg: dict, capacity: int, out: Path, timeout_s: float, *, disk_off=False, gpu_uuid=None):
    start = time.monotonic()
    out = out.resolve()
    record = inventory(cfg)
    if not record["available"]:
        raise Unavailable(record["reason"])
    if cfg.get("registration", record) != record:
        raise Unavailable("engine inventory changed since registration")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cfg = expand(cfg, capacity=capacity, port=port, out=out)
    home = out / "server-home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(
        ("QWEN_", "QWENSTEIN_", "STRATA_", "RUSTINGSTRATA_", "LLAMA_", "GGML_"))}
    private = dict.fromkeys(("USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA", "XDG_CACHE_HOME"), str(home))
    prefix = "QWENSTEIN_ENGINE_"
    private[prefix + "CACHE_DIR"] = str(home / "cache")
    if disk_off:
        private[prefix + "CACHE_DISK"] = "0"
    if "nvrtc" in cfg:
        private["STRATA_NVRTC"] = cfg["nvrtc"]
    if "rusting_cubin" in cfg:
        cubin = Path(cfg["rusting_cubin"])
        driver_cache = home / "rusting_strata"
        driver_cache.mkdir()
        shutil.copyfile(cubin, driver_cache / cubin.name)
    if "strata" in cfg:
        shutil.copyfile(cfg["profile"], out / "expert-profile.bin")
        (out / "strata.json").write_text(json.dumps(cfg["strata"], indent=2), encoding="utf-8")
    if "binding" in cfg:
        private[prefix + "REPLAY_IDS"] = "1"
    env.update(private)
    if gpu_uuid is not None:
        # Keep the physical device identifier out of the recorded launch environment.
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    paths = [str(Path(record["path"]).parent), *cfg.get("path", [])]
    env["PATH"] = os.pathsep.join([*paths, env.get("PATH", "")])
    log = out / "server.log"
    cwd = cfg.get("cwd", str(home))
    if "binding" in cfg:
        name = "default.qprof"
        (home / "profiles").mkdir()
        shutil.copyfile(ROOT / "profiles/default.qprof", home / "profiles" / name)
        cwd = str(home)
    record.update(argv=cfg["argv"], cwd=cwd, port=port, capacity=capacity, env=private, path_prefix=paths,
                  started_epoch_s=time.time())
    launch = out / "launch.json"
    def save():
        launch.write_text(json.dumps(record, indent=2), encoding="utf-8")
    save()
    with log.open("xb") as output:
        process = subprocess.Popen(cfg["argv"], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        job = None
        try:
            if os.name == "nt":
                # The Strata HTTP front end starts a separate native worker.
                kernel = ct.WinDLL("kernel32", use_last_error=True)
                job = windows_job(kernel)
                if not kernel.AssignProcessToJobObject(job, ct.c_void_p(int(process._handle))):
                    raise ct.WinError(ct.get_last_error())
            record["pid"] = process.pid
            save()
            record["models"] = ready(process, port, cfg, log, start + timeout_s)
            record["ready_s"] = time.monotonic() - start
            if job:
                try:
                    record["loaded_non_system_sha256"] = loaded_modules(kernel, job)
                except OSError as error:
                    record["modules_error"] = str(error)
            save()
            if "binding" in cfg:
                import binding
                binding.modules(cfg["argv"][0], record["runtime"], record.get("loaded_non_system_sha256", {}))
            yield port
        finally:
            if job:
                kernel.TerminateJobObject(job, 1)
                kernel.CloseHandle(job)
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=4)
            record["exit_code"] = process.returncode
            save()
