"""Verify a local runtime against a caller-pinned build manifest."""
from pathlib import Path
import re
import plan
from tapes import read, digest

BACKEND = "qwenstein_backend.dll"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def runtime(cfg):
    source = cfg["source_sha"]
    require(cfg["role"] == "candidate", "expected current runtime")
    require(re.fullmatch("[0-9a-f]{40}", source), "invalid build source")
    exe, manifest = Path(cfg["exe"]), Path(cfg["build"])
    require(exe.is_absolute() and manifest.is_absolute() and exe.name == "qwenstein.exe", "build paths")
    require(digest(manifest) == cfg["build_sha256"], "changed build manifest")
    info = read(manifest)
    require(info["source_sha"] == source and info["features"] == ["runtime"] and info["settings"] == {}
            and info["profile_sha256"] == digest(plan.ROOT/"profiles/default.qprof"), "build drift")
    pins = {}
    for name, record in info["files"].items():
        if name.endswith(".dll") or name == "qwenstein.exe":
            require(Path(record["path"]) == exe.parent/name, "mixed build directories")
            pins[name] = record["sha256"]
    expected = {"qwenstein.exe", *(p.name.lower() for p in exe.parent.glob("*.dll"))}
    require({"qwenstein_ggml.dll", BACKEND, "qwenstein.exe"} <= set(pins) == expected,
            "incomplete runtime")
    for name, sha in pins.items():
        require(digest(exe.parent/name) == sha, f"changed runtime: {name}")
    return pins


def modules(exe, pins, loaded):
    for name, sha in pins.items():
        observed = [(Path(path), value) for path, value in loaded.items() if Path(path).name.lower() == name]
        if observed or name in ("qwenstein.exe", "qwenstein_ggml.dll", BACKEND):
            require(observed == [(Path(exe).parent/name, sha)], f"module binding: {name}")
