"""Rebuild stand references with pinned, independent llama.cpp tools on Windows."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LLAMA = "aa16847d7c49c1094d076dc8e1cdd2413b485a98"
LOGIT_SCOPES = ("regression", "kld")
QUICK = ("code/0", "tools/0", "prose_ru/0")
LLAMA_OPTIONS = ("-DBUILD_SHARED_LIBS=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                 "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF")


def line_endings(llama):
    # Read only the config values that describe how the existing checkout was written.
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")
           or key.upper() in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM",
                              "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT")
           or key.upper().startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
    config = ["git", "--no-replace-objects", "-C", llama, "config"]
    values = {}
    for key in ("core.autocrlf", "core.eol"):
        try:
            value = subprocess.check_output([*config, "--get", key], timeout=10, env=env).decode().rstrip("\r\n")
        except subprocess.CalledProcessError as error:
            if error.returncode == 1:
                continue
            raise
        if key == "core.autocrlf" and value.lower() != "input":
            value = subprocess.check_output([*config, "--bool", "--get", key], timeout=10, env=env).decode().strip()
        values[key] = value
    return values


def capture_env(offline, *, llama=None):
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("QWEN", "GGML_", "LLAMA_", "GIT_", "RUSTFLAGS", "RUSTC",
                                         "CARGO_TARGET_", "CARGO_BUILD_", "CARGO_ENCODED_RUSTFLAGS"))}
    # Keep the embedded GGML revision independent of the checkout depth.
    config = {"core.abbrev": "40"}
    if llama is not None:
        config.update(line_endings(llama))
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_COUNT=str(len(config)), RUSTUP_AUTO_INSTALL="0")
    for index, (key, value) in enumerate(config.items()):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    if offline:
        env.update(CARGO_NET_OFFLINE="true", GIT_ALLOW_PROTOCOL="file")
    return env


def check_tools(llama):
    if sys.platform != "win32":
        raise ValueError("Reference generation requires Windows x64 and an MSVC developer shell")
    git = ["git", "--no-replace-objects", "-C", llama]
    env = capture_env(True, llama=llama)
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], timeout=15, env=env).decode().strip() != LLAMA
            or subprocess.check_output([*git, "status", "--porcelain"], timeout=30, env=env)):
        raise ValueError(f"Use a clean llama.cpp checkout at {LLAMA}")
    if os.environ.get("VSCMD_ARG_TGT_ARCH", "x64").lower() != "x64":
        raise ValueError("Select the x64 MSVC developer shell")
    for tool in ("cl", "ninja", "cmake"):
        if not shutil.which(tool):
            raise ValueError(f"Missing {tool} in MSVC developer environment")


def build(work, source, folder, target, *flags, env=None):
    if env is None:
        env = capture_env(True)
    subprocess.run(("cmake", "-S", source, "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", *flags),
                   cwd=work, env=env, check=True, timeout=1800)
    subprocess.run(("cmake", "--build", folder, "--target", target, "--parallel", "4"),
                   cwd=work, env=env, check=True, timeout=1800)


def generate(work, llama, level, shards):
    if level not in LOGIT_SCOPES:
        raise ValueError("Unknown CPU reference scope")
    cpu = work / "cpu"
    build_env = capture_env(True, llama=llama)

    def run(*args, timeout=1800, **kwargs):
        subprocess.run(args, cwd=work, check=True, timeout=timeout, **kwargs)

    # Match the original native CPU build on the reference stand.
    build(work, llama, cpu, "llama", *LLAMA_OPTIONS, "-DGGML_CUDA=OFF", "-DGGML_NATIVE=ON", "-DGGML_OPENMP=ON",
          env=build_env)
    source = ROOT / "tests/quality/kld"
    capture = work / "capture"
    corpus_path = source / "corpus.json"
    if level == "regression":
        corpus = json.loads(corpus_path.read_bytes())
        quick = corpus["quick"]
        if tuple(quick) != QUICK:
            raise ValueError("Unexpected quick CPU reference selectors")
        names = [key.rsplit("/", 1)[0] for key in quick]
        subset = {"sets": {name: [corpus["sets"][name][0]] for name in names},
                  "quick": quick, "score_from": corpus["score_from"]}
        corpus_path = work / "quick-corpus.json"
        with corpus_path.open("x", encoding="utf-8") as output:
            json.dump(subset, output)
    build(work, source, capture, "qw_ref_capture", f"-DLLAMA_SRC={llama.as_posix()}",
          f"-DLLAMA_BUILD={cpu.as_posix()}", env=build_env)
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GGML_")}
    env["PATH"] = os.pathsep.join((str(cpu / "bin"), str(Path(os.environ["SYSTEMROOT"]) / "System32")))
    exe = capture / "qw_ref_capture.exe"
    run(exe, "--self-test", env=env)
    run(exe, "record", "--backend", "cpu", "--threads", "20", "--score-threads", "6", "--ubatch", "512",
        "--model", shards[0], "--corpus", corpus_path, "--out", work / "ref_cpu", env=env,
        timeout=3600 if level == "kld" else 1800)
