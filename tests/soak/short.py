"""Run and verify one isolated 4K graph soak on the trusted Windows stand."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/regression"))
from inputs import registered_input
from runtime import Runtime, binding, remaining, terminate, write
from validate import SERVER, digest, read, require, verify_build

LIMIT = 16 << 20


def verify_cycles(stdout, stderr, builds):
    data = json.loads(stdout)
    targets = dict(engine="qwenstein", mode="soak", profile="default.qprof", cold_requests=100,
                   tier_a_checks=10, decode_tokens=50000, token_timeouts=0, cpu_failures=0,
                   restore_checks=300, build_cycles=33, memory_pass=True)
    for key, expected in targets.items():
        require(type(data[key]) is type(expected) and data[key] == expected, f"Invalid {key}")
    for key in ("private", "vram"):
        start, end, delta = (data[f"{key}_{x}_bytes"] for x in ("start", "end", "delta"))
        require(all(type(n) is int for n in (start, end, delta)) and min(start, end) >= 0
                and delta == end - start and (delta if key == "private" else -delta) <= LIMIT,
                f"Invalid {key} memory growth")
    cycles = re.findall(r"^bench soak cycle=(\d+) cold_tokens=([1-9]\d*) committed_decode=(\d+)$", stderr, re.M)
    require([(int(n), int(tokens)) for n, _, tokens in cycles] == [(i, i*500) for i in range(1, 101)]
            and all(int(cold) <= 4096 for _, cold, _ in cycles), "Incomplete cold or decode sequence")
    samples = re.findall(r"^bench soak cycle=(\d+) rss_bytes=\d+ private_bytes=\d+ vram_free_bytes=\d+$",
                         stderr, re.M)
    require(list(map(int, samples)) == list(range(10, 101, 10)), "Missing memory samples")
    count = data["builds_completed"]
    require(type(count) is int and count > 0 and len(list(builds.glob("load-*.log"))) == count,
            "Incomplete build list")
    require(all(type(data[k]) in (int, float) and math.isfinite(data[k]) for k in ("build_phase_s", "elapsed_s"))
            and 0 < data["build_phase_s"] <= data["elapsed_s"], "Invalid build load timing")
    for index in range(count):
        log = (builds / f"load-{index:03}.log").read_text(encoding="utf-8")
        require(re.search(r"^\s*Finished `release` profile .*target\(s\) in ", log, re.M)
                and not re.search(r"^error[:\[]", log, re.M), "Failed background build")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "source", "build", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    deadline = monotonic() + args.seconds
    source = args.source.resolve(strict=True)
    out = args.out.resolve()

    def checkout():
        def git(*cmd):
            return subprocess.check_output(["git", *cmd], cwd=source, text=True, timeout=30).strip()
        require(git("rev-parse", "HEAD") == args.sha and not git("status", "--porcelain"),
                "Use a clean source tree at the registered build SHA")

    checkout()
    require(os.name == "nt" and not out.is_relative_to(source) and args.seconds > 0,
            "Expected the trusted Windows stand, external output and positive budget")
    require(digest(args.build) == args.build_sha256, "Changed distribution registration")
    files = verify_build(read(args.build), args.sha, source / "profiles/default.qprof")
    entries = read(ROOT / "inputs.lock.json")["files"]
    pins = [e for e in entries if e["purpose"] == "GGUF weights"]
    require(len(pins) == 2, "Expected two shards")
    for suffix in ("/tests/fixtures/fixture_4k.json", "/tests/quality/kld/corpus.json"):
        item, = [e for e in entries if e["path"].endswith(suffix)]
        pins.append(item)
    first, second, fixture, corpus = [registered_input(args.workspace.resolve(), e) for e in pins]
    runtime = Runtime(files, [first, second], source, deadline)
    exe = runtime.images[SERVER]
    require(shutil.disk_usage(out.parent).free >= 20 << 30, "Insufficient build space")
    out.mkdir()
    builds = out / "builds"
    cmd = list(map(str, [exe, "bench", first, second, fixture, "--soak", "--corpus", corpus,
                         "--soak-dir", builds]))
    env = runtime.env | {"QWENSTEIN_GGML_LIB_DIR": str(exe.parent), "QWENSTEIN_ENGINE_LIB_DIR": str(exe.parent),
                         "CARGO_TERM_COLOR": "never"}
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_TARGET_DIR"):
        env.pop(key, None)
    receipt = dict(command=cmd, source=args.sha, build=args.build_sha256, seconds=args.seconds,
                   inputs={e["path"]: e["sha256"] for e in pins}, verified=False)
    try:
        with (out / "stdout.json").open("xb") as stdout, (out / "stderr.log").open("xb") as stderr:
            remaining(deadline, args.seconds)
            with subprocess.Popen(cmd, cwd=source, env=env, stdout=stdout, stderr=stderr,
                                  creationflags=subprocess.CREATE_NO_WINDOW) as child:
                try:
                    receipt["loaded"] = binding(child.pid, exe, runtime.expected(SERVER), deadline)
                    receipt["exit"] = child.wait(timeout=remaining(deadline, args.seconds))
                finally:
                    terminate(child)
        require(receipt["exit"] == 0, "Soak exited unsuccessfully")
        checkout()
        receipt["summary"] = verify_cycles((out / "stdout.json").read_text(encoding="utf-8"),
                                            (out / "stderr.log").read_text(encoding="utf-8"), builds)
        receipt["verified"] = True
    finally:
        write(out / "receipt.json", receipt)


if __name__ == "__main__":
    main()
