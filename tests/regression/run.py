"""Run the complete Windows regression with restored inputs and explicit build binding."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from subprocess import TimeoutExpired
import sys
from time import monotonic

# Isolated Python mode omits the entry point directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_cases import cache_switch, disk_restart, exchange, g9
from inputs import load, write_tapes
from runtime import Runtime, write
from validate import (LOCK, REFERENCE_SHA, control_files, FIXED_SELECTOR, QUICK_SELECTOR, SERVER, TESTS, digest, log_value, read,
                      require, verify, verify_build, verify_geometry)

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).with_name("reference.json")
WORKLOAD_SECONDS = 2100


def fixed(out, runtime, env, tape, capacity, arm):
    log = runtime.test(out, FIXED_SELECTOR, env | {"QWEN_CAPACITY": str(capacity),
                       "QWEN_ARM": arm, "QWEN_TAPE": str(tape)}, 270 if capacity != 65536 else 140)
    session = log_value(log, "gate_session")
    verify_geometry(session, capacity, arm == "B", "slots")
    result = log_value(log, "gate_fixed")
    values = {key: result[key] for key in ("first", "predictions", "logits", "warm", "cursor")}
    require(len(values["predictions"]) == 2048 and len(values["logits"]) == 16, "Incomplete fixed tape")
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fixed_pair(out, runtime, env, tape, capacity):
    a, b = [fixed(out / f"tape-{capacity}-{arm}", runtime, env, tape, capacity, arm) for arm in "AB"]
    require(a == b, f"Static and fitted tapes differ at {capacity}")
    return a


def quick(out, runtime, env):
    runtime.test(out, QUICK_SELECTOR, env, 270, handshake=False)
    report = read(out / "report.json")
    path = out / "positions.jsonl"
    require(report["status"] == "PASS" and len(path.read_bytes().splitlines()) == 5952,
            "Quick KLD did not qualify all positions")
    return digest(path)


def fixed64(out, runtime, env, tape):
    with runtime.server(out / "auto-65536", 65536, strict=None, with_policy=True) as auto:
        write(out / "policy-65536.json", auto)
    policy = auto["policy"]
    require(policy["source"] == "automatic", "64K server did not use automatic policy")
    verify_geometry(policy, 65536, True, "slots_per_pool")
    return fixed(out / "tape-65536", runtime, env, tape, 65536, "B")


def suite(out, args, inputs, files, control):
    out.mkdir()
    working = out / "engine"
    (working / "profiles").mkdir(parents=True)
    shutil.copy2(inputs.profile, working / "profiles/default.qprof")
    tapes = write_tapes(out, inputs.corpus)
    options = {"out": str(out), "control_sha": args.control_sha, "control_manifest": str(args.control_manifest.resolve()),
               "build_manifest": str(args.build_manifest.resolve()), "source_sha": args.source_sha,
               "inputs_root": str(args.inputs_root.resolve()), "inputs_lock": str(args.inputs_lock.resolve())}
    binding = {"source_sha": args.source_sha, "mode": "corpus", "host_launched": False,
               "command": sys.orig_argv, "command_cwd": str(Path.cwd()), "options": options,
               "inputs_root": str(args.inputs_root.resolve()),
               "inputs": {"profile": str(inputs.profile), "corpus": str(inputs.corpus), "oracle": str(inputs.oracle),
                          "g9": str(inputs.g9), "cpu_reference": str(inputs.ref),
                          "shards": list(map(str, inputs.shards)),
                          "tapes": {str(depth): str(path) for depth, path in tapes.items()}}}
    results, hashes = [], {}
    reference = read(REFERENCE)
    env = {"QWEN_SHARD1": str(inputs.shards[0]), "QWEN_SHARD2": str(inputs.shards[1]),
           "QWENSTEIN_ENGINE_BARE_BOOLEAN": "0", "QWEN_QUICK": str(inputs.corpus),
           "QWEN_QUICK_PROFILE": str(inputs.profile), "QWEN_QUICK_REF": str(inputs.ref)}

    def check(name, action, hashed=False):
        try:
            result = action()
            if hashed:
                hashes[name] = result
                require(result == reference[name], f"Digest differs for {name}")
            results.append({"gate": name, "pass": True, "result": result if hashed else True})
        except (KeyError, OSError, RuntimeError, SyntaxError, TimeoutExpired, TypeError, ValueError) as error:
            results.append({"gate": name, "pass": False, "error": str(error)})
            raise
        finally:
            write(out / "results.json", results)
            write(out / "observed-hashes.json", hashes)

    try:
        # The control runs in a separate working directory before the candidate GPU window.
        control_dir = out / "control"
        (control_dir / "profiles").mkdir(parents=True)
        shutil.copy2(inputs.profile, control_dir / "profiles/default.qprof")
        oracle = Runtime(control, inputs.shards, control_dir, monotonic() + 720)
        for depth, tape in tapes.items():
            name = f"tape-{depth}" if depth == 65536 else f"tape-{depth}-B"
            observed = fixed(control_dir / name, oracle, env, tape, depth, "B")
            require(observed == reference[f"fixed-{depth}"], f"Control digest differs at {depth}")

        start = monotonic()
        runtime = Runtime(files, inputs.shards, working, start + WORKLOAD_SECONDS)
        write(out / "runtime.json", {"server": runtime.expected(SERVER), "tests": runtime.expected(TESTS)})
        for depth in (131072, 262144):
            check(f"fixed-{depth}", lambda: fixed_pair(out, runtime, env, tapes[depth], depth), hashed=True)
        check("quick-4096", lambda: quick(out / "quick-4096", runtime, env), hashed=True)
        check("fixed-65536", lambda: fixed64(out, runtime, env, tapes[65536]), hashed=True)
        check("g9-short", lambda: g9(out, runtime, read(inputs.g9), inputs.encode))
        check("headerless-and-switch", lambda: cache_switch(out, runtime, exchange, inputs.encode))
        check("disk-restart", lambda: disk_restart(out, runtime, exchange, inputs.encode))
        elapsed = monotonic() - start
        results.append({"gate": "gpu-window", "pass": elapsed <= WORKLOAD_SECONDS, "elapsed_s": elapsed})
        write(out / "results.json", results)
        if elapsed > WORKLOAD_SECONDS:
            raise TimeoutError("Regression exceeded 2100 seconds")
        write(out / "run.json", binding | {"exit": 0})
        verify(out, args.build_manifest, args.source_sha, REFERENCE, inputs.profile, args.inputs_lock, args.control_sha)
    except BaseException as error:
        status = 124 if isinstance(error, (TimeoutError, TimeoutExpired)) else 1
        write(out / "run.json", binding | {"exit": status, "error": f"{type(error).__name__}: {error}"})
        raise
    print(f"Eight regression results and four digests verified: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for logs, receipts and isolated cache")
    parser.add_argument("--inputs-root", type=Path, required=True, help="root populated by the restore command")
    parser.add_argument("--inputs-lock", type=Path, default=ROOT / "inputs.lock.json")
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--control-sha", required=True, help="Independently pinned source revision of the control")
    parser.add_argument("--control-manifest", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="verify inputs and build without running GPU tests")
    args = parser.parse_args()
    try:
        require(digest(args.inputs_lock) == digest(LOCK), "Corpus run needs the checkout input lock")
        require(digest(REFERENCE) == REFERENCE_SHA, "Unregistered regression digests")
        require(read(REFERENCE).get("status") != "pending_calibration", "KLD calibration pending")
        require(read(ROOT / "tests/quality/kld/n0.json").get("status") != "pending_calibration",
                "Independent N0 calibration pending")
        inputs = load(args.inputs_root, args.inputs_lock)
        files = verify_build(read(args.build_manifest), args.source_sha, inputs.profile)
        control = control_files(args.control_manifest, inputs.profile, files, args.control_sha, args.source_sha)
        if args.preflight:
            print("Regression input bytes and build bindings verified.")
            return
        require(sys.platform == "win32", "The regression runner requires a Windows CUDA build")
        out = args.out.resolve()
        require(shutil.disk_usage(out.parent).free >= 20 << 30, "Regression requires 20 GiB free")
        suite(out, args, inputs, files, control)
    except (TimeoutError, TimeoutExpired) as error:
        parser.exit(124, f"Regression timed out: {error}\n")
    except (ImportError, KeyError, OSError, RuntimeError, SyntaxError, TypeError, ValueError) as error:
        parser.exit(1, f"Regression failed: {error}\n")


if __name__ == "__main__":
    main()
