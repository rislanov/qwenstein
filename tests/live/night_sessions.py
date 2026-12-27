"""Collect matched windows on persistent, populated Windows inference servers."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep, time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_runtime import check_retry, identity, policy, turn, workload
from inputs import load
from runtime import Runtime, remaining, write
from validate import LOCK, digest, metric, read, require, verify_build


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_sample(depth, rows):
    first, other, resumed, control, canceled, retry = rows
    require(len({r["request_id"] for r in rows}) == len(rows), "Duplicate request")
    require(all(depth - 1024 <= r["prompt_ids"] <= depth - r["generated_ids"]
                and r["cached_ids"] >= depth - 1200 for r in rows), "Insufficient populated prefix")
    require(identity(first) == identity(resumed), "Changed tool IDs or prefix after switching sessions")
    identity(other)
    check_retry(control, canceled, retry, "decode")
    return dict(capacity=depth, prompt=retry["prompt_ids"], output=retry["generated_ids"],
                ids=fingerprint([identity(r) for r in rows if r["completed"]]),
                ttft_ms=1000 * metric(retry, "ttft_s"),
                decode_tps=metric(retry, "decode_steps") / metric(retry, "decode_s"))


def memory(pid, deadline):
    # The server is idle after the successful retry. Use the same settling time for every window.
    remaining(deadline, 1)
    sleep(1)
    private = int(subprocess.check_output(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", f"(Get-Process -Id {pid}).PrivateMemorySize64"],
        timeout=remaining(deadline, 10)))
    free = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        timeout=remaining(deadline, 10)))
    require(private > 0 and free > 0, "Missing memory counters")
    return dict(private_bytes=private, free_vram_bytes=free << 20)


def tape(depth, encode):
    warm, oak = workload("tool", depth, encode)
    ash = deepcopy(oak)
    ash["messages"][-1]["content"] = ash["messages"][-1]["content"].replace("oak", "ash")
    count = deepcopy(oak)
    count["messages"][-1]["content"] = "Enumerate the integers from 1 to 250, separated by commas."
    count["max_tokens"] = 384
    turns = [("A", oak, "oak", None), ("B", ash, "ash", None), ("A", oak, "oak", None),
             ("A", count, None, None), ("A", count, None, "decode"), ("A", count, None, None)]
    expected = [len(encode(body["messages"], body["tools"])) for body in (warm, oak, ash, count)]
    require(all(depth - 1024 <= n <= depth - 384 for n in expected), "Unexpected prompt occupancy")
    return warm, turns, [expected[i] for i in (0, 1, 2, 1, 3, 3, 3)]


def clean_server_log(path):
    text = path.read_text(encoding="utf8")
    # prefill_retry is a policy flag. The engine logs an actual retry as a separate word.
    require(text and not re.search(r"\b(?:retry(?:ing)?|retries|timeouts?|timed out)\b", text, re.I),
            "Missing server log or unexpected retry/timeout")


def collect(runtime, depth, out, prepared, state):
    folder = out / str(depth)
    warm, turns, counts = prepared
    request_hash = fingerprint(turns)
    report = dict(early=[], late=[], request=request_hash, warmup_request=fingerprint(warm))
    with runtime.server(folder, depth, ram="8G" if depth == 262144 else "4G", strict=None) as port:
        policy(folder, depth, True)
        pid = read(folder / "launch.json")["pid"]
        number = 1
        state.update(pid=pid, last_attempted_turn=number, last_completed_turn=0, last_successful_turn=0)
        write(out / "status.json", state)
        cold = turn(runtime, folder, port, warm, number, session="A")
        require(cold["completed"] is True, "Cold turn incomplete")
        state.update(last_completed_turn=number)
        clean_server_log(folder / "server.log")
        require(cold["cached_ids"] == 0 and cold["prompt_ids"] == counts[0], "Missing cold populated input")
        state.update(last_successful_turn=number)
        write(out / "status.json", state)
        for index, window in enumerate(["warmup"] + ["early"] * 3 + ["late"] * 3):
            rows = []
            for i, (session, body, key, boundary) in enumerate(turns, 1):
                number += 1
                state.update(last_attempted_turn=number, window=window, sample=index)
                write(out / "status.json", state)
                row = turn(runtime, folder, port, body, number, boundary=boundary, session=session, key=key)
                if row["completed"] is True:
                    state.update(last_completed_turn=number)
                    write(out / "status.json", state)
                clean_server_log(folder / "server.log")
                require(row["prompt_ids"] == counts[i] and row["completed"] is (boundary is None),
                        "Turn completion or occupancy mismatch")
                rows.append(row)
            result = verify_sample(depth, rows)
            require(result["output"] == 384, "Short decode")
            keys = [session for session, *_ in turns]
            result.update(memory(pid, runtime.deadline), request=request_hash, verified=True, recovered=True,
                          tool_turns=sum(bool(t[2]) for t in turns), cancellations=sum(not r["completed"] for r in rows),
                          switches=sum(a != b for a, b in zip(keys, keys[1:])), last_turn=number, time=time())
            if window == "warmup":
                report[window] = result
            else:
                require(result["ids"] == report["warmup"]["ids"], "Drift from warmup IDs")
                report[window].append(result)
            write(out / f"{depth}.json", report)
            state.update(last_successful_turn=number)
            write(out / "status.json", state)
    clean_server_log(folder / "server.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--inputs-lock", type=Path, default=LOCK)
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--depth", type=int, choices=[131072, 262144])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    require(args.seconds > 0, "Invalid deadline")
    deadline = monotonic() + args.seconds
    out = args.out.resolve()
    out.mkdir()
    state = dict(started=time(), source=args.source_sha, build=args.build_sha256, inputs=digest(args.inputs_lock),
                 seconds=args.seconds, depths=[args.depth] if args.depth else [131072, 262144])
    write(out / "status.json", state)
    try:
        require(digest(args.build_manifest) == args.build_sha256, "Unexpected registered build")
        require(digest(args.inputs_lock) == digest(LOCK), "Expected the checkout input lock")
        require(all(e["sha256"] for e in read(LOCK)["files"]), "KLD calibration pending")
        inputs = load(args.inputs_root, args.inputs_lock)
        manifest = read(args.build_manifest)
        require("test_patch_sha256" not in manifest, "Expected production build")
        files = verify_build(manifest, args.source_sha, inputs.profile)
        (out / "profiles").mkdir()
        shutil.copy2(inputs.profile, out / "profiles/default.qprof")
        runtime = Runtime(files, inputs.shards, out, deadline)
        runtime.env["QWENSTEIN_ENGINE_REPLAY_IDS"] = "1"
        for depth in state["depths"]:
            state.update(capacity=depth, last_attempted_turn=0, last_completed_turn=0,
                         last_successful_turn=0, window="cold", sample=None, pid=None)
            write(out / "status.json", state)
            prepared = tape(depth, inputs.encode)
            write(out / f"{depth}-tape.json", dict(request=fingerprint(prepared[1]), prompts=prepared[2]))
            remaining(deadline, 1)
            if not args.preflight:
                collect(runtime, depth, out, prepared, state)
    except BaseException as error:
        write(out / "status.json", state | dict(exit=1, failure=str(error), ended=time()))
        raise
    write(out / "status.json", state | dict(exit=0, ended=time(), preflight=args.preflight))


if __name__ == "__main__":
    main()
