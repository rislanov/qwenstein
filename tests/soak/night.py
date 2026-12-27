"""Schedule the short graph workload on the stand and check matched long windows."""
import argparse
import json
import os
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import sleep, time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from short import LIMIT, ROOT, digest, read, require, write

sys.path.insert(0, str(ROOT / "tests/live"))
from night_sessions import clean_server_log, fingerprint


def assess(start, now, state):
    if "started" not in state:
        return "scheduled" if now < start else "missed" if now > start + 300 else "due"
    if not start <= state["started"] <= start + 300:
        return "missed"
    if "exit" not in state:
        pid = state.get("waiter")
        if type(pid) is int and pid > 0:
            if os.name == "nt":
                import ctypes
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenProcess.restype = ctypes.c_void_p
                handle = kernel.OpenProcess(0x100000, False, pid)
                if handle:
                    try:
                        if kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 258:
                            return "running"
                    finally:
                        kernel.CloseHandle(ctypes.c_void_p(handle))
            else:
                try:
                    os.kill(pid, 0)  # Check existence without sending a signal.
                except (ProcessLookupError, OverflowError):
                    return "interrupted"
                except PermissionError:
                    pass
                return "running"
        return "interrupted"
    return "finished" if type(state["exit"]) is int and state["exit"] == 0 else "failed"


def outcome(out, state, start, now, scheduled, plan):
    status = assess(start, now, state)
    if status == "finished":
        paths = {"receipt": out / "short/receipt.json"}
        if "long_seconds" in plan:
            paths["drift"] = out / "drift.json"
        if state.get("schedule") != scheduled or any(
                not path.is_file() or state.get(key) != digest(path) for key, path in paths.items()):
            return "failed"
        if "long_seconds" in plan:
            try:
                short = read(paths["receipt"])
                if (short["verified"] is not True or short["source"] != plan["sha"] or
                        short["build"] != plan["build_sha256"] or read(out / "schedule.json") != plan or
                        read(out / "drift.json") != long_report(plan, out)):
                    return "failed"
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                return "failed"
    return status


def drift(depth, early, late, limits):
    require(depth in (131072, 262144) and len(early) == len(late) >= 3, "Missing matched windows")
    require(set(limits) == {"ttft_ms", "decode_tps"} and all(
        type(x) in (int, float) and 0 <= x < 1 for x in limits.values()), "Invalid frozen tolerances")
    for left, right in zip(early, late, strict=True):
        for row in (left, right):
            require(row["capacity"] == depth and row["recovered"] is True and row["verified"] is True,
                    "Incorrect or unrecovered sample")
            require(all(type(row[k]) is int and row[k] >= minimum for k, minimum in (
                ("tool_turns", 3), ("cancellations", 1), ("switches", 2), ("prompt", depth-1024),
                ("output", 1), ("private_bytes", 1), ("free_vram_bytes", 1)))
                and row["prompt"] + row["output"] <= depth, "Incomplete populated session")
            require(all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] > 0
                        for k in limits), "Invalid performance observations")
            for key in ("request", "ids"):
                h = row[key]
                require(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                        "Missing request or output digest")
        require(all(left[k] == right[k] for k in ("prompt", "output", "tool_turns", "cancellations",
                                                  "switches", "request", "ids")), "Window mismatch")
        require(right["private_bytes"] - left["private_bytes"] <= LIMIT
                and left["free_vram_bytes"] - right["free_vram_bytes"] <= LIMIT, "Memory drift")
    ratios = {key: median(b[key]/a[key] for a, b in zip(early, late, strict=True)) for key in limits}
    require(ratios["ttft_ms"] <= 1 + limits["ttft_ms"] and ratios["decode_tps"] >= 1 - limits["decode_tps"],
            "Late session drift")
    return ratios


def long_sessions(plan, out):
    seconds = plan["long_seconds"]
    require(type(seconds) is int and seconds > 0, "Missing long-session budget")
    folder = out / "long"
    cmd = [sys.executable, "-I", "-B", str(ROOT / "tests/live/night_sessions.py"),
           "--inputs-root", plan["workspace"], "--build-manifest", plan["build"],
           "--build-sha256", plan["build_sha256"], "--source-sha", plan["sha"],
           "--out", str(folder), "--seconds", str(seconds)]
    with (out / "long.log").open("xb") as log:
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            require(child.wait(timeout=seconds + 30) == 0, "Long sessions failed")
        finally:
            if child.poll() is None:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=True, timeout=20)
                child.wait(timeout=20)
    write(out / "drift.json", long_report(plan, out))


def long_report(plan, out):
    folder = out / "long"
    status = read(folder / "status.json")
    require(type(status["exit"]) is int and status["exit"] == 0 and status["preflight"] is False and status["source"] == plan["sha"]
            and status["inputs"] == digest(ROOT / "inputs.lock.json") and status["build"] == plan["build_sha256"]
            and status["seconds"] == plan["long_seconds"] and status["capacity"] == 262144
            and 0 < status["ended"] - status["started"] <= status["seconds"]
            and status["last_attempted_turn"] == status["last_completed_turn"] == status["last_successful_turn"] == 43
            and status["depths"] == [131072, 262144],
            "Missing long-session evidence")
    reports = {"status_sha256": digest(folder / "status.json")}
    for depth in status["depths"]:
        path = folder / f"{depth}.json"
        rows = read(path)
        windows = [rows["warmup"], *rows["early"], *rows["late"]]
        require([r["last_turn"] for r in windows] == list(range(7, 44, 6))
                and all(r["ids"] == windows[0]["ids"] and r["request"] == rows["request"]
                        and r["output"] == 384 and r["verified"] is True and r["recovered"] is True
                        for r in windows),
                "Incomplete or mismatched sample sequence")
        server = folder / str(depth)
        log = server / "server.log"
        clean_server_log(log)
        turns = [digest(server / f"turn-{n}.json") for n in range(1, 44)]
        reports[str(depth)] = dict(
            sha256=digest(path), log_sha256=digest(log), turns_sha256=fingerprint(turns),
            ratios=drift(depth, rows["early"], rows["late"], plan["limits"][str(depth)]))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("wait", "status"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    require(digest(args.plan) == args.sha256, "Changed schedule")
    plan = read(args.plan)
    start = plan["start_utc_epoch"]
    out = Path(plan["out"])
    require(out.is_absolute() and not out.resolve().is_relative_to(ROOT) and type(start) is int,
            "Expected an external directory and UTC timestamp")
    state_path = out / "short-state.json"
    if args.action == "status":
        state = read(state_path) if state_path.is_file() else {}
        status = outcome(out, state, start, time(), args.sha256, plan)
        print(json.dumps(dict(night=status, source=plan["sha"])))
        if status != "finished" and status not in ("scheduled", "due", "running"):
            raise SystemExit(1)
        return
    require(type(plan["seconds"]) is int and plan["seconds"] > 0, "Invalid timeout")
    out.mkdir()
    write(out / "schedule.json", plan)
    while time() < start:
        sleep(max(0, min(60, start - time())))
    require(assess(start, time(), {}) == "due" and digest(args.plan) == args.sha256, "Missed or changed schedule")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == plan["harness"]
            and not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "Harness changed")
    state = dict(started=time(), schedule=args.sha256, waiter=os.getpid())
    write(state_path, state)
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).with_name("short.py")), "--out", str(out / "short")]
    for key in ("workspace", "source", "sha", "build", "build_sha256", "seconds"):
        cmd += ["--" + key.replace("_", "-"), str(plan[key])]
    state["exit"] = 1
    try:
        with (out / "short.log").open("xb") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                require(child.wait(timeout=plan["seconds"] + 30) == 0, "Short soak failed")
            finally:
                if child.poll() is None:
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=True, timeout=20)
                    child.wait(timeout=20)
        receipt = out / "short/receipt.json"
        result = read(receipt)
        require(result["verified"] is True and result["source"] == plan["sha"]
                and result["build"] == plan["build_sha256"], "Incorrect short soak")
        state["receipt"] = digest(receipt)
        if "long_seconds" in plan:
            write(state_path, {k:v for k,v in state.items() if k != "exit"})
            long_sessions(plan, out)
            state["drift"] = digest(out / "drift.json")
        state["exit"] = 0
    finally:
        state["ended"] = time()
        write(state_path, state)
    raise SystemExit(state["exit"])


if __name__ == "__main__":
    main()
