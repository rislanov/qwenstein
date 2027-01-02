"""Run private #19 workloads from scripts/build-test.ps1 output on Windows.

python -B tools/prefill/profile_series.py BUILD/build.json TAPE OUT --shards FILE1 FILE2
Use fresh OUT folders outside Git. The tape contains capacity, cold and targets
as in gate_fixed. For --suffix supply a separate warm array. At 4096 use
the #17 cold prefix, empty targets and 19 warm IDs. Trace and observe require
--control pointing to a matching completed uninstrumented series directory.
One fresh process per attempt. Warm times end at the first engine ID, not SSE.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from statistics import median

SELECTOR = "runtime::engine::profile::profile_fixed"
SLOTS = {4096: [782, 2130, 730], 131072: [581, 1644, 558], 262144: [392, 1194, 424]}
PARITY = ("continuation", "greedy", "output", "migrations", "routing", "misses", "swaps", "mapped", "warm_id",
          "slots", "expert_budget", "chunk", "retries")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_tape(tape, steps, suffix):
    cap, cold, targets = (tape[k] for k in ("capacity", "cold", "targets"))
    warm = tape.get("warm", [])
    require(cap in SLOTS and len(warm) == suffix and 0 <= suffix <= 1025, "bad tape geometry")
    if cap == 4096:
        require((steps, suffix) == (0, 19) and 0 < len(cold) < cap - 19, "bad short control")
    else:
        require(len(cold) == cap - 4096 and len(targets) == 2048, "wrong fixed workload")
        require(steps in (32, 128, 512, 2048) and (not suffix or steps == 2048), "bad window")
    require(all(type(x) is int and 0 <= x < 248320 for x in cold + targets + warm), "bad token ID")


def schedule(mode, pairs):
    if mode not in ("aa", "demand"):
        require(pairs == 0, "diagnostic runs are single attempts")
        return [(mode, False)]
    require(pairs >= 5 and (mode == "aa" or pairs % 2 == 0), "need balanced demand pairs")
    runs = [("warmup", False)]
    for i in range(pairs):
        for arm in ("AB" if i % 2 == 0 else "BA"):
            runs.append((f"{i + 1}{arm}", mode == "demand" and arm == "B"))
    return runs


def environment(parent, demand, mode):
    require(parent.get("CUDA_LAUNCH_BLOCKING", "0") == "0", "disable CUDA_LAUNCH_BLOCKING")
    env = {k: v for k, v in parent.items() if not k.upper().startswith(("QWEN", "QW19_"))}
    env["QWENSTEIN_ENGINE_BARE_BOOLEAN"] = "0"
    if demand:
        env["QWEN_ON_DEMAND"] = "1"
    if mode == "trace":
        env["QWENSTEIN_ENGINE_PROFILE_NVTX"] = "1"
    if mode == "greedy":
        env["QW19_GREEDY"] = "1"
    if mode in ("trace", "observe"):
        env["QWENSTEIN_ENGINE_PREFILL_TRACE"] = "1"
        env["QWENSTEIN_ENGINE_PREFILL_CPU_TIME"] = "1"
    return env


def check(a, b):
    for key in PARITY:
        require(key in a and key in b and a[key] == b[key], f"parity mismatch: {key}")


def effective(lines, requested, suffix):
    active = []
    for line in lines:
        require(b"prefill retry " not in line, "prefill retried")
        if line.startswith(b"warm prefill "):
            data = json.loads(line[len(b"warm prefill "):])
            active.append((data["rows"], data["W"]))
    expected = requested and 64 <= suffix <= 1024
    require(active == ([(suffix, 1)] if expected else []), "unexpected on-demand activation")
    return expected


def baseline(folder, identity, demand=False):
    plan = json.loads((folder / "plan.json").read_bytes())
    require(plan["identity"] == identity and plan["mode"] in ("aa", "demand"), "control mismatch")
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_bytes().splitlines()]
    require(plan["plan"] == [list(p) for p in schedule(plan["mode"], (len(rows) - 1) // 2)]
            and [[x["label"], x["demand"]] for x in rows] == plan["plan"]
            and all(x["ok"] for x in rows), "incomplete series")
    for row in rows:
        check(rows[0]["result"], row["result"])
    selected = [row["result"] for row in rows[1:] if row["demand"] == demand]
    require(bool(selected), "no matching control arm")
    return selected


def launch(command, stdout, stderr, env, out, timeout):
    with subprocess.Popen(command, env=env, cwd=out, stdout=stdout, stderr=stderr) as child:
        try:
            if child.wait(timeout):
                raise RuntimeError("profile workload failed")
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=False)
            child.kill()
            raise


def run(args):
    tape = json.loads(args.tape.read_bytes())
    cap = tape["capacity"]
    validate_tape(tape, args.steps, args.suffix)
    require(not args.on_demand or args.mode in ("trace", "observe"), "use demand for paired runs")
    require(args.mode != "demand" or args.suffix, "demand needs a warm suffix")
    pairs = args.pairs
    if pairs is None:
        pairs = {"aa": 5, "demand": 10}.get(args.mode, 0)
    plan = schedule(args.mode, pairs)
    build = json.loads(args.build.read_bytes())
    files = build["files"]
    exe = Path(files["qwenstein-tests.exe"]["path"]).resolve()
    for name, entry in files.items():
        file = Path(entry["path"]).resolve()
        require(file.parent == exe.parent and file.name.lower() == name and
                sha(file) == entry["sha256"], "build manifest mismatch")
    out = args.out.resolve()
    require(not out.is_relative_to(Path(__file__).resolve().parents[2]), "use private output outside Git")
    out.mkdir(parents=True)
    identity = dict(build=sha(args.build), source=build["source_sha"], model=list(map(sha, args.shards)),
                    tape=sha(args.tape), capacity=cap, steps=args.steps, suffix=args.suffix,
                    profile=build["profile_sha256"], toolchain=build["toolchain"])
    compare = args.mode in ("trace", "observe")
    require(bool(args.control) == compare, "supply --control only for observe and trace")
    controls = baseline(args.control, identity, args.on_demand) if compare else []
    manifest = dict(identity=identity, mode=args.mode, plan=plan, on_demand=args.on_demand)
    if args.mode == "trace":
        manifest["nsys"] = subprocess.check_output(["nsys", "--version"], text=True).strip()
    (out / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    control = controls[0] if controls else None
    for label, demand in plan:
        env = environment(os.environ, demand or args.on_demand, args.mode)
        env.update(QWEN_TAPE=str(args.tape.resolve()), QWEN_SHARD1=str(args.shards[0].resolve()),
                   QWEN_SHARD2=str(args.shards[1].resolve()), QW19_STEPS=str(args.steps),
                   QW19_SUFFIX=str(args.suffix), PATH=str(exe.parent) + os.pathsep + env["PATH"])
        command = [str(exe), "--exact", SELECTOR, "--ignored", "--nocapture", "--test-threads=1"]
        if args.mode == "trace":
            command = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
                       "--sample=none", "-o", str(out / "timeline"), *command]
        log = out / (label + ".stdout")
        row = dict(label=label, demand=demand or args.on_demand, ok=False)
        try:
            row["gpu"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.limit",
                 "--format=csv,noheader"], text=True).strip()
            with log.open("wb") as stdout, (out / (label + ".stderr")).open("wb") as stderr:
                launch(command, stdout, stderr, env, out, args.timeout)
            if args.mode == "trace":
                require((out / "timeline.nsys-rep").stat().st_size > 0, "missing Nsight capture")
            with (out / (label + ".stderr")).open("rb") as lines:
                row["active"] = effective(lines, row["demand"], args.suffix)
            lines = [line.split(b"qw19 ", 1)[1] for line in log.read_bytes().splitlines() if b"qw19 " in line]
            require(len(lines) == 1, "missing or duplicate receipt")
            result = json.loads(lines[0])
            require(result["slots"] == SLOTS[cap] and not result["retries"] and
                    (result["capacity"], result["rows"], result["steps"], result["suffix"]) ==
                    (cap, len(tape["cold"]), args.steps, args.suffix), "unexpected execution")
            if control is None:
                control = result
            check(control, result)
            if controls:
                row["time_ratios"] = {key: result[key] / median(x[key] for x in controls)
                                      for key in ("prefill_s", "decode_s", "warm_s") if result[key]}
            row.update(ok=True, result=result)
        finally:
            with (out / "runs.jsonl").open("a", encoding="utf-8") as output:
                print(json.dumps(row), file=output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("tape", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", nargs=2, type=Path, required=True)
    parser.add_argument("--mode", choices=("aa", "demand", "greedy", "observe", "trace"), default="aa")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--suffix", type=int, default=0)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--on-demand", action="store_true")
    run(parser.parse_args())
