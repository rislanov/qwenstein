"""Compare observed tests to the versioned inventory."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADER = ["target", "name", "level", "fixtures", "expected", "selection"]
RUST = ("lib", "bin", "bench", "trace")


def index(rows):
    manifest = {}
    for row in rows:
        target, name, level, fixtures, expected, selection = row
        key = target, name
        ordinary = selection == "ordinary"
        if (key in manifest or not all(field.strip() for field in row)
                or expected != "pass" or level not in (*"012345", "optional")
                or selection not in ("ordinary", "ignored", "diagnostic", "experiment")
                or ordinary != (level == "0")
                or (level == "optional") != (selection in ("diagnostic", "experiment"))
                or (target not in RUST and not (ordinary and target.endswith((".py", ".test.mjs"))))):
            raise ValueError(f"duplicate or invalid manifest entry {row}")
        manifest[key] = tuple(row[2:])
    if not manifest:
        raise ValueError("empty manifest")
    return manifest


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != HEADER:
            raise ValueError("invalid inventory header")
        return index(rows)


def exact(expected, observed):
    wanted, got = Counter(expected), Counter(observed)
    if not wanted or got != wanted or len(got) != sum(got.values()):
        raise ValueError(f"missing {wanted - got}, extra {got - wanted}, selected {len(got)}")


def registrations(manifest, plan):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key in model registrations")
        return obj

    cases = json.loads(plan.read_bytes(), object_pairs_hook=unique)["cases"]
    if any(set(case) != {"level", "name"} or type(case["level"]) is not int
           or case["level"] not in (1, 2, 3) for case in cases):
        raise ValueError("Expected Level 1–3 test names without hardware input paths")
    expected = [(target, name, policy[0]) for (target, name), policy in manifest.items()
                if policy[0] in ("1", "2", "3")]
    exact(expected, [("lib", case["name"], str(case["level"])) for case in cases])


def results(expected, rows):
    exact(expected, [name for name, _, _ in rows])
    for name, status, seconds in rows:
        if (status != "pass" or type(seconds) not in (float, int)
                or not math.isfinite(seconds) or seconds < 0):
            raise ValueError(f"failed, skipped or invalid result for {name}")


def parse_listing(text):
    lines = [line for line in text.splitlines() if line]
    count = len(lines) - 1
    if (not lines or lines[-1] != f"{count} test{'s' if count != 1 else ''}, 0 benchmarks"
            or any(not line.endswith(": test") for line in lines[:-1])):
        raise ValueError(f"invalid libtest list: {lines[-2:]}")
    return [line[:-6] for line in lines[:-1]]


def rust_lists(expected, listing, ignored):
    exact(list(expected), parse_listing(listing))
    subset = [name for name in expected if expected[name]]
    names = parse_listing(ignored)
    if subset or names:
        exact(subset, names)


def rust_pass(name, text):
    if (re.findall(r"^test (.+) \.\.\. ok$", text, re.M) != [name]
            or not re.search(r"^test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured;", text, re.M)):
        raise ValueError(f"expected exactly one pass: {name}")


ARTIFACTS = dict(zip(RUST, ("lib-qwenstein", "bin-qwenstein", "test-bench", "test-trace")))
WINDOWS = ("runtime::arena::verification::tests::", "runtime::arena::windows::",
           "runtime::engine::generation::prompt_cache_ram::ram_cache_switch_restores_the_same_continuation_as_cold_prefill",
           "runtime::engine::generation::prompt_cache::cache_history_layout_matches_windows_runtime_without_a_context",
           "runtime::mmvq_tests::", "runtime::c1_replay::",
           "runtime::telemetry::host_metrics::", "runtime::soak::soak_reads_private_commit_from_the_current_process")


def windows_only(name):
    return name == "runtime::engine::gates::gate_soak" or name.startswith(WINDOWS)


def rust(manifest, directory, build, run):
    targets = list(ARTIFACTS.values())
    features = ["chat-http", "ggml-cpu", "runtime"]
    if sys.platform == "linux":
        features.insert(1, "ci-stubs")
    elif sys.platform != "win32":
        raise ValueError(f"unsupported platform: {sys.platform}")
    saved = directory / "profile.json"
    directory.mkdir(parents=True, exist_ok=True)
    events = [json.loads(line) for line in build.read_text(encoding="utf-8-sig").splitlines()]
    if ([i for i, event in enumerate(events) if event.get("reason") == "build-finished"]
            != [len(events) - 1] or events[-1].get("success") is not True):
        raise ValueError("expected one final successful Cargo build")
    executables = {}
    for item in events:
        if item.get("reason") == "compiler-artifact" and item.get("executable") and item["profile"]["test"]:
            info = item["target"]
            key = info["kind"][0] + "-" + info["name"]
            if key in executables or sorted(item["features"]) != features:
                raise ValueError(f"duplicate artifact or wrong features: {key}")
            executables[key] = item["executable"]
    profile = {"platform": sys.platform, "features": features, "targets": executables}
    if not isinstance(executables, dict) or not all(isinstance(exe, str) and exe for exe in executables.values()):
        raise ValueError("invalid Cargo targets")
    exact(targets, list(executables))
    for target, exe in executables.items():
        for suffix, flags in ((".list", []), (".ignored.list", ["--ignored"])):
            text = subprocess.check_output([exe, "--list", *flags], cwd=ROOT, text=True, timeout=30)
            (directory / (target + suffix)).write_text(text, encoding="utf-8")
    saved.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    exact([target + suffix for target in targets for suffix in (".list", ".ignored.list")],
          [path.name for path in directory.glob("*.list")])
    for target in targets:
        listing, ignored = [(directory / (target + suffix)).read_text(encoding="utf-8-sig")
                            for suffix in (".list", ".ignored.list")]
        expected = {name: policy[-1] != "ordinary" for (module, name), policy in manifest.items()
                    if ARTIFACTS.get(module) == target
                    and (sys.platform == "win32" or not windows_only(name))}
        rust_lists(expected, listing, ignored)
        print(sys.platform, "runtime", target, len(expected), "ignored", sum(expected.values()))
        if run:
            selected = [name for name in expected if not expected[name]]
            rows = []
            with (directory / (target + ".jsonl")).open("w", encoding="utf-8") as log:
                for name in selected:
                    start = time.perf_counter()
                    case = subprocess.run([executables[target], name, "--exact", "--test-threads=1"],
                                          cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, timeout=180)
                    elapsed = time.perf_counter() - start
                    try:
                        case.check_returncode()
                        rust_pass(name, case.stdout)
                    except (ValueError, subprocess.CalledProcessError):
                        print(json.dumps([name, "fail", elapsed, case.stdout]), file=log)
                        raise
                    rows.append([name, "pass", elapsed])
                    print(json.dumps(rows[-1]), file=log, flush=True)
            results(selected, rows)


def tap(text):
    rows = []
    for block in re.split(r"(?=^(?:not )?ok [0-9]+ - )", text, flags=re.M)[1:]:
        status, name = block.splitlines()[0].split(" - ", 1)
        seconds = float(re.search(r"^  duration_ms: (\S+)", block, re.M)[1]) / 1000
        rows.append([name, "pass" if status.startswith("ok ") else "fail", seconds])
    return rows


def offline(manifest, output):
    registrations(manifest, ROOT / "tests/selectors/cases.json")
    modules = sorted({target for target, _ in manifest if target not in RUST})
    files = subprocess.check_output(["git", "ls-files", "--cached", "--others",
                                     "--exclude-standard", "*.py", "*.test.mjs"], cwd=ROOT, text=True)
    exact(modules, [path for path in files.splitlines()
                    if Path(path).name.startswith("test") or path.endswith(".test.mjs")])
    failures = []
    for target in modules:
        python = target.endswith(".py")
        cmd = ([sys.executable, "-I", "-B", HERE / "unittest_one.py", target] if python
               else ["node", "--test", "--test-reporter=tap", target])
        run = subprocess.run(cmd, cwd=ROOT, text=True, encoding="utf-8", capture_output=True, timeout=180)
        log = output / (target + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(run.stdout, encoding="utf-8")
        log.with_suffix(".stderr").write_text(run.stderr, encoding="utf-8")
        try:
            rows = json.loads(run.stdout) if python else tap(run.stdout)
            log.with_suffix(".json").write_text(json.dumps(rows), encoding="utf-8")
            results([name for module, name in manifest if module == target], rows)
            run.check_returncode()
            print(target, len(rows))
        except (ValueError, subprocess.CalledProcessError) as error:
            failures.append((target, str(error)))
    if failures:
        raise ValueError(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, help="Python and Node output directory")
    parser.add_argument("--rust", type=Path, help="directory for observed libtest lists")
    parser.add_argument("--build", type=Path, help="Cargo all-targets JSONL to produce Rust lists")
    parser.add_argument("--run-rust", action="store_true", help="execute Level 0 Rust cases")
    args = parser.parse_args()
    if bool(args.build) != bool(args.rust) or (args.run_rust and not args.build):
        parser.error("supply --rust and --build together for Rust checks")
    if not (args.offline or args.rust):
        parser.error("select --offline or --rust")
    inventory = load(HERE / "manifest.csv")
    if args.rust:
        rust(inventory, args.rust, args.build, args.run_rust)
    if args.offline:
        args.offline.mkdir(parents=True, exist_ok=True)
        offline(inventory, args.offline)
    print('Inventory entries', len(inventory))
