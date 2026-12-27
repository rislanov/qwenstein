"""Run or independently audit the registered 4K static decode Full KLD gate."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"tests/regression"), str(TOOLS)]
import margins
import report
from inputs import registered_input
from runtime import Runtime, binding, remaining, terminate, write
from validate import (SERVER, digest, hex_digest, read, require, unique_object,
                      verify_build, verify_loaded)

LIMITS_SHA = "e13ef84d29ab38e05894ada3dbe7a4ede71453ae0dd113a5f76bab79309280a2"
EVIDENCE = ("positions.jsonl", "report.json", "launch.json", "run.log")
METRICS = ("mean", "p99", "p999", "top1")


def gate(stats, limits):
    for metric in METRICS[:3]:
        require(stats[metric] <= limits[metric+"_max"], metric)
    require(stats["top1"] >= limits["top1_min"], "top1")
    require(stats["sets"].keys() == limits["sets_mean_max"].keys(), "set coverage")
    for name, limit in limits["sets_mean_max"].items():
        require(stats["sets"][name]["mean"] <= limit, f"{name} mean")
    buckets = stats["buckets"]
    require(buckets["2-4K"]["mean"] <= buckets["0-1K"]["mean"] * limits["late_to_early_mean_max"],
            "late to early mean")
    conf = stats["conf"][str(limits["conf_tau"])]
    require(conf["count"] > 0 and conf["top1"] >= limits["conf_top1_min"], "high confidence top1")
    base = limits["baseline"]
    require(stats["mean"] <= 1.25 * base["mean"] and stats["p99"] <= 1.25 * base["p99"]
            and stats["top1"] >= base["top1"] - .003, "Tier B 2.2 baseline regression")


def match(actual, expected):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), "report fields")
        for key in expected:
            match(actual[key], expected[key])
    elif isinstance(expected, float):
        # Python fmean and the Rust sorted sequential sum can differ in rounding.
        require(type(actual) in (float, int) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                "inconsistent derived metric")
    else:
        require(type(actual) is type(expected) and actual == expected, "inconsistent report")


def score(rows, observed, corpus, reference, limits, engine="qwenstein"):
    expected = {(m["set"], m["sequence"], m["pos"]): m["margin"] for m in margins.extract(reference, corpus)}
    # Cargo enables serde_json preserve_order. Sequence order follows the original corpus.
    positions = [(name, index, pos) for name, group in corpus["sets"].items()
                 for index, ids in enumerate(group) for pos in range(corpus["score_from"], len(ids))]
    for row, key in zip(rows, positions, strict=True):
        require(type(row["sequence"]) is int and type(row["pos"]) is int
                and (row["set"], row["sequence"], row["pos"]) == key, "position order or coverage")
        require(type(row["top1"]) is int and type(row["top5"]) in (float, int)
                and row["top5"] in (0, .2, .4, .6, .8, 1) and type(row["kld"]) in (float, int)
                and type(row["margin"]) in (float, int) and row["margin"] == expected[key],
                "ranking or reference margin")
    stats = report.summarize(rows, corpus)
    elapsed = observed["elapsed_s"]
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0, "invalid KLD elapsed time")
    match(observed, dict(stats, engine=engine, mode="decode", selection="full", tier_b_version="2.2",
                         status="PASS", failed=[], elapsed_s=elapsed))
    gate(stats, limits)
    gate(observed, limits)
    return {key: stats[key] for key in ("count", *METRICS)}


def compare(control, candidate, control_sha):
    require(control["source"] == control_sha and candidate["source"] != control_sha, "wrong arms")
    require(control["mode"] == candidate["mode"] == "decode" and candidate["inputs"] == control["inputs"],
            "comparison geometry or input drift")
    for key in ("count", *METRICS):
        require(candidate["metrics"][key] == control["metrics"][key], f"nonzero Full KLD delta: {key}")


def build(path, sha, source, profile):
    require(digest(path) == sha, "unregistered build manifest")
    files = verify_build(read(path), source, profile)
    directory = Path(files[SERVER]["path"]).parent
    require(directory.is_absolute() and {p.name.lower() for p in directory.glob("*.dll")}
            == {name for name in files if name.endswith(".dll")}, "unregistered runtime DLLs")
    return files


def inputs(root):
    entries = read(ROOT/"inputs.lock.json")["files"]
    pins = {}

    def load(item):
        pins[item["path"]] = item["sha256"]
        return registered_input(root, item)

    def one(name):
        item, = [e for e in entries if e["path"].endswith("/"+name)]
        return load(item)

    profile = one("profiles/default.qprof")
    corpus_path = one("tests/quality/kld/corpus.json")
    n0 = one("tests/quality/kld/n0.json")
    thresholds = one("tests/quality/kld/thresholds.json")
    require(digest(thresholds) == LIMITS_SHA, "Unregistered threshold file")
    limits = read(thresholds)
    require(limits.get("status") != "pending_calibration" and read(n0).get("status") != "pending_calibration",
            "KLD calibration pending")
    require(digest(n0) == limits["n0_sha256"]
            and digest(corpus_path) == limits["corpus_sha256"], "unregistered KLD data")
    corpus = read(corpus_path)
    refs = [load(e) for e in entries if e["purpose"] == "Full KLD CPU logits"]
    ref = refs[0].parent.parent
    require(len(refs) == 20 and set(refs) == {ref/name/f"{i}.bin" for name, group in corpus["sets"].items()
                                             for i in range(len(group))}, "incomplete ref_cpu")
    require(sum(1 for _ in margins.extract(ref, corpus)) == 43776, "wrong Full KLD geometry")
    shards = sorted(load(e) for e in entries if e["purpose"] == "GGUF weights")
    require(len(set(shards)) == 2, "missing GGUF shard")
    return SimpleNamespace(profile=profile, corpus_path=corpus_path, corpus=corpus, limits=limits,
                           ref=ref, shards=shards, pins=pins)


def command(files, data):
    return [files[SERVER]["path"], "kld", *map(str, data.shards), "--ref", str(data.ref),
            "--corpus", str(data.corpus_path), "--mode", "decode", "--set", "full",
            "--profile-file", str(data.profile), "--adapt", "0"]


def launch(out, files, data, timeout):
    out.mkdir()
    deadline = monotonic() + timeout
    runtime = Runtime(files, data.shards, out, deadline)
    cmd = command(files, data)
    with (out/"run.log").open("xb") as log:
        child = subprocess.Popen(cmd, cwd=out, env=runtime.env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        receipt = dict(command=cmd, pid=child.pid, timeout_s=timeout)
        try:
            receipt["loaded"] = binding(child.pid, runtime.images[SERVER], runtime.expected(SERVER), deadline)
            receipt["exit"] = child.wait(timeout=remaining(deadline, timeout))
        finally:
            terminate(child)
            write(out/"launch.json", receipt)


def audit(out, files, data, source, build_sha):
    launch_info = read(out/"launch.json")
    require(launch_info["command"] == command(files, data) and type(launch_info["exit"]) is int
            and launch_info["exit"] == 0, "incorrect Full KLD invocation")
    verify_loaded(files, launch_info["loaded"], SERVER, "full")
    with (out/"positions.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line, object_pairs_hook=unique_object) for line in stream]
    scores = score(rows, read(out/"report.json"), data.corpus, data.ref, data.limits)
    evidence = {name: digest(out/name) for name in EVIDENCE}
    return dict(source=source, build_sha256=build_sha, inputs=data.pins, mode="decode", metrics=scores,
                evidence=evidence)


def load_control(path, pin, control_sha):
    require(path and digest(path) == pin, "pinned reference required")
    control = read(path)
    require(control["role"] == "control" and control["source"] == control_sha and control["mode"] == "decode"
            and hex_digest(control["build_sha256"]), "wrong control source, mode or build")
    require(control["evidence"] == {name: digest(path.parent/name) for name in EVIDENCE},
            "changed reference evidence")
    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "run", "audit"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inputs-root", required=True, type=Path)
    parser.add_argument("--build-manifest", required=True, type=Path)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--timeout-s", type=int)
    parser.add_argument("--control", type=Path, help="approved reference receipt.json")
    parser.add_argument("--control-sha256")
    parser.add_argument("--record-control", action="store_true", help="Record a reference only, no candidate verdict")
    parser.add_argument("--control-source", required=True, help="Independent reference source SHA")
    args = parser.parse_args()
    require(hex_digest(args.source_sha, 40), "full source SHA required")
    if args.action != "preflight":
        require(args.out, "output directory required")
        if args.action == "run":
            require(args.timeout_s and args.timeout_s > 0 and sys.platform == "win32", "Windows and timeout required")
    control = None
    require(hex_digest(args.control_source, 40), "full control SHA required")
    require(args.record_control == (args.source_sha == args.control_source), "Expected a distinct candidate SHA")
    if not args.record_control:
        control = load_control(args.control, args.control_sha256, args.control_source)
    else:
        require(not args.control and not args.control_sha256, "unexpected control")
    data = inputs(args.inputs_root.resolve(strict=True))
    if control:
        require(control["inputs"] == data.pins, "reference input drift")
    files = build(args.build_manifest, args.build_sha256, args.source_sha, data.profile)
    if args.action == "preflight":
        print("Full KLD inputs and runtime verified")
        return
    out = args.out.resolve()
    if args.action == "run":
        launch(out, files, data, args.timeout_s)
    result = audit(out, files, data, args.source_sha, args.build_sha256)
    result["role"] = "control" if args.record_control else "candidate"
    if control:
        compare(control, result, args.control_source)
        result["control_sha256"] = args.control_sha256
    path = out/"receipt.json"
    if args.action == "run":
        write(path, result)
    else:
        require(read(path) == result, "receipt drift")
    print(result["role"], result["metrics"], digest(path))


if __name__ == "__main__":
    main()
