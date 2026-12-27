"""Verify a full regression report against the registered build and independent reference."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path, PureWindowsPath
import re
import sys
import subprocess

GATES = ("fixed-131072", "fixed-262144", "quick-4096", "fixed-65536",
         "g9-short", "headerless-and-switch", "disk-restart", "gpu-window")
FIXED_SELECTOR = "runtime::engine::gates::gate_fixed"
QUICK_SELECTOR = "runtime::kld::server_quick_4k"
PRIMARY_SLOTS = {4096: [782, 2130, 730], 65536: [672, 1872, 625],
                 131072: [581, 1644, 558], 262144: [392, 1194, 424]}
SERVER = "qwenstein.exe"
TESTS = "qwenstein-tests.exe"
HOST = "qwenstein-host.exe"
ARCHIVE_HINT = "Use the matching historical validator for archived reports."
BACKEND = "qwenstein_backend.dll"
BLAS = {"cublas64_13.dll", "cublaslt64_13.dll"}
CORE = {BACKEND, "qwenstein_ggml.dll"}
REQUIRED_LOADED_DLLS = CORE | BLAS
REQUIRED_FILES = REQUIRED_LOADED_DLLS | {SERVER, TESTS, "cudart64_13.dll"}
REQUIRED_TOOLS = {"rustc", "cargo", "msvc", "cmake", "cuda", "driver", "python"}
PARTIAL_OPTIONS = {"--compute-only", "--check-auto", "--capacity-study", "--study-capacity",
                   "--agent-replay", "--qualify-disk-default", "--disk-opt-in", "--record-reference", "--preflight"}
REFERENCE_SHA = "e2bf867df7cc300cf28f59e1b8a186f29438787913b27e14b49654b94ecfedd5"
REFERENCE = Path(__file__).with_name("reference.json")
LOCK = Path(__file__).resolve().parents[2] / "inputs.lock.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON keys in regression evidence")
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hex_digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[a-f0-9]{{{length}}}", value) is not None


def metric(record, key, minimum=0, maximum=None):
    value = record.get(key)
    require(type(value) in (float, int) and isfinite(value) and value > minimum
            and (maximum is None or value <= maximum), f"Invalid or missing metric: {key}")
    return value


class RuntimeFiles(dict):
    """Keep the independently verified layout when projecting the per-process hashes."""

    def __init__(self, files, native):
        super().__init__(files)
        self.native = native


def native_revision(sha):
    # An archived build without a registered native backend keeps the legacy requirements.
    command = ["git", "show", f"{sha}:scripts/build-test.ps1"]
    result = subprocess.run(command, cwd=LOCK.parent, capture_output=True, timeout=10)
    return result.returncode == 0 and b"qsa_backend = 'native'" in result.stdout


def required_dlls(files):
    if getattr(files, "native", False):
        return CORE
    return REQUIRED_LOADED_DLLS


def check_modules(files, names):
    if getattr(files, "native", False):
        require(not any(n.lower().startswith("cublas") and n.lower().endswith(".dll") for n in names),
                "Unexpected cuBLAS module in native QSA runtime")


def verify_build(manifest, expected_sha, profile, *, fault=False, overlay=False):
    require(("test_patch_sha256" in manifest) == fault and (fault or overlay or
            manifest.get("product_source_sha", expected_sha) == expected_sha), "Unexpected test-only build")
    require(hex_digest(expected_sha, 40) and manifest.get("source_sha") == expected_sha,
            "Build source SHA differs from the requested source SHA")
    require(manifest.get("profile_sha256") == digest(profile), "Build profile digest differs")
    require(manifest.get("features") == ["runtime"] and manifest.get("settings") == {},
            "Build features or inherited experiment settings differ from the regression control")
    for flag in ("rustflags", "cargo_encoded_rustflags"):
        require(flag in manifest and manifest[flag] in (None, ""), f"Unexpected build setting: {flag}")
    tools = manifest["toolchain"]
    require(REQUIRED_TOOLS <= tools.keys() and all(tools[key] for key in REQUIRED_TOOLS),
            "Incomplete build toolchain")
    native = native_revision(expected_sha)
    require(manifest.get("qsa_backend", "cublas") == ("native" if native else "cublas"),
            "Build layout differs from source revision")
    files = RuntimeFiles(manifest["files"], native)
    check_modules(files, files)
    required = required_dlls(files) | (REQUIRED_FILES - REQUIRED_LOADED_DLLS)
    require(required <= files.keys(), "Build manifest omits a required binary")
    for name, record in files.items():
        path = Path(record["path"]).resolve(strict=True)
        require(path.name.lower() == name and hex_digest(record["sha256"])
                and digest(path) == record["sha256"], f"Build binary digest or path differs: {name}")
    directories = {Path(files[name]["path"]).resolve().parent for name in required}
    require(len(directories) == 1, "Build runtime binaries must come from one distribution")
    check_modules(files, (p.name for p in next(iter(directories)).iterdir()))
    return files


def verify_loaded(files, binding, name, label):
    check_modules(files, binding)
    expected = {dll: record["sha256"] for dll, record in files.items()
                if dll == name or dll.endswith(".dll")}
    require(required_dlls(files) | {name} <= binding.keys()
            and all(expected.get(dll) == sha for dll, sha in binding.items()),
            f"Unexpected loaded modules: {label}")


def test_log(folder, files, selector, expected_env=None):
    receipt = read(folder / "receipt.json")
    verify_loaded(files, receipt["loaded_sha256"], TESTS, folder.name)
    command = receipt["command"]
    require(type(receipt["exit"]) is int and receipt["exit"] == 0 and len(command) >= 2
            and Path(command[0]).resolve() == Path(files[TESTS]["path"]).resolve()
            and command[1] == selector and {"--exact", "--ignored", "--test-threads=1"} <= set(command[2:]),
            f"Incorrect test selection or exit: {folder.name}")
    if expected_env is not None:
        environment = receipt["environment"]
        require(environment.keys() == expected_env.keys()
                and all(Path(environment[key]).resolve() == Path(expected).resolve()
                        if isinstance(expected, Path) else environment[key] == expected
                        for key, expected in expected_env.items()), f"Test input environment differs: {folder.name}")
    log = (folder / "run.log").read_text(encoding="utf-8")
    require(log.splitlines().count("running 1 test") == 1 and f"test {selector} ... " in log
            and "test result: ok. 1 passed; 0 failed; 0 ignored;" in log,
            f"Expected exactly one test to complete: {folder.name}")
    return log


def log_value(log, marker):
    prefix = marker + " {"
    rows = [line.split(prefix, 1)[1] for line in log.splitlines() if prefix in line]
    require(len(rows) == 1, f"Expected exactly one {marker} row")
    return json.loads("{" + rows[0], object_pairs_hook=unique_object)


def verify_geometry(row, capacity, fitted, slots):
    require(row["capacity"] == capacity and row["fitted"] is fitted and row["hc0"] is False
            and row["geometry"]["mode"] == "fixed" and row["geometry"]["level"] == "primary"
            and row[slots] == PRIMARY_SLOTS[capacity], f"Unexpected primary geometry at {capacity}")


def control_files(manifest, profile, candidate, control_sha, candidate_sha):
    require(hex_digest(control_sha, 40) and control_sha != candidate_sha, "Pin a distinct control source SHA")
    files = verify_build(read(manifest), control_sha, profile)
    require(Path(files[TESTS]["path"]).resolve() != Path(candidate[TESTS]["path"]).resolve(),
            "Use separate control and candidate builds")
    return files


def verify_tapes(report, files, reference, env, tapes, *, control=False):
    hashes = {}
    for capacity, arms in ((131072, "AB"), (262144, "AB"), (65536, "B")):
        for arm in ("B" if control else arms):
            name = f"tape-{capacity}" if capacity == 65536 else f"tape-{capacity}-{arm}"
            expected = env | {"QWEN_CAPACITY": str(capacity), "QWEN_ARM": arm,
                              "QWEN_TAPE": tapes[str(capacity)]}
            expected["QWEN_ADMIT"] = report / name / "admit"
            log = test_log(report / name, files, FIXED_SELECTOR, expected)
            verify_geometry(log_value(log, "gate_session"), capacity, arm == "B", "slots")
            fixed = log_value(log, "gate_fixed")
            require(len(fixed["predictions"]) == 2048 and len(fixed["logits"]) == 16,
                    f"Incomplete fixed tape at {capacity}")
            metric(fixed, "prefill_s")
            metric(fixed, "decode_s")
            fields = {key: fixed[key] for key in ("first", "predictions", "logits", "warm", "cursor")}
            encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
            key = f"fixed-{capacity}"
            hashes[key] = hashlib.sha256(encoded).hexdigest()
            if not control:
                require(hashes[key] == reference[key], f"Fixed tape digest differs at {capacity}/{arm}")
    return hashes


def verify_turns(report, files, fixture, panel):
    for name in ("g9", "headerless-default", "cache-switch", "warm-control", "before-restart", "after-restart"):
        verify_loaded(files, read(report / name / "loaded.json"), SERVER, name)
    g9 = read(report / "g9-turns.json")
    from http_cases import cached, exact, verify_g9, verify_stream
    verify_g9(g9, fixture, panel.expression)
    require(g9["turns"][0]["expected_prompt_ids"] == fixture["n"], "Frozen G9 initial ID count differed")
    for turn in g9["turns"]:
        verify_stream(turn)

    def turn_ids(turn):
        verify_stream(turn)
        require(turn["http_status"] == 200, "Headerless request failed")
        metric(turn, "semantic_ttft_s")
        usage = turn["usage"]
        return usage["total_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    default_first, default_second = map(turn_ids, read(report / "headerless-default-turns.json"))
    first, second, side, back = map(turn_ids, read(report / "cache-switch-turns.json"))
    require(default_first[1] == first[1] == side[1] == 0
            and default_second[1] >= default_first[0] > 0 and second[1] >= first[0] > 0
            and back[1] >= second[0] > 0, "Headerless reuse or session isolation differs")
    policy_log = (report / "headerless-default/server.log").read_text(encoding="utf-8")
    verify_geometry(log_value(policy_log, "qwenstein server policy"), 4096, True, "slots_per_pool")
    disk = read(report / "disk-restart.json")
    turns = read(report / "restart-turns.json")
    for name in ("side", "returned"):
        verify_stream(turns[name])
    for name in ("primed", "warm_control", "resumed", "shared"):
        turn_ids(turns[name])
    primed, warm, resumed, shared = (turns[name] for name in ("primed", "warm_control", "resumed", "shared"))
    require(warm["request"] == resumed["request"] and exact(warm) == exact(resumed),
            "Disk restart changed the continued request or response")
    cold = turns["cold_control"]
    turn_ids(cold)
    require(cold["request"] == primed["request"] and exact(cold) == exact(primed),
            "Disk prime differs from the cold control")
    after = (report / "after-restart/server.log").read_text(encoding="utf-8")
    marker = "qwenstein request timing "
    timing = [json.loads(line[len(marker):], object_pairs_hook=unique_object)
              for line in after.splitlines() if line.startswith(marker)]
    sources = [row for row in timing if row.get("completed") is True and row["cache_source"] == "disk"]
    require([row["cached_ids"] for row in sources] == [cached(shared), cached(resumed)],
            "Disk restart server log disagrees with cached response usage")
    require(disk["equal"] is True and disk["restart_cached"] == cached(resumed)
            and cached(resumed) >= disk["restart_floor"] == primed["usage"]["total_tokens"] >= 101345
            and disk["new_cached"] == cached(shared) >= disk["system_end"] >= 1352
            and disk["disk_sources"] == len(sources) >= 2, "Disk restart response or reuse evidence differs")
    require(metric(disk, "restart_ttft_s") == resumed["semantic_ttft_s"]
            and metric(disk, "warm_ttft_s") == warm["semantic_ttft_s"], "Disk restart latency receipt drift")
    for name in ("before-restart", "after-restart"):
        shutdown = read(report / name / "shutdown.json")
        require(shutdown["graceful"] is True and type(shutdown["exit"]) is int and shutdown["exit"] == 0,
                "Disk restart shutdown failed")


def verify_inputs(run, profile, lock):
    entries = read(lock)["files"]

    def match(path, suffix):
        matches = [entry for entry in entries if ("/" + entry["path"]).endswith(suffix)]
        require(len(matches) == 1, f"Expected one registry input for {suffix}")
        pin = matches[0]
        require(path.stat().st_size == pin["size"] and digest(path) == pin["sha256"],
                f"Run input does not match its locked bytes: {path}")
        return pin

    inputs = run["inputs"]
    profile_path = Path(inputs["profile"]).resolve()
    require(profile_path == profile.resolve(), "Regression input profile path differs")
    corpus = Path(inputs["corpus"]).resolve()
    match(profile_path, "/profiles/default.qprof")
    match(corpus, "/tests/quality/kld/corpus.json")
    weights = sorted(entry["path"] for entry in entries if entry["purpose"] == "GGUF weights")
    require(len(weights) == len(inputs["shards"]) == 2, "Missing registry model shards")
    shards = [Path(path).resolve() for path in inputs["shards"]]
    for shard, suffix in zip(shards, weights, strict=True):
        match(shard, suffix)
    from inputs import generated_tapes
    generated = generated_tapes(corpus)
    tapes = {}
    for depth in (65536, 131072, 262144):
        tape = Path(inputs["tapes"][str(depth)]).resolve()
        require(tape.read_bytes() == generated[depth], f"Changed corpus tape at {depth}")
        tapes[str(depth)] = tape
    ref = Path(inputs["cpu_reference"]).resolve(strict=True)
    for subset in ("code", "tools", "prose_ru"):
        match(ref / subset / "0.bin", f"/ref_cpu/{subset}/0.bin")
    env = {"QWEN_SHARD1": shards[0], "QWEN_SHARD2": shards[1], "QWENSTEIN_ENGINE_BARE_BOOLEAN": "0",
           "QWEN_QUICK": corpus, "QWEN_QUICK_PROFILE": profile_path, "QWEN_QUICK_REF": ref}
    fixture = Path(inputs["g9"]).resolve()
    match(fixture, "/g9-input-131072/chain.json")
    import http_cases
    return env, tapes, read(fixture), http_cases


def verify_command(run, report, manifest, expected_sha, lock, control_sha):
    command = run["command"]
    drivers = [(index, Path(arg)) for index, arg in enumerate(command) if Path(arg).name == "run.py"]
    require(len(drivers) == 1, "Expected one regression driver in the run command")
    index, driver = drivers[0]
    args = command[index + 1:]
    cwd = Path(run.get("command_cwd", Path.cwd())).resolve(strict=True)
    driver = (cwd / driver).resolve(strict=True)
    require(driver.parts[-3:] == ("tests", "regression", "run.py"), "Invalid portable run command")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("out")
    for option in ("--build-manifest", "--inputs-root", "--source-sha"):
        parser.add_argument(option, required=True)
    parser.add_argument("--inputs-lock", default=str(driver.parents[2] / "inputs.lock.json"))
    parser.add_argument("--control-manifest", required=True)
    parser.add_argument("--control-sha", required=True)
    options, remainder = parser.parse_known_args(args)
    requested = {"out": report, "build_manifest": manifest, "inputs_root": run["inputs_root"],
                 "inputs_lock": lock, "source_sha": expected_sha}
    requested["control_sha"] = control_sha
    requested["control_manifest"] = run["options"]["control_manifest"]
    resolved = {key: str((cwd / value).resolve()) if key not in ("source_sha", "control_sha") else value
                for key, value in vars(options).items()}
    registered = {key: str(Path(value).resolve()) if key not in ("source_sha", "control_sha") else value
                  for key, value in requested.items()}
    require(not remainder and resolved == registered == run["options"], "Run command paths or source SHA differ")


def verify(report, manifest, expected_sha, reference, profile, lock=None, control_sha=None):
    """Require full successful results and bind every selected process to the same build."""
    receipt = report / "run.json"
    require(receipt.is_file(), f"Missing {receipt}. {ARCHIVE_HINT}")
    run = read(receipt)
    command = run["command"]
    require(isinstance(command, list) and all(isinstance(arg, str) for arg in command), "Invalid run command")
    require(not any(PureWindowsPath(arg).name == "regress.py" for arg in command), ARCHIVE_HINT)
    require(run["source_sha"] == expected_sha, "Run source SHA differs from the requested source SHA")
    require(run["mode"] == "corpus" and type(run["exit"]) is int and run["exit"] == 0
            and command and not any(arg.split("=", 1)[0] in PARTIAL_OPTIONS for arg in command),
            "Expected a successful full regression run")
    files = verify_build(read(manifest), expected_sha, profile)
    require(type(run["host_launched"]) is bool, "Missing host launch status")
    if run["host_launched"]:
        host = read(report / "host.json")
        require(HOST in files and host["exit"] == 0 and host["sha256"] == files[HOST]["sha256"]
                and Path(host["path"]).resolve() == Path(files[HOST]["path"]).resolve(),
                "Unexpected Windows host helper identity")
    lock = lock or LOCK
    verify_command(run, report, manifest, expected_sha, lock, control_sha)
    require(digest(REFERENCE) == REFERENCE_SHA, "Unregistered regression digests")
    reference = read(reference)
    require(reference == read(REFERENCE), "Reference digests differ from the pinned regression oracle")
    require(digest(lock) == digest(LOCK), "Corpus run needs the checkout input lock")
    env, tapes, fixture, panel = verify_inputs(run, profile, lock)
    control = control_files(Path(run["options"]["control_manifest"]), profile, files, control_sha, expected_sha)
    control_hashes = verify_tapes(report / "control", control, None, env, tapes, control=True)
    require(all(reference[key] == value for key, value in control_hashes.items()),
            "Control digests differ from the pinned corpus")
    hashes = read(report / "observed-hashes.json")
    require(set(reference) == set(GATES[:4]) and all(map(hex_digest, reference.values()))
            and hashes == reference, "Regression digests differ from the four expected values")
    results = read(report / "results.json")
    require(tuple(row["gate"] for row in results) == GATES, "Expected exactly eight ordered regression results")
    require(all(row["pass"] is True for row in results), "Regression result did not pass")
    require(all(row["result"] == reference[row["gate"]] for row in results[:4])
            and all(row["result"] is True for row in results[4:7]), "Regression result contradicts its evidence")
    metric(results[-1], "elapsed_s", maximum=2100)

    expected_runtime = {
        arm: {name: item["sha256"] for name, item in files.items() if name == binary or name.endswith(".dll")}
        for arm, binary in (("server", SERVER), ("tests", TESTS))
    }
    require(read(report / "runtime.json") == expected_runtime, "Regression runtime differs from the build")
    verify_tapes(report, files, reference, env, tapes)
    quick = report / "quick-4096"
    test_log(quick, files, QUICK_SELECTOR, env)
    quick_report = read(quick / "report.json")
    positions = quick / "positions.jsonl"
    require(quick_report["status"] == "PASS" and quick_report["count"] == 5952
            and len(positions.read_bytes().splitlines()) == 5952
            and digest(positions) == reference["quick-4096"], "Quick KLD positions or result differs")
    rates = quick_report.get("decode_tps")
    require(isinstance(rates, list) and len(rates) == 3
            and all(type(rate) in (float, int) and isfinite(rate) and rate > 0 for rate in rates),
            "Invalid or missing Quick metric: decode_tps")
    require(quick_report["slots_per_pool"] == PRIMARY_SLOTS[4096], "Unexpected Quick primary slots")
    auto = read(report / "policy-65536.json")
    verify_loaded(files, auto["runtime"], SERVER, "policy-65536")
    require(auto["policy"]["source"] == "automatic", "64K must use automatic policy")
    verify_geometry(auto["policy"], 65536, True, "slots_per_pool")
    verify_turns(report, files, fixture, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=ARCHIVE_HINT)
    parser.add_argument("--run-receipt", help=argparse.SUPPRESS)
    parser.add_argument("report", type=Path)
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--control-sha", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--inputs-lock", type=Path, default=LOCK)
    args = parser.parse_args()
    if args.run_receipt is not None:
        parser.error(ARCHIVE_HINT)
    try:
        verify(args.report, args.build_manifest, args.source_sha, args.reference, args.profile,
               args.inputs_lock, args.control_sha)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Regression validation failed: {error}\n")
    print("Eight regression results, four digests, and process bindings verified.")


if __name__ == "__main__":
    # Isolated Python omits the script directory needed by the sibling modules.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
