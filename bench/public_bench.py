"""Public single-engine measurements. No qualification or paired verdicts."""
import argparse
import csv
import ctypes
from hashlib import sha256
import http.client
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quick
import binding
import engines
import quick_probe
import replay

CAPACITIES = [4096, 131072, 262144]
MODEL = "qwen4-local"
DLLS = ("qwenstein_backend.dll", "qwenstein_ggml.dll", "cudart64_13.dll")
INTERVAL = 0.5
COUNTS = ("prompt", "cached", "output", "steps")
METRICS = ("prefill_tps", "decode_tps", "first_token_s", "visible_s", "s_per_token", "wall_s")
PEAKS = ("ram_mib", "vram_mib")
FIELDS = ("capacity", "repeat", "case", "status", *COUNTS, *METRICS, *PEAKS,
          "samples", "cache_source", "placement", "cache_ram_active", "cache_ram_bytes",
          "prefill_retries", "interrupted_prefill_retries", "cpu_timeouts", "output_sha256")
FAILURES = {"failed", "timeout", "invalid", "skipped", "cancel_unconfirmed", "interrupted", "teardown_failed", "prefill_recovered", "cpu_timeout"}


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return sha256(encode(data)).hexdigest()


def save(path, obj):
    path.write_bytes(encode(obj) + b"\n")


def fixtures(capacity):
    # " x" is padding, not a claim about the number of tokens after templating.
    messages = [
        dict(role="system", content="Ignore this padding:" + " x" * (capacity - 640)),
        dict(role="user", content="Write the word blue 200 times, separated by spaces. No other text."),
    ]
    call = dict(id="lookup-1", type="function", function=dict(name="lookup", arguments="{}"))
    history = messages + [
        dict(role="assistant", content=" ".join(["blue"] * 64)),
        dict(role="user", content="Call lookup and reply with only the returned code."),
        dict(role="assistant", content="", tool_calls=[call]),
        dict(role="tool", tool_call_id=call["id"], content="ORCHID"),
    ]
    opts = dict(temperature=0, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False),
                tools=[dict(type="function", function=dict(name="lookup", description="Return a code.",
                            parameters=dict(type="object", properties={})))])
    return dict(cold=dict(messages=messages, max_tokens=64, **opts),
                warm=dict(messages=history, max_tokens=16, **opts))


def plan(capacities, repeats, timeout):
    if (capacities not in ([4096], CAPACITIES) or type(repeats) is not int or not 1 <= repeats <= 100
            or type(timeout) is not int or not 1 <= timeout <= 86400):
        raise ValueError("invalid plan")
    return dict(schema=1, capacities=capacities, repeats=repeats, timeout_s=timeout,
                fixture_sha256={str(c): digest(fixtures(c)) for c in capacities},
                interval_s=INTERVAL, synthetic=False)


def schedule(manifest):
    for capacity in manifest["capacities"]:
        for repeat in range(manifest["repeats"] + 1):
            for case in ("cold", "warm"):
                yield dict(capacity=capacity, repeat=repeat, case=case)
        yield dict(capacity=capacity, repeat=1, case="retry")


def prefill_rate(case, source, new_ids, seconds):
    if type(new_ids) is not int or type(seconds) not in (int, float):
        raise ValueError("invalid prefill evidence")
    if case == "retry" and source == "ram-active" and new_ids == seconds == 0:
        return None
    if new_ids <= 0 or not 0 < seconds < math.inf:
        raise ValueError("inconsistent prefill evidence")
    rate = new_ids / seconds
    if not 0 < rate < math.inf:
        raise ValueError("invalid prefill rate")
    return rate


def measure(case, wire, timing):
    counts = (wire["prompt_tokens"], wire["cached_tokens"], wire["completion_tokens"])
    logged = (timing["prompt_ids"], timing["cached_ids"], timing["generated_ids"])
    if (wire.get("request_id") != timing["request_id"] or timing["completed"] is not True
            or counts != logged or any(type(n) is not int or n < 0 for n in counts + logged)
            or timing["new_ids"] != counts[0] - counts[1] or wire["tool_calls"]):
        raise ValueError("inconsistent request evidence")
    words = wire["content"].split()
    if case == "warm":
        correct = wire["finish_reason"] == "stop" and words == ["ORCHID"]
    else:
        correct = wire["finish_reason"] == "length" and words == ["blue"] * 64
    source = timing["cache_source"]
    if source not in ("cold", "active", "shared", "ram", "ram-active"):
        raise ValueError("unexpected cache source")
    steps = timing["decode_steps"]
    elapsed = timing["decode_s"]
    return dict(cache_source=source, prompt=counts[0], cached=counts[1], output=counts[2], steps=steps,
                new_ids=timing["new_ids"], prefill_s=timing["prefill_s"],
                prefill_tps=prefill_rate(case, source, timing["new_ids"], timing["prefill_s"]),
                decode_tps=steps / elapsed,
                first_token_s=timing["first_token_s"], visible_s=wire["ttft_s"],
                s_per_token=elapsed / (counts[2] - 1) if counts[2] > 1 else None, wall_s=wire["elapsed_s"], correct=correct,
                output_sha256=digest(wire["content"]))


def valid_prefill(row):
    new_ids = row["prompt"] - row["cached"]
    # Legacy bundles recorded only throughput. Full retries always need explicit evidence.
    if new_ids == 0 or "new_ids" in row or "prefill_s" in row:
        try:
            expected = prefill_rate(row["case"], row["cache_source"], row.get("new_ids"), row.get("prefill_s"))
        except ValueError:
            return False
        if row["new_ids"] != new_ids or "prefill_tps" not in row or row["prefill_tps"] != expected:
            return False
        if expected is None:
            return row["cache_ram_active"] and row["cache_ram_bytes"] > 0
    rate = row.get("prefill_tps")
    return new_ids > 0 and type(rate) in (int, float) and 0 < rate < math.inf


def valid(row):
    slots = row.get("slots_per_pool")
    if (any(type(row.get(k, 0)) is not int or row.get(k, 0) != 0
            for k in ("prefill_retries", "interrupted_prefill_retries", "cpu_timeouts"))
            or type(row.get("fitted")) is not bool or not isinstance(slots, list) or len(slots) != 3
            or any(type(n) is not int or n < 0 for n in slots)
            or row.get("placement") != digest([row["fitted"], slots])
            or type(row.get("cache_ram_active")) is not bool
            or type(row.get("cache_ram_bytes")) is not int or row["cache_ram_bytes"] < 0
            or row.get("cache_source") not in ("cold", "active", "shared", "ram", "ram-active")
            or any(type(row.get(k)) is not int or row[k] < 0 for k in COUNTS)
            or not valid_prefill(row)
            or any(type(row.get(k)) not in (int, float) or not 0 < row[k] < math.inf
                   for k in METRICS if k != "prefill_tps")
            or row.get("correct") is not True or not row["steps"]
            or max(row["visible_s"], row["first_token_s"]) > row["wall_s"]
            or (row["cached"] == 0) != (row["cache_source"] == "cold")
            or row["steps"] not in (row["output"] - 1, row["output"])
            or not math.isclose(row["decode_tps"] * row["s_per_token"] * (row["output"] - 1), row["steps"])
            or row["prompt"] + row["output"] > row["capacity"]
            or row["prompt"] < row["capacity"] - 768
            or not re.fullmatch("[a-f0-9]{64}", str(row.get("output_sha256")))):
        return False
    if row["case"] == "warm":
        return row["cached"] >= row["capacity"] - 768 and 0 < row["output"] <= 16
    if row["case"] == "retry":
        return (row["output"] == 64 and type(row.get("interrupted_after")) is int
                and 1 <= row["interrupted_after"] < 64)
    return row["output"] == 64 and row["cached"] == 0


def check_build(manifest):
    shards = manifest.get("gguf_sha256")
    runtime = manifest.get("runtime_sha256")
    if (not re.fullmatch("[0-9a-f]{40}", str(manifest.get("source")))
            or not isinstance(shards, list) or len(shards) != 2
            or not isinstance(runtime, dict) or set(runtime) != set(DLLS)
            or not all(isinstance(manifest.get(k), str) and manifest[k].strip() for k in ("gpu", "cpu", "driver"))
            or not all(type(manifest.get(k)) is int and manifest[k] > 0 for k in PEAKS)):
        raise ValueError("missing build or hardware information")
    for sha in (*shards, *runtime.values(), manifest.get("profile_sha256"), manifest.get("executable_sha256")):
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("missing build or model digest")


def report(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    expected = plan(manifest["capacities"], manifest["repeats"], manifest["timeout_s"])
    if (type(manifest.get("synthetic")) is not bool or any(
            manifest.get(k) != v for k, v in expected.items() if k != "synthetic")):
        raise ValueError("unknown schema or changed fixtures")
    if not manifest["synthetic"]:
        check_build(manifest)
    failed = manifest.get("failed_checks", [])
    if not isinstance(failed, list) or any(k not in ("kld", "paired", "regression") for k in failed):
        raise ValueError("unknown external check")
    index = {}
    lines = (directory / "attempts.jsonl").read_bytes().splitlines(keepends=True)
    torn = bool(lines and not lines[-1].endswith(b"\n"))
    for line in lines[:-1] if torn else lines:
        row = json.loads(line)
        if row.get("manifest_sha256") != digest(manifest):
            raise ValueError("attempt belongs to a different manifest")
        key = row["capacity"], row["repeat"], row["case"]
        if key in index:
            raise ValueError("duplicate attempt")
        index[key] = row
    rows = []
    for slot in schedule(manifest):
        item = index.pop(tuple(slot.values()), None)
        row = dict(slot, status="missing")
        if item is not None:
            status = item.get("status")
            row["status"] = status if status in FAILURES or status == "pass" and valid(item) else "invalid"
            if manifest.get("retry_accounting") and status == "pass":
                if "prefill_retries" not in item or (row["case"] == "retry" and "interrupted_prefill_retries" not in item):
                    row["status"] = "invalid"
            if status == "pass" and row["case"] == "warm" and rows[-1]["status"] != "pass":
                row["status"] = "invalid"
            if item.get("cache_source") in ("cold", "active", "shared", "ram", "ram-active"):
                row["cache_source"] = item["cache_source"]
            if row["status"] == "pass":
                row.update(cache_ram_active=item["cache_ram_active"], cache_ram_bytes=item["cache_ram_bytes"])
            for key in (*COUNTS, *METRICS, "prefill_retries", "interrupted_prefill_retries", "cpu_timeouts"):
                value = item.get(key)
                if type(value) in (int, float) and 0 <= value < math.inf:
                    row[key] = value
            if type(item.get("samples")) is int and item["samples"] > 0:
                row["samples"] = item["samples"]
                for key in PEAKS:
                    value = item.get(key)
                    if type(value) in (int, float) and 0 < value < math.inf:
                        row[key] = value
            for key in ("output_sha256", "placement"):
                if re.fullmatch("[a-f0-9]{64}", str(item.get(key))):
                    row[key] = item[key]
        rows.append(row)
    if index:
        raise ValueError("unregistered attempt")

    for capacity in manifest["capacities"]:
        group = [r for r in rows if r["capacity"] == capacity and r["case"] != "retry"
                 and r["status"] == "pass"]
        if len({(r["placement"], r["cache_ram_active"], r["cache_ram_bytes"]) for r in group}) > 1:
            for row in group:
                row["status"] = "mixed_placement"

        for case in ("cold", "warm"):
            cohort = [r for r in group if r["case"] == case and r["status"] == "pass"]
            if len({(r["prompt"], r["cached"], r["cache_source"], r["output"], r["steps"], r["output_sha256"])
                    for r in cohort}) > 1:
                # Warm measurements depend on the matching cold workload.
                for row in group if case == "cold" else cohort:
                    row["status"] = "mixed_workload"

    with (directory / "attempts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    label = "synthetic" if manifest["synthetic"] else "single-engine"
    display = (*COUNTS[:3], *METRICS, *PEAKS, "samples")
    lines = [f"# Qwenstein ({label})", "",
             "Repetitive synthetic workload. Do not compare with historical measurements.",
             "[KLD](https://github.com/rislanov/qwenstein/tree/main/tests/quality/kld) "
             "and paired checks are unverified.",
             "Server first ID and committed decode steps are timed separately from HTTP "
             "first content and end of stream. RAM and GPU memory are system-wide, sampled every 500 ms (target).",
             "s_per_token is engine decode time divided by output tokens after the first.",
             "Decode time includes the committed stop step when present.",
             "A blank prefill_retries field means no retry count was recorded.",
             "Retry cache state is given by cached tokens (0 means cold).", ""]
    if any(r["status"] == "pass" and r["cached"] == r["prompt"] for r in rows):
        lines.extend(["A full retry hit skips prefill, so prefill_tps is n/a.", ""])
    for key in ("source", "executable_sha256", "gpu", "driver", "cpu", "ram_mib", "vram_mib"):
        value = str(manifest.get(key, "n/a"))
        if re.fullmatch(r"[a-zA-Z0-9 ()@.+,_-]{1,120}", value):
            lines.append(f"- {key} = {value}")
    lines.extend(["",
             "Repeat 0 is warmup. Retry is separate. Values are median [min, max].",
             "Missing measurements are shown as n/a.", "",
             "| Capacity | Case | Passed / planned | " + " | ".join(display) + " |",
             "|" + "---|" * (3 + len(display))])
    for capacity in manifest["capacities"]:
        for case in ("cold", "warm", "retry"):
            group = [r for r in rows if r["capacity"] == capacity and r["case"] == case and r["repeat"]]
            passed = [r for r in group if r["status"] == "pass"]
            cells = [str(capacity), case, f"{len(passed)} / {len(group)}"]
            for key in display:
                values = [r[key] for r in passed if key in r]
                cells.append(f"{median(values):.6g} [{min(values):.6g}, {max(values):.6g}]"
                             if values and len(values) == len(passed) else "n/a")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Exceptions", ""])
    issues = [f"- {r['capacity']} / {r['repeat']} / {r['case']} — {r['status']}"
              for r in rows if r["status"] != "pass"]
    if failed:
        issues.append("- Failed checks reported by operator: " + ", ".join(failed))
    if torn:
        issues.append("- Incomplete last record")
    lines.extend(issues or ["None."])
    (directory / "summary.md").write_bytes(("\n".join(lines) + "\n").encode())
    return not issues


def ram():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("free", ctypes.c_uint64),
                    ("rest", ctypes.c_uint64 * 5)]
    mem = Memory()
    mem.length = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise ctypes.WinError()
    return mem.total >> 20, (mem.total - mem.free) >> 20


def sample(stop, peaks):
    while not stop.is_set():
        start = time.monotonic()
        try:
            _, used = ram()
            gpu = quick.device()
            vram = gpu["total_mib"] - gpu["free_mib"]
        except quick.ERRORS:
            peaks["samples"] = 0
            peaks.pop("ram_mib", None)
            peaks.pop("vram_mib", None)
            return
        peaks["samples"] += 1
        peaks["ram_mib"] = max(used, peaks.get("ram_mib", 0))
        peaks["vram_mib"] = max(vram, peaks.get("vram_mib", 0))
        stop.wait(max(0, start + INTERVAL - time.monotonic()))


def log_entry(folder, label, request, deadline):
    prefix = b"qwenstein " + label + b" "
    while time.monotonic() < deadline:
        with (folder / "server.log").open("rb") as stream:
            # A launch processes one request at a time. Each timing line ends its retry window.
            retries = 0
            for line in stream:
                if line.startswith(b"prefill retry {"):
                    retries += 1
                if line.startswith(prefix) and line.endswith(b"\n"):
                    entry = json.loads(line[len(prefix):])
                    if entry.get("request_id") == request:
                        if label == b"request timing":
                            entry["prefill_retries"] = retries
                        return entry
                    retries = 0
        time.sleep(0.02)
    raise TimeoutError("missing server evidence")


def cancel(port, body, deadline):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=quick_probe._remaining(deadline))
    try:
        connection.connect()
        with quick_probe.watchdog(connection.sock, deadline):
            connection.request("POST", replay.CHAT, encode(body | dict(model=MODEL)),
                               {"Content-Type": "application/json", "X-Qwenstein-Session": "public"})
            with connection.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                    raise ValueError("expected SSE")
                for event in replay._events(response, None, deadline):
                    if any(c["delta"].get("content") for c in event["choices"]):
                        return event["id"]
        raise ValueError("no content to interrupt")
    finally:
        connection.close()


def failed_window(path, offset, row, *, interrupted=False):
    """Each server is serial. A failed HTTP response may carry no request ID."""
    with path.open("rb") as stream:
        stream.seek(offset)
        lines = [line for line in stream if line.endswith(b"\n")]
    retries = sum(line.startswith(b"prefill retry {") for line in lines)
    timeouts = sum(line.startswith(b"CPU timeout {") for line in lines)
    if retries or any(line.startswith(b"qwenstein request timing ") for line in lines):
        row["interrupted_prefill_retries" if interrupted else "prefill_retries"] = retries
    if timeouts:
        row["cpu_timeouts"] = timeouts
        if row["status"] == "failed":
            row["status"] = "cpu_timeout"


def attempt(port, launch, row, body, timeout):
    deadline = time.monotonic() + timeout
    if row["case"] == "retry":
        log = launch / "server.log"
        offset = log.stat().st_size
        try:
            request = cancel(port, body, deadline)
            interrupted = log_entry(launch, b"request timing", request, deadline)
        except quick.ERRORS as error:
            row["status"] = "timeout" if isinstance(error, TimeoutError) else "failed"
            failed_window(log, offset, row, interrupted=True)
            return
        row["interrupted_prefill_retries"] = interrupted["prefill_retries"]
        if interrupted["completed"] is not False or interrupted["generated_ids"] < 1:
            row["status"] = "cancel_unconfirmed"
            return
        row["interrupted_after"] = interrupted["generated_ids"]
        deadline = time.monotonic() + timeout
    log = launch / "server.log"
    offset = log.stat().st_size
    folder = launch / row["case"]
    folder.mkdir()
    stop = threading.Event()
    peaks = dict(samples=0)
    sampler = threading.Thread(target=sample, args=(stop, peaks), daemon=True)
    sampler.start()
    try:
        result = replay.run(port, [dict(body=body, session="public")], folder, deadline)
    finally:
        stop.set()
        sampler.join()
        row.update(peaks)
    if result["status"] != "PASS":
        row["status"] = "timeout" if result["reason"] == "deadline exceeded" else "failed"
        failed_window(log, offset, row)
        return
    wire, = result["turns"]
    timing = log_entry(launch, b"request timing", wire["request_id"], deadline)
    row.update(measure(row["case"], wire, timing))
    row["prefill_retries"] = timing["prefill_retries"]
    if row["prefill_retries"] or row.get("interrupted_prefill_retries"):
        row["status"] = "prefill_recovered"
    else:
        row["status"] = "pass" if valid(row) else "invalid"


def collect(cfg, manifest, out):
    public = out / "public"
    public.mkdir(parents=True)
    save(public / "manifest.json", manifest)
    timeout = manifest["timeout_s"]
    with (public / "attempts.jsonl").open("xb") as stream:
        def record(item):
            stream.write(encode(dict(item, manifest_sha256=digest(manifest))) + b"\n")
            stream.flush()

        slots = iter(schedule(manifest))
        for slot in slots:
            capacity = slot["capacity"]
            group = [slot, next(slots)] if slot["case"] == "cold" else [slot]
            turns = fixtures(capacity)
            launch = out / f"{capacity}-{slot['repeat']}-{slot['case']}"
            launch.mkdir()
            row = slot
            try:
                with engines.server(cfg, capacity, launch, timeout, disk_off=True) as port:
                    if not manifest["synthetic"]:
                        pins = manifest["runtime_sha256"] | {"qwenstein.exe": manifest["executable_sha256"]}
                        loaded = json.loads((launch / "launch.json").read_bytes())
                        binding.modules(cfg["argv"][0], pins, loaded["loaded_non_system_sha256"])
                    policy = log_entry(launch, b"server policy", None, time.monotonic() + timeout)
                    if policy["capacity"] != capacity or policy.get("cache_disk_bytes", 0 if manifest["synthetic"] else None) != 0:
                        raise ValueError("server context or disk cache changed")
                    for row in group:
                        if row["case"] == "warm" and slot["status"] != "pass":
                            row["status"] = "skipped"
                            break
                        slots_per_pool = policy["slots_per_pool"]
                        if (type(policy["fitted"]) is not bool or len(slots_per_pool) != 3
                                or any(type(s) is not int or s < 0 for s in slots_per_pool)):
                            raise ValueError("invalid placement")
                        cache = policy["cache_ram_bytes"]
                        active = policy["cache_ram_active"]
                        if type(cache) is not int or cache < 0 or type(active) is not bool:
                            raise ValueError("invalid RAM policy")
                        row.update(fitted=policy["fitted"], slots_per_pool=slots_per_pool,
                                   cache_ram_bytes=cache, cache_ram_active=active,
                                   placement=digest([policy["fitted"], slots_per_pool]))
                        attempt(port, launch, row, turns.get(row["case"], turns["cold"]), timeout)
                        if row is slot and len(group) == 2:
                            record(row)
                            row = group[1]
            except KeyboardInterrupt:
                row["status"] = "interrupted"
                raise
            except (*quick.ERRORS, AttributeError, ArithmeticError) as error:
                if "status" in row:
                    row["measurement_status"] = row["status"]
                    row["status"] = "teardown_failed"
                    raise
                row["status"] = "timeout" if isinstance(error, TimeoutError) else "failed"
                print(f"{launch.name}: {type(error).__name__}: {error}", file=sys.stderr)
            finally:
                for item in group[group.index(row):]:
                    item.setdefault("status", "skipped")
                    record(item)
    return report(public)


def build_hashes(exe, source):
    package = json.loads((exe.parent.parent / "package-inputs.json").read_bytes())
    if (exe.name != "qwenstein.exe" or package["source_sha"] != source
            or source.encode("ascii") not in exe.read_bytes()):
        raise ValueError("rebuild from the current clean checkout")
    names = (exe.name, *DLLS)
    hashes = {name: engines.digest(exe.parent / name) for name in names}
    if any(package["files"][name]["sha256"] != sha for name, sha in hashes.items()):
        raise ValueError("build files changed")
    return hashes.pop(exe.name), hashes


def hardware():
    if sys.platform != "win32":
        raise ValueError("the public runner requires Windows")
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        gpu = quick.device()
    except ValueError as error:
        raise ValueError("expected one GPU reported by nvidia-smi") from error
    if gpu["busy"] > 10:
        raise ValueError("GPU busy before benchmark")
    return cpu, gpu


def run(args):
    if args.directory.exists() or args.directory.resolve().is_relative_to(quick.ROOT):
        raise ValueError("choose a fresh directory outside the checkout")
    manifest = plan(CAPACITIES if args.full else [4096], args.repeats, args.timeout)
    manifest["retry_accounting"] = "per-request"
    manifest["failed_checks"] = sorted(set(args.failed_check))
    exe = args.exe.resolve(strict=True)
    paths, entries = quick.model_files(args.model_dir)
    quick.prepare(paths, entries, False)
    cpu, gpu = hardware()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=quick.ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=quick.ROOT):
        raise ValueError("use a clean checkout")
    executable, runtime = build_hashes(exe, source)
    manifest.update(source=source, executable_sha256=executable, runtime_sha256=runtime,
                    profile_sha256=engines.digest(quick.ROOT / "profiles/default.qprof"),
                    gguf_sha256=[entry["sha256"] for entry in entries],
                    tokenizer="embedded GGUF", kv="Q8_0", cpu=cpu, ram_mib=ram()[0],
                    gpu=gpu["name"], vram_mib=gpu["total_mib"], driver=gpu["driver"],
                    launch="serve SHARD1 SHARD2 PORT CAPACITY", cache_disk=False,
                    model=MODEL, quality="unverified")
    cfg = dict(argv=[str(exe), "serve", *map(str, paths), "{port}", "{capacity}"],
               sha256=manifest["executable_sha256"], cwd=str(quick.ROOT), model=MODEL)
    check_build(manifest)
    return collect(cfg, manifest, args.directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("run", "fixtures", "report"):
        sub = commands.add_parser(cmd)
        sub.add_argument("directory", type=Path)
        if cmd == "run":
            sub.add_argument("--failed-check", choices=("kld", "paired", "regression"),
                             action="append", default=[])
            sub.add_argument("--exe", type=Path, default=quick.ROOT / "target/dist/bin/qwenstein.exe")
            sub.add_argument("--model-dir", type=Path, required=True)
            sub.add_argument("--full", action="store_true")
            sub.add_argument("--repeats", type=int, default=1)
            sub.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    if args.command == "report":
        return report(args.directory)
    args.directory.mkdir(parents=True)
    for capacity in CAPACITIES:
        body = fixtures(capacity)
        (args.directory / f"{capacity}.json").write_bytes(encode(body))
        print(capacity, digest(body))
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
