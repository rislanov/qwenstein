"""Single-device crossover on the public HTTP fixtures. Keep the run directory private."""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import binding
import engines
import public_bench as bench
import quick
import replay
import strata

Q, R, S = "qwenstein", "rustingstrata", "strata"
CASES = ("cold", "warm")
TIMEOUT = 900
METRICS = ("wall_s", "visible_s", "stream_tps")
ERRORS = (*quick.ERRORS, AttributeError, ArithmeticError, struct.error)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    for phase, count in (("warmup", 1), ("aa", 3), ("paired", 6)):
        for cap in strata.FIXTURES:
            for other in ((R, S) if phase == "paired" else (Q, R, S)):
                for pair in range(1, count + 1):
                    order = "A" if phase == "warmup" else "AB" if pair % 2 else "BA"
                    for side in order:
                        engine = Q if phase == "paired" and side == "A" else other
                        yield dict(phase=phase, capacity=cap, group=other, repeat=pair,
                                   order=order, side=side, engine=engine)


def inputs():
    for cap, expected in strata.FIXTURES.items():
        data = bench.fixtures(cap)
        check(bench.digest(data) == expected, "fixture changed")
        for case in CASES:
            yield f"{cap}-{case}", replay._encode(data[case] | dict(model=strata.ALIAS))


def device_id():
    one, = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True, timeout=10).strip().splitlines()
    check(one.startswith("GPU-"), "GPU identity unavailable")
    return one


def identity(spec):
    # Full verification at registration, before the first launch and after the last.
    cfg, builds = {}, {}
    for name in (R, S):
        pin = json.loads(Path(spec[name]).read_bytes())
        strata.verify(pin)
        check(pin["spec"]["engine"] == name and pin["spec"]["capacity"] == 4096, "wrong template")
        cfg[name] = pin["cfg"]
        builds[name] = dict(revision=strata.REVISIONS[name], hashes=pin["hashes"],
                            shards=pin["shards"])
    if spec.get("cubin"):
        cfg[R]["rusting_cubin"] = spec["cubin"]
        builds[R]["cubin"] = engines.digest(Path(spec["cubin"]))
    root = Path(spec["build"])
    exe = root / "bin/qwenstein.exe"
    info = json.loads((root / "build.json").read_bytes())
    binary, runtime = bench.build_hashes(exe, info["source_sha"])
    check(info["profile_sha256"] == engines.digest(quick.ROOT / "profiles/default.qprof"), "profile")
    paths, entries = quick.model_files(Path(spec["model_dir"]))
    quick.prepare(paths, entries, False)
    shards = [e["sha256"] for e in entries]
    check(shards == builds[R]["shards"] == builds[S]["shards"], "different weights")
    builds[Q] = dict(revision=info["source_sha"], exe=binary, runtime=runtime, shards=shards,
                     profile=info["profile_sha256"], build_sha256=engines.digest(root / "build.json"))
    cfg[Q] = dict(argv=[str(exe), "serve", *map(str, paths), "{port}", "{capacity}"],
                  sha256=binary, cwd=str(quick.ROOT), model=strata.ALIAS, collect_pids=True)
    tokens = {}
    for key, raw in inputs():
        path = Path(spec["wire"]) / key
        check(path.with_suffix(".json").read_bytes() == raw, "different wire input")
        ids = path.with_suffix("." + Q).read_bytes()
        check(ids and len(ids) % 4 == 0 and path.with_suffix("." + R).read_bytes() == ids,
              "native token sequences differ")
        tokens[key] = dict(count=len(ids)//4, u32le=hashlib.sha256(ids).hexdigest(),
                           body=hashlib.sha256(raw).hexdigest())
    cpu, gpu = bench.hardware()
    public = dict(schema=1, builds=builds, inputs=tokens, cpu=cpu, ram_mib=bench.ram()[0],
                  gpu=gpu["name"], driver=gpu["driver"], vram_mib=gpu["total_mib"],
                  interval_s=bench.INTERVAL, timeout_s=TIMEOUT, schedule=list(schedule()),
                  method="three AA pairs, six AB/BA pairs, median B/A and exact sign interval",
                  exclusions="all six required, stable placement and modules per engine, same inputs, KV, counts and answers",
                  primary="cold wall_s, secondary visible_s and stream_tps, exploratory only",
                  noise="worst symmetric AA ratio over both engines, all three pairs required",
                  decision="inconclusive unless full min-max interval outside noise and AB and BA medians agree",
                  unmatched="Strata KV groups and weight conversion, RustingStrata warm stop and cache semantics",
                  collector=engines.digest(Path(__file__)))
    for name in (Q, R, S):
        exe = Path(cfg[name].get("strata", {}).get("exe",cfg[name]["argv"][0]))
        builds[name]["libraries"] = sorted(engines.digest(p) for p in exe.parent.glob("*.dll"))
    return public, cfg, device_id()


def idle(uuid):
    for _ in range(30):
        check(device_id() == uuid, "physical GPU changed")
        if quick.device()["busy"] <= 10:
            return
        time.sleep(2)
    raise ValueError("GPU busy")


def released(pids):
    # A GPU listing alone cannot prove the non-CUDA front end exited.
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ct.c_void_p
    for pid in pids:
        handle = kernel.OpenProcess(0x100000, False, pid)
        if handle:
            try:
                if kernel.WaitForSingleObject(ct.c_void_p(handle), 0) != 0:
                    return False
            finally:
                kernel.CloseHandle(ct.c_void_p(handle))
        elif ct.get_last_error() != 87:
            return False
    return bool(pids) and strata.gpu_rows(pids) == set()


def tokenize(port, raw, timeout=90):
    deadline = time.monotonic() + timeout
    connection = http.client.HTTPConnection(engines.HOST, port, timeout=timeout)
    try:
        connection.connect()
        timer = threading.Timer(replay._remaining(deadline), replay._abort, (connection.sock,))
        timer.start()
        try:
            connection.request("POST", "/tokenize", raw, {"Content-Type": "application/json"})
            with connection.getresponse() as reply:
                check(reply.status == 200, "tokenize failed")
                tokens = json.load(reply)["tokens"]
        finally:
            timer.cancel()
            replay._remaining(deadline)
        return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    finally:
        connection.close()


def measure(row, port, folder, evidence):
    cap, case = row["capacity"], row["case"]
    body = bench.fixtures(cap)[case]
    work = folder / case
    work.mkdir()
    stop = threading.Event()
    peaks = dict(samples=0)
    sampler = threading.Thread(target=bench.sample, args=(stop, peaks))
    deadline = time.monotonic() + TIMEOUT
    sampler.start()
    try:
        response = replay.run(port, [dict(body=body, session="public")], work, deadline)
    finally:
        stop.set()
        sampler.join()
        row.update(peaks)
    if response["status"] != "PASS":
        row["status"] = "timeout" if response["reason"] == "deadline exceeded" else "stream"
        return
    wire, = response["turns"]
    result = strata.summary(case == "warm", wire)
    row.update(status=strata.failure(result, cap) or "pass", prompt=result["prompt_tokens"],
               cached=result["cached_tokens"], output=result["completion_tokens"],
               output_sha256=result["output_sha256"], correct=result["correct"],
               wall_s=result["wall_s"], visible_s=result["visible_s"],
               reasoning_s=wire["reasoning_ttft_s"], tool_s=wire["complete_tool_call_s"],
               stream_tps=wire.get("stream_tokens_per_s_estimate"), body=wire["body_sha256"])
    if wire["tool_calls"] or row["body"] != evidence["body"] or row["prompt"] != evidence["count"]:
        row["status"] = "input_or_tool"
    if row["cached"] is None or row["output"] is None:
        row["status"] = "incomplete"
    if row["engine"] == Q:
        timing = bench.log_entry(folder, b"request timing", wire["request_id"], deadline)
        row.update(bench.measure(case, wire, timing), prefill_retries=timing["prefill_retries"])
        if timing["prefill_retries"] or not bench.valid(row):
            row["status"] = "invalid_timing"
    else:
        for line in (work / "http-01.sse").read_bytes().splitlines():
            if not line.startswith(b"data: {"):
                continue
            timing = json.loads(line[6:]).get("timings") or {}
            for key, target in (("prompt_per_second", "prefill_tps"), ("predicted_per_second", "decode_tps"),
                                ("draft_n", "drafts"), ("draft_n_accepted", "accepted")):
                value = timing.get(key)
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    row[target] = value
    row["u32le"] = (tokenize(port, (work / "http-01.request.json").read_bytes())
                    if row["engine"] == S else evidence["u32le"])
    if row["u32le"] != evidence["u32le"]:
        row["status"] = "tokenization"


def observe(slot, cfg, folder, identity, uuid):
    folder.mkdir()
    cap, engine = slot["capacity"], slot["engine"]
    rows = [dict(slot, case=case, status="skipped") for case in CASES]
    pids, meta = set(), {}
    stage = "startup"
    row = rows[0]
    try:
        idle(uuid)
        with engines.server(cfg, cap, folder, TIMEOUT, disk_off=True) as port:
            launch = json.loads((folder / "launch.json").read_bytes())
            pids.update(launch.get("job_pids", []))
            pids.add(launch["pid"])
            modules = launch.get("loaded_non_system_sha256", {})
            meta.update(ready_s=launch["ready_s"], modules_error="modules_error" in launch,
                        modules=sorted(modules.values()))
            check(not meta["modules_error"] and cfg["sha256"] in modules.values(), "module inventory unavailable")
            if engine == Q:
                b = identity["builds"][Q]
                binding.modules(cfg["argv"][0], b["runtime"] | {"qwenstein.exe": b["exe"]}, modules)
                policy = bench.log_entry(folder, b"server policy", None, time.monotonic()+10)
                check(policy["capacity"] == cap and policy["cache_disk_bytes"] == 0, "policy")
                for r in rows:
                    r.update({k: policy[k] for k in ("fitted", "cache_ram_active", "cache_ram_bytes", "slots_per_pool")})
                    r["placement"] = bench.digest([r["fitted"], r["slots_per_pool"]])
            for row in rows:
                stage = "request"
                measure(row, port, folder, identity["inputs"][f"{cap}-{row['case']}"])
                if row["status"] != "pass":
                    break
            stage = "placement"
            meta["same_gpu"] = strata.gpu_rows(pids) == {uuid}
            log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
            if engine == R:
                match = re.search(r"plus (\d+) of 10240 experts on the GPU", log)
                check(match and f"settings: ctx {cap}, kv q8," in log and "mtp 0 (flag)" in log, "placement")
                meta["placement"] = int(match[1])
                meta["compiled"] = "compiling CUDA kernels" in log
            if engine == S:
                check("watching GPU 0" in log and f"context {cap} tokens" in log, "placement")
                meta["placement"] = "GPU 0, expert slots unknown"
            stage = "shutdown"
    except ERRORS as exc:
        row["status"] = "timeout" if isinstance(exc, TimeoutError) else stage
        (folder / "private-error.txt").write_text(str(exc), encoding="utf8")
    finally:
        if (folder / "launch.json").exists():
            launch = json.loads((folder / "launch.json").read_bytes())
            if "pid" in launch:
                pids.add(launch["pid"])
        for _ in range(25):
            if released(pids):
                break
            time.sleep(.2)
        meta["released"] = released(pids)
        for r in rows:
            r.update(meta)
            if r["status"] == "pass" and not (meta["released"] and meta.get("same_gpu")):
                r["status"] = "gpu_unverified"
    return rows


def run_series(root, spec, digest):
    public = root / "public"
    path = public / "manifest.json"
    check(engines.digest(path) == digest, "registration changed")
    expected = json.loads(path.read_bytes())
    hardware = (root / "device").read_text().strip()
    actual, configs, uuid = identity(spec)
    check(hardware == uuid and actual == expected, "registration mismatch")
    for engine, cfg in configs.items():
        files = list(cfg["argv"][2:4]) if engine == Q else [str(p) for p in quick.model_files(Path(spec["model_dir"]))[0]]
        if engine == S:
            files.extend([cfg["profile"], cfg["strata"]["tokenizer"], cfg["argv"][2],
                          cfg["strata"]["args"][1], cfg["strata"]["args"][3]])
        cfg["required"] = files
        cfg["registration"] = engines.inventory(cfg)
        check(cfg["registration"]["available"], "inventory unavailable")
    attempts = public / "attempts.jsonl"
    with attempts.open("xb") as stream:
        for i, slot in enumerate(expected["schedule"]):
            print(i, slot, flush=True)
            rows = observe(slot, configs[slot["engine"]], root / str(i), expected, uuid)
            for r in rows:
                stream.write(bench.encode(dict(r, manifest_sha256=digest)) + b"\n")
            stream.flush()
            print([r["status"] for r in rows], flush=True)
            check(rows[0]["released"], "unverified shutdown")
            if slot["phase"] == "warmup":
                check(all(r["status"] == "pass" for r in rows), "failed warmup")
    idle(uuid)
    final, _, after = identity(spec)
    check(after == uuid and final == expected, "end-of-series identity mismatch")
    bench.save(public / "verified.json", dict(manifest_sha256=digest, attempts_sha256=engines.digest(attempts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("wire", "register", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    root = args.root.resolve()
    check(not root.is_relative_to(quick.ROOT), "private output must be outside the repository")
    if args.action == "wire":
        root.mkdir()
        for key, raw in inputs():
            (root / (key + ".json")).write_bytes(raw)
        return
    spec = json.loads(args.config.read_text(encoding="utf-8-sig"))
    with socket.socket() as lock:
        lock.bind((engines.HOST, 49327))
        if args.action == "register":
            manifest, _, uuid = identity(spec)
            root.mkdir()
            (root / "device").write_text(uuid)
            (root / "public").mkdir()
            path = root / "public/manifest.json"
            bench.save(path, manifest)
            print(engines.digest(path))
        else:
            run_series(root, spec, args.sha256)


if __name__ == "__main__":
    main()
