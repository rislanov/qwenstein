"""Optional, unscored Strata and RustingStrata probes for the public chat fixtures."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import engines
import quick
import replay

# Source revisions used to check the CLI contracts. Binary verification is per local build.
REVISIONS = {"strata": "464a7bde8c67caf98a65a971fa8bc9856720941c",
             "rustingstrata": "6204c2edd0159ebd983fb3fbc692f23f9556945d"}
# Exact compact JSON emitted by the #26 fixtures command, prior to engine-specific rendering.
FIXTURES = {
    4096: "660ae76ea4b50ca3e20d0e098e1f9e4396e9ed99f79d2ca925750f4fa0f0be7a",
    131072: "62dd813801380bcf471e623c1f59f68e6123681b28d21cbbb521bad3d3d456b8",
    262144: "4c29b4b34252b4492ac71f22ad37bcf16eea287bbcf7895c90af541292548368",
}
ALIAS = "qwen4-local"


def tree_digest(root, pattern="*"):
    files = sorted(f for f in root.rglob(pattern) if f.is_file() and "__pycache__" not in f.parts)
    if not files and pattern != "*.dll":
        raise ValueError("empty artifact directory")
    pairs = [[f.relative_to(root).as_posix(), engines.digest(f)] for f in files]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def register(spec):
    """Reconstruct the entire recipe on every verification. The pin contains private paths."""
    kind = spec["engine"]
    if kind not in REVISIONS or spec["revision"] != REVISIONS[kind]:
        raise ValueError("unsupported engine revision")
    if type(spec["capacity"]) is not int or spec["capacity"] not in FIXTURES:
        raise ValueError("unsupported capacity")
    keys = {"exe", "fixture", "model_dir"}
    if kind == "strata":
        keys.update({"trunk", "pack", "server", "python", "tokenizer", "profile"})
    if set(spec) != keys | {"engine", "revision", "capacity"} or any(
            not Path(spec[k]).is_absolute() or "{" in spec[k] for k in keys):
        raise ValueError("unexpected config keys or non-absolute paths")
    if engines.digest(Path(spec["fixture"])) != FIXTURES[spec["capacity"]]:
        raise ValueError("wrong fixture for capacity")
    paths, entries = quick.model_files(Path(spec["model_dir"]))
    quick.prepare(paths, entries, fetch=False)
    hashes = {k: engines.digest(Path(spec[k])) for k in keys - {"model_dir", "pack", "tokenizer"}}
    hashes["dlls"] = tree_digest(Path(spec["exe"]).parent, "*.dll")
    base = dict(model=ALIAS, sha256=hashes["exe"], version=spec["revision"], collect_pids=True)
    if kind == "rustingstrata":
        argv = [spec["exe"], "serve", "--model", str(paths[0]), "--alias", ALIAS,
                "--addr", "127.0.0.1:{port}", "--gpu", "--ctx", "{capacity}", "--parallel", "1",
                "--kv", "q8", "--mtp", "0", "--temp", "0", "--no-webui"]
        # /v1/models advertises the alias while NVRTC is still compiling kernels.
        cfg = dict(base, argv=argv, ready_log=f"loaded {ALIAS}")
    else:
        for key in ("pack", "tokenizer"):
            hashes[key] = tree_digest(Path(spec[key]))
        hashes["source"] = tree_digest(Path(spec["server"]).parent.parent, "*.py")
        hashes["packages"] = tree_digest(Path(spec["python"]).parent.parent / "Lib/site-packages")
        argv = [spec["python"], "-B", spec["server"], "--engine", "strata", "--config",
                "{out}/strata.json", "--host", "127.0.0.1", "--port", "{port}", "--no-api-key",
                "--no-fit-max-tokens", "--offline", "--parallel", "1"]
        args = ["--pack", spec["pack"], "--native", spec["trunk"], "--native-dense-gguf", spec["trunk"],
                "--ple-gguf", str(paths[1]), "--expert-profile", "{out}/expert-profile.bin",
                "--expert-cache", "auto", "--prefill", "4096", "--max-context", "{capacity}",
                "--kv", "int8", "--spec", "2"]
        native = dict(exe=spec["exe"], args=args, cwd="{out}/server-home", tokenizer=spec["tokenizer"],
                      arch="qwen4exp_q4_lite", model_name=ALIAS, backend="cuda", effort="off",
                      drafting="off", mtp=False, qwen4_mtp_mode="off")
        cfg = dict(base, argv=argv, strata=native, profile=spec["profile"])
    return dict(spec=spec, cfg=cfg, hashes=hashes, shards=[e["sha256"] for e in entries])


def verify(pin):
    if register(pin["spec"]) != pin:
        raise ValueError("build, input or launch recipe changed")


def gpu_rows(pids):
    """Private GPU UUIDs for the job. Missing counters are distinct from an empty listing."""
    try:
        lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                         "--format=csv,noheader,nounits"], text=True, timeout=5)
        devices = set()
        for line in lines.splitlines():
            pid, gpu = map(str.strip, line.split(","))
            if not gpu.startswith("GPU-"):
                return None
            if int(pid) in pids:
                devices.add(gpu)
        return devices
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def turns_for(raw):
    data = json.loads(raw)
    turns = []
    for name, budget in (("cold", 64), ("warm", 16)):
        body = data[name]
        if (body["max_tokens"] != budget or body["temperature"] != 0 or body["stream"] is not True
                or body["stream_options"]["include_usage"] is not True):
            raise ValueError("unexpected generation settings")
        turns.append({"body": body})
    return turns


def summary(index, row):
    """Keep only public counters. A request-body hash cannot prove rendered token identity."""
    prompt, output, cached = (row[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens"))
    correct = (row["reasoning_ttft_s"] is None
               and row["finish_reason"] == ("stop" if index else "length")
               and row.get("content", "").split() == (["ORCHID"] if index else ["blue"] * 64))
    output_hash = hashlib.sha256(json.dumps(row["content"]).encode()).hexdigest() if "content" in row else None
    return dict(output_sha256=output_hash, case="warm" if index else "cold", prompt_tokens=prompt, completion_tokens=output,
                cached_tokens=cached, visible_s=row["ttft_s"], wall_s=row["elapsed_s"], correct=correct)


def failure(row, capacity):
    prompt, output, cached = (row[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens"))
    warm = row["case"] == "warm"
    if (output is not None and not (1 <= output <= 16 if warm else output == 64)
            or prompt is not None and not capacity - 768 <= prompt <= capacity - (output or 0)):
        return "counts"
    if cached is not None and (not capacity - 768 <= cached < (prompt or capacity) if warm else cached != 0):
        return "cache"
    if not row["correct"]:
        return "output"
    return None


def export(out, result):
    """Use #26 column names but never feed a diagnostic into its scoring path."""
    meta = {k: v for k, v in result.items() if k != "turns"}
    quick.save(out / "manifest.json", dict(meta, schema="strata-probe-1"))
    fields = ("capacity", "repeat", "case", "status", "prompt", "cached", "output", "steps",
              "prefill_tps", "decode_tps", "first_token_s", "visible_s", "s_per_token", "wall_s",
              "ram_mib", "vram_mib", "samples", "cache_source", "placement", "cache_ram_active",
              "cache_ram_bytes", "prefill_retries", "output_sha256")
    with (out / "attempts.jsonl").open("x", encoding="utf-8") as stream:
        for row in result["turns"]:
            data = dict.fromkeys(fields)
            data.update(output_sha256=row["output_sha256"], capacity=result["capacity"], repeat=1, case=row["case"], status=result["status"],
                        prompt=row["prompt_tokens"], cached=row["cached_tokens"], output=row["completion_tokens"],
                        visible_s=row["visible_s"], wall_s=row["wall_s"], correct=row["correct"])
            print(json.dumps(data), file=stream)
    with (out / "attempts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for line in (out / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
            writer.writerow(json.loads(line))


def run(pin, out, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("expected positive timeout")
    if out.resolve().is_relative_to(quick.ROOT):
        raise ValueError("keep private data outside the checkout")
    verify(pin)
    spec = pin["spec"]
    raw = Path(spec["fixture"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["hashes"]["fixture"]:
        raise ValueError("fixture changed")
    turns = turns_for(raw)
    out.mkdir()
    result = dict(engine=spec["engine"], revision=spec["revision"], capacity=spec["capacity"],
                  hashes=pin["hashes"], shards=pin["shards"], scoreable=False, status="failed",
                  gpu_count=None, gpu_released=None, rendered_ids_verified=False, kv_verified=False, turns=[])
    pids = set()
    stage = "startup"
    try:
        result["gpu"] = quick.device()
        if result["gpu"]["busy"] > 10:
            raise ValueError("GPU busy before probe")
        with engines.server(pin["cfg"], spec["capacity"], out, timeout) as port:
            launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
            result["ready_s"] = launch["ready_s"]
            result["modules_error"] = "modules_error" in launch
            pids = set(launch.get("job_pids", []))
            if spec["engine"] == "rustingstrata":
                pids.add(launch["pid"])
            stage = "stream"
            response = replay.run(port, turns, out, monotonic() + timeout, ALIAS)
            devices = gpu_rows(pids) if pids else None
            if devices is not None:
                result["gpu_count"] = len(devices)
                (out / "private-gpus.json").write_text(json.dumps(sorted(devices)), encoding="utf-8")
            result["turns"] = [summary(i, row) for i, row in enumerate(response["turns"])]
            if response["status"] != "PASS" or len(result["turns"]) != 2:
                if response.get("reason") == "deadline exceeded":
                    stage = "timeout"
                raise ValueError(response.get("reason") or "incomplete stream")
            stage = "shutdown"
        errors = [failure(row, spec["capacity"]) for row in result["turns"]]
        if any(errors):
            result["failure"] = next(error for error in errors if error)
        elif result["modules_error"] or any(None in row.values() for row in result["turns"]):
            result["status"] = "incomplete"
        else:
            result["status"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError) as error:
        result["failure"] = stage
        (out / "private-error.txt").write_text(str(error), encoding="utf-8")
    if result["gpu_count"]:
        deadline = monotonic() + 5
        while (remaining := gpu_rows(pids)) and monotonic() < deadline:
            sleep(0.2)
        if remaining is not None:
            result["gpu_released"] = not remaining
    if result["status"] == "complete" and (result["gpu_count"] != 1 or result["gpu_released"] is not True):
        result["status"] = "incomplete"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pin = commands.add_parser("pin")
    pin.add_argument("config", type=Path)
    pin.add_argument("pin", type=Path)
    probe = commands.add_parser("run")
    probe.add_argument("pin", type=Path)
    probe.add_argument("sha256")
    probe.add_argument("out", type=Path)
    probe.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.pin.resolve().is_relative_to(quick.ROOT):
        parser.error("keep private pins outside the checkout")
    if args.command == "pin":
        data = register(json.loads(args.config.read_text(encoding="utf-8-sig")))
        with args.pin.open("x", encoding="utf-8") as file:
            json.dump(data, file, indent=2, sort_keys=True)
        print(engines.digest(args.pin))
        return 0
    raw = args.pin.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        parser.error("pin SHA-256 mismatch")
    # Share the Quick probe lock for the lifetime of this launch.
    with socket.socket() as lock:
        lock.bind(("127.0.0.1", 49327))
        result = run(json.loads(raw), args.out, args.timeout)
    quick.save(args.out / "probe.json", result)
    export(args.out, result)
    print(result["status"])
    return int(result["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
