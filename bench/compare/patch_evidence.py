"""Public evidence for isolated patch trials. Never copy whole workspaces."""

import math
import statistics
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import clients
import engines
import live

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "wsl" / "bridge.py"
CLIENT = "a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544"
FILES = ("patch_evidence.py", "wsl/bridge.py", "wsl/guest.py", "wsl/rootfs.py")


def require(ok):
    if not ok:
        raise ValueError("inconsistent patch trial evidence")


def isolation():
    return dict(
        client_sha256=CLIENT, client_version="2.7.0", sources={f: engines.digest(ROOT / f) for f in FILES}
    )


def candidate(project, task):
    files = {}
    for name in live.editable(task):
        path = project / name
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 4096)
        files[name] = path.read_bytes().decode("utf8")
    return files


def file_set(files):
    return {n: clients.digest(text.encode()) for n, text in sorted(files.items())}


def release_lengths(engine, turns, log):
    """Match each completed request to the actual evaluated frontier."""
    if engine == "qwenstein":
        rows = [
            json.loads(line.split(" timing ", 1)[1])
            for line in log.splitlines()
            if line.startswith("qwenstein request timing ")
        ]
        lengths = []
        for i, (turn, row) in enumerate(zip(turns, rows, strict=True)):
            require(row["completed"] is True and row["request_id"] == turn["request_id"])
            require(row["cache_source"] == ("active" if i else "cold"))
            require(
                (row["prompt_ids"], row["cached_ids"], row["generated_ids"])
                == (turn["prompt_tokens"], turn["cached_tokens"], turn["completion_tokens"])
            )
            lengths.append(row["prompt_ids"] + row["decode_steps"])
        return lengths
    # One slot, no speculation. The last sampled token was not evaluated.
    starts = re.findall(r"id\s+0 \| task (\d+) \| new prompt, .*task.n_tokens = (\d+)", log)
    ends = re.findall(r"id\s+0 \| task (\d+) \| stop processing: n_tokens = (\d+), truncated = 0", log)
    require(log.count("selected slot by LCP similarity") == len(turns) - 1)
    require(log.count("selected slot by LRU, n_tokens = 0") == 1)
    lengths = []
    for t, (job, prompt), (done, count) in zip(turns, starts, ends, strict=True):
        require(job == done and int(prompt) == t["prompt_tokens"])
        lengths.append(int(count))
    return lengths


def validate_usage(rows, engine):
    previous = 0
    for turn in rows:
        require(set(turn) == {"prompt", "cached", "generated", "evaluated"})
        require(all(type(n) is int and n >= 0 for n in turn.values()))
        require(previous == turn["cached"] < turn["prompt"] and turn["generated"] > 0)
        require(turn["evaluated"] == turn["prompt"] + turn["generated"] - int(engine == "llama.cpp"))
        previous = turn["evaluated"]


def usage(engine, turns, path):
    # A hit equal to the previous evaluated length proves that none of
    # its prefix was evaluated again. A shorter hit alone proves nothing.
    if not turns or any(
        t.get("finish_reason") not in ("tool_calls", "stop", "length")
        or t.get("invalid")
        or t.get("unsupported")
        or t.get("error")
        or not t.get("done")
        or t.get("status") != 200
        for t in turns
    ):
        return None
    try:
        lengths = release_lengths(engine, turns, path.read_text(encoding="utf8", errors="replace"))
        rows = [
            dict(
                prompt=t["prompt_tokens"],
                cached=t["cached_tokens"],
                generated=t["completion_tokens"],
                evaluated=n,
            )
            for t, n in zip(turns, lengths, strict=True)
        ]
        validate_usage(rows, engine)
        require(all(t.get("replayed_tokens") in (None, 0) for t in turns))
        return rows
    except (KeyError, TypeError, OSError, ValueError):
        return None


def binding(files):
    digest = (
        clients.digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
        if files is not None
        else None
    )
    return dict(files_sha256=files, patch_sha256=digest)


def totals(rows):
    latencies = sorted(t for r in rows for t in r["post_tool_ttft_s"] if t is not None)
    metrics = dict(
        post_tool_observed=len(latencies),
        post_tool_total=sum(len(r["post_tool_ttft_s"]) for r in rows),
        post_tool_median_s=statistics.median(latencies) if latencies else None,
        post_tool_p95_s=latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
    )
    for key in ("generated_tokens", "cached_tokens", "uncached_tokens", "replayed_tokens", "tool_errors"):
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key + "_observed_attempts"] = len(values)
        metrics[key] = sum(values) if len(values) == len(rows) else None
    return metrics


def validate(row):
    files = row["files_sha256"]
    require(row["patch_sha256"] == binding(files)["patch_sha256"])
    if row["cause"] in ("verified", "grading"):
        require(isinstance(files, dict) and set(files) == set(live.editable(row["task"])))
    if files is not None:
        require(set(files) == set(live.editable(row["task"])))
        require(all(re.fullmatch("[0-9a-f]{64}", digest) for digest in files.values()))
    counters = row["usage"]
    if counters is None:
        require(row["replayed_tokens"] is None)
    else:
        require(isinstance(counters, list) and len(counters) == row["requests"] > 0)
        validate_usage(counters, row["engine"])
        for key in ("prompt", "cached", "generated"):
            require(sum(t[key] for t in counters) == row[key + "_tokens"])
        require(row["max_prompt_tokens"] == max(t["prompt"] for t in counters))
        require(row["replayed_tokens"] == 0)
    if None not in (row["prompt_tokens"], row["cached_tokens"]):
        require(row["prompt_tokens"] - row["cached_tokens"] == row["uncached_tokens"])


def export(folder):
    # The destination is still private pending human review.
    candidates = []
    for row in clients.jsonlines(folder / "attempts.jsonl"):
        if row["files_sha256"] is None:
            continue
        project = folder / "private" / str(row["id"]) / "scratch/project"
        files = candidate(project, row["task"])
        require(file_set(files) == row["files_sha256"])
        candidates.append(dict(id=row["id"], files=files))
    clients.dump(folder / "candidates.json", candidates)


def regrade(folder):
    records = {
        r["id"]: r for r in clients.jsonlines(folder / "attempts.jsonl") if r["files_sha256"] is not None
    }
    candidates = json.loads((folder / "candidates.json").read_bytes())
    count = 0
    for item in candidates:
        require(set(item) == {"id", "files"} and item["id"] in records)
        row = records.pop(item["id"])
        validate(row)
        files = item["files"]
        require(file_set(files) == row["files_sha256"])
        if row["cause"] not in ("verified", "grading"):
            continue
        _, _, hidden = live.fixture(row["task"], row["capacity"])
        with tempfile.TemporaryDirectory() as tmp:
            for name in live.editable(row["task"]):
                (Path(tmp) / name).write_bytes(files[name].encode())
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", hidden], cwd=tmp, capture_output=True, timeout=15
            )
            expected = (0, [b"PASS"]) if row["outcome"] == "solved" else (1, [b"FAIL"])
            require((result.returncode, result.stdout.splitlines()[-1:]) == expected)
        count += 1
    require(not records)
    return count
