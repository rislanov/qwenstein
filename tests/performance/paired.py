"""Generate an A/A draft or compare AB/BA pairs against a separately reviewed baseline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

DEPTHS = (4096, 65536, 131072, 262144)
METRICS = {
    "fixed": ("decode_tps", "cold_prefill_ms"),
    "sse": ("warm_engine_ms", "warm_visible_ms", "verified_task_ms"),
    "memory": ("peak_ram_bytes", "peak_vram_bytes"),
    "quick": ("quick_ms",),
}
WORKLOADS = {f"{kind}-{depth}": metrics for kind, metrics in METRICS.items()
             for depth in DEPTHS if kind != "quick" or depth == 4096}
UNITS = {m: m.split("_")[-1] for metrics in METRICS.values() for m in metrics}
TEXT = {"driver", "cuda", "machine", "warmup", "load", "cache", "geometry", "mode", "protocol", "client", "transport"}
HASHES = {"profile_sha256", "input_sha256", "output_sha256"}
STATUS = {"verified": True, "telemetry": False, "gpu_window": False, "oom": False, "timeout": False}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def occupancy(kind, depth, mode, prompt, output):
    if kind == "fixed" and mode in ("graph-fixture", "fixed-fitted"):
        # Pinned bench fixture and long tapes deliberately retain headroom.
        expected = ("graph-fixture", 3584, 64) if depth == 4096 else ("fixed-fitted", depth-4096, 2048)
        require((mode, prompt, output) == expected, "wrong fixed occupancy")
    else:
        require(depth == prompt + output, "wrong populated context")


def validate(key, row, build, seen):
    kind, depth = key.split("-")
    memory = kind == "memory"
    fields = {"arm", "run", "setup", "build_sha256", "metrics", "errors", "internal_retries", *STATUS}
    if memory:
        fields.add("samples")
        require(type(row.get("samples")) is int and row["samples"] >= 2, f"{key}: peak sampling")
    require(set(row) == fields and row["build_sha256"] == build, f"{key}: wrong record or build")
    require(all(row[k] is v for k, v in STATUS.items()) and row["errors"] == [], f"{key}: failed run")
    retries = row["internal_retries"]
    require((type(retries) is int and retries == 0) if kind == "fixed" else retries is None,
            f"{key}: unexpected recovery counter or unobservable count reported")
    run = row["run"]
    require(isinstance(run, str) and run.strip() and run not in seen, f"{key}: invalid run ID")
    seen.add(run)
    setup = row["setup"]
    extra = {"sampler", "interval_ms"} if memory else set()
    require(set(setup) == TEXT | HASHES | {"output_tokens", "capacity", "prompt_tokens"} | extra,
            f"{key}: setup fields")
    for k in HASHES:
        digest(setup[k])
    require(all(isinstance(setup[k], str) and setup[k].strip() for k in TEXT), f"{key}: setup text")
    require(all(type(setup[k]) is int and setup[k] > 0 for k in ("capacity", "prompt_tokens", "output_tokens"))
            and setup["prompt_tokens"] <= setup["capacity"], f"{key}: invalid token counts")
    if kind == "quick":
        require(setup["capacity"] == 4096 and setup["output_tokens"] == 5952, "Quick geometry")
    else:
        require(setup["capacity"] == int(depth), f"{key}: invalid capacity")
        occupancy(kind, int(depth), setup["mode"], setup["prompt_tokens"], setup["output_tokens"])
    if memory:
        require(setup["sampler"] == "external" and number(setup["interval_ms"]), f"{key}: memory source")
    if kind == "sse":
        require(setup["transport"] == "sse", f"{key}: SSE required")
    metrics = row["metrics"]
    require(set(metrics) == set(WORKLOADS[key]) and all(number(v) for v in metrics.values()),
            f"{key}: missing or invalid measurements")
    if memory:
        require(all(type(v) is int for v in metrics.values()), f"{key}: expected bytes")


def summarize(raw, reference, seen, candidate=None, baseline=None):
    digest(reference)
    require(set(raw) == set(WORKLOADS), "incomplete or unknown workloads")
    summary = {}
    for key, metrics in WORKLOADS.items():
        pairs = raw[key]
        require(isinstance(pairs, list) and len(pairs) >= 3, f"{key}: insufficient pairs")
        setup = None if baseline is None else baseline[key]["setup"]
        values = []
        for index, pair in enumerate(pairs):
            order = ("BA" if index % 2 else "AB") if candidate else "AA"
            require(isinstance(pair, list) and [r["arm"] for r in pair] == list(order), f"{key}: pair {index}")
            for row in pair:
                validate(key, row, candidate if row["arm"] == "B" else reference, seen)
                if setup is None:
                    setup = row["setup"]
                require(row["setup"] == setup, f"{key}: setup drift")
            values.append([r["metrics"] for r in (pair[::-1] if order == "BA" else pair)])
        stats = {}
        for m in metrics:
            ratios = [b[m] / a[m] for a, b in values]
            require(all(number(r) for r in ratios), f"{key}: invalid ratios")
            stats[m] = dict(first=median(a[m] for a, _ in values), second=median(b[m] for _, b in values),
                            ratio=median(ratios), spread=max(max(r, 1/r) - 1 for r in ratios))
            if candidate:
                stats[m].update(ab=median(ratios[::2]), ba=median(ratios[1::2]))
        summary[key] = dict(pairs=len(values), setup=setup, metrics=stats)
    return summary


def draft(raw, reference):
    return dict(reference=reference, units=UNITS, raw=raw, summary=summarize(raw, reference, set()), review=None)


def review_counts(baseline, seen):
    reference = baseline["reference"]
    control = summarize(baseline["raw"], reference, seen)
    require(baseline["units"] == UNITS and baseline["summary"] == control, "changed A/A summary")
    review = baseline["review"]
    require(isinstance(review, dict) and isinstance(review.get("reason"), str) and review["reason"].strip()
            and set(review["series"]) == set(WORKLOADS), "missing review")
    for key, metrics in WORKLOADS.items():
        rule = review["series"][key]
        limits = rule["limits"]
        require(type(rule["pairs"]) is int and rule["pairs"] >= 3
                and set(limits) == set(metrics), f"{key}: invalid count or limits")
        for m in metrics:
            require(number(limits[m]) and control[key]["metrics"][m]["spread"] < limits[m] < 1,
                    f"{key}/{m}: invalid limit or excessive A/A noise")
    return {key: review["series"][key]["pairs"] for key in WORKLOADS}


def compare(baseline, raw, candidate):
    digest(candidate)
    seen = set()
    counts = review_counts(baseline, seen)
    reference, control, review = baseline["reference"], baseline["summary"], baseline["review"]
    require(set(raw) == set(WORKLOADS) and all(len(raw[k]) == n for k,n in counts.items()),
            "missing candidate workloads or incorrect counts")
    result = summarize(raw, reference, seen, candidate, control)
    failures, inconclusive = [], []
    for key, series in result.items():
        for m, stats in series["metrics"].items():
            limit = review["series"][key]["limits"][m]
            boundary = 1 - limit if m == "decode_tps" else 1 + limit
            direction = -1 if m == "decode_tps" else 1
            if direction * (stats["ratio"] - boundary) > 0:
                failures.append(f"{key}/{m}")
            elif (any(direction * (stats[order] - boundary) > 0 for order in ("ab", "ba"))
                  or abs(stats["ratio"] - boundary) < control[key]["metrics"][m]["spread"]):
                inconclusive.append(f"{key}/{m}")
    if not failures:
        require(candidate != reference, "candidate and reference manifests must differ")
    return {"pass": not failures, "failures": failures,
            "inconclusive": inconclusive, "candidate": candidate, "summary": result}


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


def reviewed(data, expected):
    require(hashlib.sha256(data).hexdigest() == expected, "wrong baseline")
    return json.loads(data, object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference")
    mode.add_argument("--candidate")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-sha256")
    args = parser.parse_args()
    raw = json.loads(args.samples.read_bytes(), object_pairs_hook=unique)
    if args.reference is not None:
        require(not args.baseline and not args.baseline_sha256, "unexpected baseline")
        result = draft(raw, args.reference)
    else:
        require(args.baseline and args.baseline_sha256, "reviewed baseline and digest required")
        data = args.baseline.read_bytes()
        result = compare(reviewed(data, args.baseline_sha256), raw, args.candidate)
        result.update(baseline_sha256=args.baseline_sha256, raw=raw, units=UNITS)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    return int(result.get("pass") is False)


if __name__ == "__main__":
    raise SystemExit(main())
