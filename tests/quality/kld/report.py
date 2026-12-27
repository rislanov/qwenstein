"""Summarize C.3 positional comparisons from ref_capture or the executor."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, median


def metrics(rows):
    scores = sorted(row["kld"] for row in rows)

    def percentile(q):
        return scores[max(0, math.ceil(q * len(scores)) - 1)]

    result = {
        "count": len(scores), "mean": fmean(scores), "median": median(scores),
        "p99": percentile(0.99), "p999": percentile(0.999),
        "top1": fmean(row["top1"] for row in rows),
        "top5": fmean(row["top5"] for row in rows),
    }
    if "margin" in rows[0]:
        result["conf"] = {}
        for tau in (1, 2, 4):
            confident = [row["top1"] for row in rows if row["margin"] >= tau]
            result["conf"][str(tau)] = {
                "count": len(confident), "top1": fmean(confident) if confident else None,
            }
    return result


def summarize(rows, corpus):
    sets, buckets = defaultdict(list), defaultdict(list)
    seen = set()
    with_margins = any("margin" in row for row in rows)
    for row in rows:
        key = row["set"], row["sequence"], row["pos"]
        pos = row["pos"]
        if key in seen or not 0 <= pos < 4096 or not math.isfinite(row["kld"]) or row["kld"] < 0:
            raise ValueError(f"invalid positional comparison at {key}")
        if row["top1"] not in (0, 1) or not 0 <= row["top5"] <= 1:
            raise ValueError(f"invalid ranking agreement at {key}")
        if with_margins and ("margin" not in row or not math.isfinite(row["margin"]) or row["margin"] < 0):
            raise ValueError(f"invalid reference margin at {key}")
        seen.add(key)
        sets[row["set"]].append(row)
        bucket = "0-1K" if pos < 1024 else "1-2K" if pos < 2048 else "2-4K"
        buckets[bucket].append(row)
    if not rows:
        raise ValueError("no scored positions")
    expected = {(name, seq, pos)
                for name, sequences in corpus["sets"].items()
                for seq, tokens in enumerate(sequences)
                for pos in range(corpus["score_from"], len(tokens))}
    if seen != expected:
        raise ValueError(f"coverage mismatch: {len(expected - seen)} missing, {len(seen - expected)} unexpected")
    return {
        **metrics(rows),
        "sets": {name: metrics(group) for name, group in sorted(sets.items())},
        "buckets": {name: metrics(group) for name, group in sorted(buckets.items())},
        "worst": sorted(rows, key=lambda row: (-row["kld"], row["set"], row["sequence"], row["pos"]))[:50],
    }


def attach_margins(rows, margins):
    def key(row):
        return row["set"], row["sequence"], row["pos"]

    by_position = {}
    for row in margins:
        position = key(row)
        if position in by_position:
            raise ValueError(f"duplicate reference margin at {position}")
        by_position[position] = row["margin"]
    if set(by_position) != {key(row) for row in rows}:
        raise ValueError("reference margins and comparisons cover different positions")
    for row in rows:
        margin = by_position[key(row)]
        if "margin" in row:
            observed = row["margin"]
            if not math.isfinite(observed) or observed < 0 or abs(observed - margin) > 1e-3:
                raise ValueError(f"reference margin disagrees at {key(row)}")
        row["margin"] = margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--margins", type=Path)
    parser.add_argument("--out", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    with args.positions.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if args.margins:
        with args.margins.open(encoding="utf-8") as f:
            attach_margins(rows, map(json.loads, f))
    report = summarize(rows, corpus)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
