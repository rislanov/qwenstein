"""Offline analysis for the registered single-card series."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strata_pairs import CASES, METRICS, Q, R, S, bench, check, engines, inputs, schedule, strata


def positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def load(root):
    path = root / "manifest.json"
    digest = engines.digest(path)
    meta = json.loads(path.read_bytes())
    attempts = root / "attempts.jsonl"
    check(json.loads((root / "verified.json").read_bytes()) ==
          dict(manifest_sha256=digest, attempts_sha256=engines.digest(attempts)), "unverified series")
    check(meta["schema"] == 1 and meta["schedule"] == list(schedule()), "unexpected schedule")
    for key, raw in inputs():
        check(meta["inputs"][key]["body"] == hashlib.sha256(raw).hexdigest(), "wrong fixture")
    builds = meta["builds"]
    for name in (R, S):
        check(builds[name]["revision"] == strata.REVISIONS[name] and
              builds[name]["shards"] == builds[Q]["shards"], "engine or model changed")
    rows = [json.loads(line) for line in attempts.read_bytes().splitlines()]
    plan = (dict(slot, case=case) for slot in schedule() for case in CASES)
    for i, (row, slot) in enumerate(zip(rows, plan, strict=True)):
        check(row["manifest_sha256"] == digest and all(row[k] == v for k, v in slot.items()),
              "out of order, duplicate or foreign attempt")
        if row["status"] != "pass":
            continue
        warm = row["case"] == "warm"
        engine = row["engine"]
        expected = meta["inputs"][f"{row['capacity']}-{row['case']}"]
        binary = builds[engine]["exe"] if engine == Q else builds[engine]["hashes"]["exe"]
        check(not warm or rows[i-1]["status"] == "pass", "missing cold prerequisite")
        check(row["same_gpu"] is True and row["released"] is True and row["modules_error"] is False
              and binary in row["modules"] and row["placement"] and positive(row["ready_s"]), "launch")
        check(row["u32le"] == expected["u32le"] and row["body"] == expected["body"]
              and row["prompt"] == expected["count"] and row["correct"] is True
              and row["reasoning_s"] is None and row["tool_s"] is None, "render or answer")
        check(all(type(row[k]) is int for k in ("prompt", "cached", "output")) and
              (1 <= row["output"] <= 16 and row["capacity"]-768 <= row["cached"] < row["prompt"]
               if warm else row["output"] == 64 and row["cached"] == 0), "usage")
        check(positive(row["visible_s"]) and row["visible_s"] <= row["wall_s"] < math.inf, "latency")
        if engine == Q:
            check(bench.valid(row), "invalid Qwenstein timing")
    return rows


def ratio_summary(ratios, noise):
    check(len(ratios) == 6 and all(positive(r) for r in ratios) and noise >= 1, "six ratios required")
    lo, hi = min(ratios), max(ratios)
    ab, ba = median(ratios[::2]), median(ratios[1::2])
    verdict = "inconclusive"
    if lo > noise and min(ab, ba) > 1:
        verdict = "B higher"
    if hi < 1/noise and max(ab, ba) < 1:
        verdict = "B lower"
    return dict(median=median(ratios), low=lo, high=hi, AB=ab, BA=ba, noise=noise-1, verdict=verdict)


def ratios(rows, metric):
    by_side = {(r["repeat"], r["side"]): r[metric] for r in rows}
    return [by_side[i, "B"]/by_side[i, "A"] for i in range(1, len(rows)//2+1)]


def stable(rows):
    fields = ("placement", "modules", "cached", "prompt", "output", "output_sha256",
              "cache_ram_bytes", "cache_ram_active", "cache_source", "compiled")
    return all(r["status"] == "pass" for r in rows) and all(
        all(r.get(k) == rows[0].get(k) for k in fields) for r in rows)


def compare(rows, other, metric):
    if other == S:
        return dict(verdict="unmatched KV and conversion")
    if rows[0]["case"] == "warm":
        return dict(verdict="unmatched stop and cache accounting")
    pairs = [r for r in rows if r["phase"] == "paired" and r["group"] == other]
    noise = 1
    for name in (Q, other):
        sample = [r for r in rows if r["engine"] == name and (r["phase"] != "paired" or r in pairs)]
        if not stable(sample) or not all(positive(r.get(metric)) for r in sample):
            return dict(verdict="incomplete or unstable")
        aa = ratios([r for r in sample if r["phase"] == "aa"], metric)
        noise = max(noise, *[max(x, 1/x) for x in aa])
    if len({r["output_sha256"] for r in pairs}) != 1:
        return dict(verdict="unmatched output")
    values = ratios(pairs, metric)
    return dict(ratio=values, **ratio_summary(values, noise))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


def report(root, out):
    rows = load(root)
    out.mkdir()
    write_csv(out / "attempts.csv", rows)
    results, samples, calibration = [], [], []
    lines = ["# Single-GPU crossover", "", "A is Qwenstein. B is the named engine. Values are medians.",
             "Time runs from the HTTP request to the first content or stream completion. Lower is better.",
             "The cold stream rate is an estimate from the first to last visible delta. Higher is better.",
             "See samples.csv for ranges and engine counters, calibration.csv for A/A, pairs.csv for order effects.",
             "", f"Passing turns including warmups and calibration: {sum(r['status']=='pass' for r in rows)}/{len(rows)}.",
             "", "| Capacity | B | Turn | Engine | Passed | Visible s | Wall s | Stream t/s | RAM MiB | VRAM MiB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cap in strata.FIXTURES:
        for case in CASES:
            group = [r for r in rows if (r["capacity"], r["case"]) == (cap, case)]
            for name in (Q, R, S):
                aa = [r for r in group if r["phase"] == "aa" and r["engine"] == name]
                for metric in METRICS:
                    record = dict(capacity=cap, case=case, engine=name, metric=metric)
                    if stable(aa) and all(positive(r.get(metric)) for r in aa):
                        values = ratios(aa, metric)
                        record.update(ratio=values, noise=max(max(x, 1/x) for x in values)-1)
                    calibration.append(record)
            for other in (R, S):
                label = dict(capacity=cap, case=case, opponent=other)
                for name in (Q, other):
                    series = [r for r in group if r["phase"] == "paired" and r["group"] == other
                              and r["engine"] == name and r["status"] == "pass"]
                    cells = [cap, other, case, name, f"{len(series)}/6"]
                    for metric in (*METRICS, "ram_mib", "vram_mib", "ready_s", "first_token_s",
                                   "prefill_tps", "decode_tps", "samples"):
                        v = [r[metric] for r in series if positive(r.get(metric)) and
                             (metric not in bench.PEAKS or positive(r.get("samples")))]
                        item = dict(label, engine=name, metric=metric, n=len(v))
                        if v:
                            item.update(median=median(v), low=min(v), high=max(v))
                        samples.append(item)
                        if metric in ("visible_s", "wall_s", "stream_tps", *bench.PEAKS):
                            cells.append(f"{median(v):.5g}" if v else "n/a")
                    cells[5], cells[6] = cells[6], cells[5]
                    lines.append("| " + " | ".join(map(str, cells)) + " |")
                for metric in METRICS:
                    results.append(dict(label, metric=metric, **compare(group, other, metric)))
    lines += ["", "## Paired B/A", "", "The interval spans all six ratios. The noise band uses both A/A series.",
              "Comparisons are descriptive. No ratio is reported for a mismatched configuration.",
              "", "| Capacity | B | Turn | Metric | Median | Interval | Noise | Result |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        detail = (f"{r['median']:.4f} | {r['low']:.4f}–{r['high']:.4f} | {r['noise']:.2%}"
                  if "median" in r else "n/a | n/a | n/a")
        lines.append(f"| {r['capacity']} | {r['opponent']} | {r['case']} | {r['metric']} | {detail} | {r['verdict']} |")
    for name, data in (("pairs", results), ("samples", samples), ("calibration", calibration)):
        write_csv(out / (name + ".csv"), data)
    (out / "summary.md").write_bytes(("\n".join(lines)+"\n").encode())


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
