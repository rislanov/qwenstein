"""Private four-row #19 report. Supply one A/A directory and critical analysis
per depth. Example: profile_report.py --case AA128 TRACE128.json --case AA256 TRACE256.json

Coverage is the sum of selected kernel durations divided by all non-wait
kernel durations, not wall time. These are candidates for stand-alone
reproduction with isolated buffers only. Never replay the live graph.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

from profile_series import baseline, check, require

TARGET = re.compile(r"\b(?:indexed|pack_routed_q8k|make_tiles|activate_experts|compact_bank|"
                    r"scatter_bank|fused_scores|k_gdn_chunk_scan|k_gdn_finish|k_gdn_pack|k_argmax)\b")
EXPERIMENTS = {
    "63_low_half": "#63 share integer dots, retain both corrections",
    "64_setup_half": "#64 isolate indexed setup at fixed bank order",
    "17_extra_submits_free": "#17 coalesce within registrations at fixed bytes",
    "60_E_restore_removed": "#60 replay E with occupied-slot validation",
    "65_pair_repeat_free": "#65 test one compatible pair with D workspace",
    "47_wait_half_mapped_plus25": "#47 replay a capped placement with mapped-read costs",
}
PARTS = ("compute", "copy_without_compute", "wait_only", "gap")


def shortlist(symbols):
    total = sum(symbols.values())
    chosen = {}
    for name, ns in symbols.most_common():
        if sum(chosen.values()) * 5 >= total * 4:
            break
        if TARGET.search(name) and not re.search("wait|ring|mapped|doorbell|job", name, re.I):
            chosen[name] = ns
    coverage = sum(chosen.values()) / total if total else 0
    return dict(candidate_ns=chosen, compute_ns=total, uncovered_ns=total-sum(chosen.values()),
                coverage=coverage, target_met=coverage >= .8,
                counters="unavailable until isolated NCU measurements")


def series(samples):
    require(len(samples) >= 10 and not len(samples) % 2 and
            all(math.isfinite(s) and s > 0 for s in samples), "invalid A/A times")
    noise = [abs(x-y) / ((x+y)/2) for x, y in zip(samples[::2], samples[1::2])]
    return dict(seconds=median(samples), pairs=len(noise), median_pair_delta=median(noise),
                max_pair_delta=max(noise))


def summarize(wins):
    parts = {k: sum(w[k] for w in wins) for k in PARTS}
    span = sum(w["span"] for w in wins)
    require(span and sum(parts.values()) == span, "bad time partition")
    symbols, estimates = Counter(), Counter()
    covered = 0
    for w in wins:
        symbols.update(w["kernel_ns"])
        model = w["model"]
        if model["eligible"]:
            require(model["baseline_ns"] == w["span"], "inconsistent model span")
            covered += w["span"]
            estimates.update(model["savings_ns"])
    return dict(span_ns=span, partition_ns=parts, largest_observed=max(parts, key=parts.get),
                missing_submissions=sum(w["missing"] for w in wins),
                model_covered_ns=covered, modeled_trace_savings_ns=estimates,
                standalone_ncu=shortlist(symbols))


def hardware(row):
    # Compare driver and device, not dynamic clock readings.
    device, = row["gpu"].splitlines()
    name, driver, _, _, limit = device.split(",")
    return name, driver, limit


def case(folder, analysis):
    meta, rec = analysis["identity"], analysis["receipt"]
    cap = meta["capacity"]
    plan = json.loads((folder / "plan.json").read_bytes())
    require(plan["mode"] == "aa" and not analysis["demand"] and not analysis["active"],
            "use only stock runs and A/A controls")
    controls = baseline(folder, meta)
    device = hardware(analysis)
    for line in (folder / "runs.jsonl").read_bytes().splitlines():
        run = json.loads(line)
        require(not run["active"] and hardware(run) == device, "hardware or activation mismatch")
    check(controls[0], rec)
    n = cap - 4096
    require(cap in (131072, 262144) and meta["steps"] == 2048 and not rec["greedy"]
            and all((r["capacity"], r["rows"], r["steps"], r["suffix"]) ==
                    (cap, n, 2048, meta["suffix"]) for r in [rec, *controls]), "wrong workload")
    windows = analysis["windows"]
    cold = [w for w in windows if w["kind"] in ("batch", "step") and w["position"] < n]
    pos = 0
    for w in cold:
        require(w["position"] == pos and w["rows"] > 0, "cold range gap")
        pos += w["rows"] if w["kind"] == "batch" else 1
    require(pos == n, "missing cold tail")
    steps = [w for w in windows if w["kind"] == "step" and n <= w["position"] < n+2048]
    require([w["position"] for w in steps] == list(range(n, n+2048)), "wrong decode positions")
    result = []
    for phase, count, wins in [("prefill", n, cold), ("decode", 2048, steps)]:
        key = phase + "_s"
        timing = series([r[key] for r in controls])
        traced = rec[key]
        ratio = traced / timing["seconds"]
        require(math.isclose(ratio, analysis["time_ratios"][key]), "trace/control mismatch")
        data = summarize(wins)
        remaining = traced*1e9 - data["span_ns"]
        require(remaining >= 0, "overlapping or mismatched windows")
        savings = data["modeled_trace_savings_ns"]
        candidates = [k for k in EXPERIMENTS if k.startswith("47_") == (phase == "decode")]
        threshold = max(abs(ratio-1), timing["max_pair_delta"])
        passing = []
        if data["model_covered_ns"] == data["span_ns"]:
            passing = [EXPERIMENTS[k] for k in candidates if savings[k] > threshold * traced * 1e9]
        row = dict(capacity=cap, phase=phase, baseline=timing, tokens_s=count/timing["seconds"],
                   trace_ratio=ratio, outside_windows_ns=round(remaining), **data,
                   limiting_resource="unconfirmed", screen_fraction=threshold, experiments_to_validate=passing)
        if phase == "decode":
            row["prefixes"] = {}
            for j, stop in enumerate((32, 128, 512, 2048)):
                start = 512 if j == 3 else 0
                require(all(r["windows"][j][0] == stop for r in controls), "wrong prefix")
                row["prefixes"][f"{start+1}-{stop}"] = dict(
                    traced=summarize(steps[start:stop]),
                    seconds=median(r["windows"][j][1] - (r["windows"][2][1] if start else 0)
                                   for r in controls),
                    misses=rec["windows"][j][2] - (rec["windows"][2][2] if start else 0))
        else:
            row["chunks"] = {label: summarize([cold[i]]) for label, i in
                             [("first", 0), ("middle", len(cold)//2), ("last", -1)]}
            if meta["suffix"]:
                row["separate_warm"] = dict(rows=meta["suffix"], trace_ratio=analysis["time_ratios"]["warm_s"],
                                            **series([r["warm_s"] for r in controls]))
        result.append(row)
    pin = [meta[k] for k in ("source", "model", "profile", "build", "toolchain", "suffix")]
    return [*pin, device, analysis["nsys"]], result


def report(cases):
    (a, first), (b, second) = sorted((case(*x) for x in cases), key=lambda pair: pair[1][0]["capacity"])
    require(a == b and first[0]["capacity"] != second[0]["capacity"], "incompatible depths")
    return dict(rows=first + second, validated=False, notes=[
        "Median and worst absolute relative A/A deltas describe noise, not confidence bounds.",
        "Largest observed interval class is not a diagnosis. Adaptation and host gaps may fall outside windows.",
        "Savings are independent trace sensitivities. Never add or extrapolate to the baseline.",
        "Candidates must clear noise and tracing drift. Scenario sizes are not comparable. Validate on held-out traces and then paired unprofiled runs.",
        "NCU coverage is potential only. Check independent buffers and state before isolated reproduction.",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs=2, type=Path, required=True)
    print(json.dumps(report([(d, json.loads(f.read_bytes())) for d, f in parser.parse_args().case]),
                     allow_nan=False, indent=2))
