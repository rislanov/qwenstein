"""Rebuild a private performance baseline from a pinned public registration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def parse(data):
    value = json.loads(data.decode("utf-8"), object_pairs_hook=paired.unique)
    canonical(value)  # Reject nonfinite constants and exponents that overflow to infinity.
    return value


def checked(path, expected):
    data = path.read_bytes()
    paired.require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
    return parse(data)


def fields(obj, *names):
    paired.require(isinstance(obj, dict) and obj.keys() == set(names), f"Expected fields {names}")


def write(draft, registration, output, pin):
    rules = checked(registration, pin)
    fields(rules, "draft_sha256", "review", "baseline_sha256")
    review = rules["review"]
    fields(review, "reason", "series")
    fields(review["series"], *paired.WORKLOADS)
    for key, metrics in paired.WORKLOADS.items():
        rule = review["series"][key]
        fields(rule, "pairs", "limits")
        fields(rule["limits"], *metrics)
    control = checked(draft, rules["draft_sha256"])
    fields(control, "reference", "units", "raw", "summary", "review")
    expected = paired.draft(control["raw"], control["reference"])
    paired.require(canonical(control) == canonical(expected), "Expected an unchanged unreviewed A/A draft")
    expected["review"] = review
    paired.review_counts(expected, set())
    data = canonical(expected)
    paired.require(hashlib.sha256(data).hexdigest() == rules["baseline_sha256"], "Full baseline hash mismatch")
    with output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True, help="externally pinned registration SHA-256")
    args = parser.parse_args()
    write(args.draft, args.registration, args.output, args.sha256)
