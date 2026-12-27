"""Offline checks for paired tool-call panels and generation receipts."""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "tests/regression")]
from runtime import Runtime as Runtime
from score import check_schema, invalid_constant, score, unique_json
from validate import (SERVER as SERVER, require)

MODES = {"strict": ("A", 83), "compatible": ("B", 101)}


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def hash_json(value):
    return hashlib.sha256(wire(value).encode()).hexdigest()


def parse(value):
    return json.loads(value, object_pairs_hook=unique_json, parse_constant=invalid_constant)


def bind(steps, frozen):
    require(len(steps) == len(frozen) == 112, "Incomplete C1 panel")
    panel = {}
    for step, data in zip(steps, frozen, strict=True):
        key, body, ids = step["id"], step["request"], data["input_ids"]
        require(key == data["id"] and key not in panel and body["max_tokens"] == data["max_tokens"]
                and step["request_sha256"] == hash_json(body) and data["ids_sha256"] == hash_json(ids),
                f"Invalid C1 input binding: {key}")
        for entry in body["tools"]:
            check_schema(entry["function"]["parameters"])
        # Match the nonstreaming requests used by the original C1 measurement.
        plain = body | {"stream": False}
        plain.pop("stream_options", None)
        panel[key] = (step, data, plain)
    require(len({data["ids_sha256"] for _, data, _ in panel.values()}) == 112, "Repeated C1 prompt")
    return panel


def evaluate(path, panel):
    rows = [parse(line) for line in path.read_bytes().splitlines()]
    require([row["id"] for row in rows] == list(panel), "Missing, duplicate or reordered C1 steps")
    scores = {}
    for row in rows:
        key = row["id"]
        step, data, plain = panel[key]
        require(row["http_status"] == 200 and "error" not in row
                and row["prompt_sha256"] == data["ids_sha256"]
                and row["request_json"] == wire(plain) == wire(row["request"]),
                f"Failed response or wrong C1 input: {key}")
        envelope = parse(row["raw_body"])
        require("usage" in envelope and "choices" in envelope, f"Incomplete C1 response: {key}")
        usage = envelope["usage"]
        require(wire(envelope["choices"]) == wire([row["reply"]]) and wire(usage) == wire(row["usage"])
                and usage["prompt_tokens"] == len(data["input_ids"])
                and row["reply"]["finish_reason"] in ("length", "stop", "tool_calls")
                and row["reply"]["message"]["role"] == "assistant", f"Wrong C1 receipt: {key}")
        scores[key] = score(step, row)
        require(row["rubric"] == scores[key], f"C1 scorer mismatch: {key}")
    return scores


def losses(before, after):
    require(list(before) == list(after) and len(before) == 112, "Different C1 steps")
    return [k for k in before if before[k] is None and after[k] is not None]


def compare(archive, reference, candidate):
    require(archive.keys() == reference.keys() == candidate.keys() == MODES.keys(), "Missing C1 mode")
    return {mode: {"archive_to_reference": losses(archive[mode], reference[mode]),
                   "archive_to_candidate": losses(archive[mode], candidate[mode]),
                   "reference_to_candidate": losses(reference[mode], candidate[mode])}
            for mode in MODES}


def check_mode(policy, mode):
    strict = mode == "strict"
    require(policy["bare_boolean"] == ("0" if strict else "1") and policy["strict_k2"] is strict,
            "Wrong C1 server mode")


def match_capture(rows, timings, panel, panel_hash, engine="qwenstein"):
    require(len(rows) == len(timings) == len(panel) == 112
            and len({t["request_id"] for t in timings}) == 112, "Wrong number of C1 requests")
    for row, timing, (key, (step, data, _)) in zip(rows, timings, panel.items(), strict=True):
        ids = row["generated_ids"]
        require(row["id"] == key and row["engine"] == engine and row["panel_sha256"] == panel_hash
                and row["prompt_sha256"] == data["ids_sha256"] and row["request_sha256"] == step["request_sha256"]
                and row["parser_error"] is None and 0 < len(ids) <= data["max_tokens"]
                and all(type(i) is int and 0 <= i < 2**32 for i in ids), f"Wrong C1 capture: {key}")
        generated = hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()
        require(timing["completed"] is True and timing["prompt_ids"] == len(data["input_ids"])
                and timing["generated_ids"] == len(ids) and timing["generated_ids_sha256"] == generated,
                f"C1 token mismatch: {key}")


def cold_usage(timing, envelope):
    usage = envelope["usage"]
    require(envelope["id"] == timing["request_id"] and timing["cached_ids"] == 0
            and usage["prompt_tokens"] == timing["prompt_ids"]
            and usage["completion_tokens"] == timing["generated_ids"]
            and usage["total_tokens"] == timing["prompt_ids"] + timing["generated_ids"]
            and usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0,
            "C1 cold token counts or request identity differ")
