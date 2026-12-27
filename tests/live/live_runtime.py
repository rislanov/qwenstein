"""Live stream, cancellation and telemetry evidence checks."""

from contextlib import contextmanager, ExitStack
from http.client import HTTPConnection, IncompleteRead
import json
from pathlib import Path
import re
from select import select
import socket
from statistics import median
import struct
import subprocess
import sys
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests/regression"))
from http_cases import request
from runtime import remaining, terminate, write
from validate import (hex_digest, log_value, metric, read,
                      require, verify_geometry)

PORT = "QWENSTEIN_ENGINE_TELEMETRY_PORT"
FAULT = "QWENSTEIN_TEST_SSE_FAULT"
CLIENTS = ("terminal", "web")
DONE_EVENT = b"data: [DONE]\n\n"
CUT_CAPTURE_LIMIT = 1 << 20
DEPTH = 131072
SYSTEM = "This is reference material for a display verification. Keep replies concise and obey the user instructions. "
IDENTITY = ("cached_ids", "prompt_ids", "new_ids", "generated_ids", "generated_ids_sha256")
# The frozen Qwen4 tokenizer encodes the explicit Off tapes and shared system cuts.
# Off ends with </think>.
CANCELLATION_TAPES = {
    ("decode", 4_096): ("8a40cf72d687ccccf73e8561bdbebb46ec5a0111a9d20daf9f972024ee869ab2", (1_512, 1_522), 1_495),
    ("decode", 131_072): ("20fafc33b4fae093c819739fc3a5fc1a830471fd396443605fa350d716f557e6", (130_118, 130_128), 130_101),
    ("decode", 262_144): ("0de82ab0516e278e8028e8cd315a8568b8ea8b26e845ce3c9283adcdd984e319", (261_190, 261_200), 261_173),
    ("prefill", 65_536): ("984d0fc731fe1007e2184dd1240b63ed617565efad83c884b99983ab48b80a87", (1_512, 9_194), 1_495),
    ("tool", 4_096): ("90d79f0fe2f0198b92dd7b0aa824126e47872b7b7edbbcce454bcdcd91535481", (1_653, 1_659), 1_636),
    ("tool", 131_072): ("fd96dd00d7364eb9b945e2718e7b175f96ed80cb0da277317e631043f3a95410", (130_259, 130_265), 130_242),
    ("tool", 262_144): ("11b5fc6976193eaa72c5cac49fa29d9d7a4d50ed661750fc15d712d1bdda17c1", (261_331, 261_337), 261_314),
}


def identity(row):
    require(row["completed"] is True and hex_digest(row["generated_ids_sha256"])
            and row["generated_ids"] > 0 and row["cached_ids"] + row["new_ids"] == row["prompt_ids"],
            "Incomplete generation")
    return tuple(row[k] for k in IDENTITY)


def check_retry(control, canceled, retry, boundary):
    require(len({r["request_id"] for r in (control, canceled, retry)}) == 3, "Repeated request ID")
    require(identity(control) == identity(retry) and control["cached_ids"] > 0, "Retry differs from control")
    require(canceled["completed"] is False and all(canceled[k] == control[k] for k in IDENTITY[:3]),
            "Missing cancellation or wrong prefix")
    if boundary == "decode":
        require(32 <= canceled["generated_ids"] < control["generated_ids"], "Wrong decode boundary")
    require(hex_digest(canceled["generated_ids_sha256"])
            and 0 <= canceled["generated_ids"] <= control["generated_ids"], "Invalid cancellation counts")
    if boundary == "tool":
        # TOOL_CLOSE publishes the event before the end token.
        require(canceled["generated_ids"] > 0, "No generated tool IDs")
    if boundary == "done":
        require(all(canceled[k] == control[k] for k in IDENTITY[3:]), "Short write changed IDs")


def check_cancellation_binding(binding):
    scenario, depth = binding["scenario"], binding["depth"]
    layout = ("decode" if scenario == "done" else scenario, depth)
    if depth == 65_536 and scenario != "prefill":
        layout = (layout[0], 4_096)
    spec = CANCELLATION_TAPES.get(layout)
    require(spec is not None and binding.get("tape_sha256") == spec[0] and binding.get("prompt_ids") == list(spec[1]),
            "Unregistered Live cancellation tape")
    return spec[1], spec[2]


def check_cancellation_receipts(binding, records):
    (seed_ids, target_ids), cached_ids = check_cancellation_binding(binding)
    require(len(records) == 4, "Expected four cancellation requests")
    scenario = binding["scenario"]
    rows = [record["timing"] for record in records]
    identity(rows[0])
    check_retry(*rows[1:], scenario)
    expected = [(seed_ids, 0, seed_ids)] + [(target_ids, cached_ids, target_ids - cached_ids)] * 3
    require([(r["prompt_ids"], r["cached_ids"], r["new_ids"]) for r in rows] == expected,
            "Cancellation tape counts differ")
    if scenario != "tool":
        require(rows[1]["generated_ids"] == (64 if scenario == "prefill" else 384), "Short control")
    if scenario == "decode":
        wires = [record["wire"] for record in records[1:]]
        require(all(type(r.get("reasoning_ids")) is int and r["reasoning_ids"] == 0 for r in rows[1:])
                and all(type(w.get("reasoning")) is int and w["reasoning"] == 0 for w in wires),
                "Unexpected reasoning in the Off decode tape")
        require(wires[0]["done"] is True and wires[2]["done"] is True
                and all(type(w["content"]) is int and w["content"] > 0 for w in (wires[0], wires[2]))
                and type(wires[1]["content"]) is int and wires[1]["content"] == 32 and wires[1]["done"] is False,
                "Decode cancellation needs 32 content deltas")
    if scenario == "prefill":
        wire = records[2]["wire"]
        require(wire == dict(content=0, reasoning=0, calls=[], usage=None, request_id=None, done=False)
                and type(wire["content"]) is int and type(wire["reasoning"]) is int and wire["done"] is False,
                "Prefill cancellation requires a blank wire response")


def check_injected_cut(boundary, fault, record):
    wire = record["wire"]
    cut = wire.get("cut")
    require(boundary in ("tool", "done") and fault.get("attempt") == 3
            and fault.get("boundary") == boundary and type(fault.get("written")) is int
            and wire["done"] is False and isinstance(cut, dict), "Missing injected write evidence")
    outstanding = cut["outstanding"]
    encoded = [*cut["chunks"], cut["partial"]]
    require(type(outstanding) is int and outstanding > 0
            and sum(map(len, encoded)) + 2 * outstanding <= 2 * CUT_CAPTURE_LIMIT,
            "Invalid interrupted HTTP chunk size")
    *complete, partial = map(bytes.fromhex, encoded)
    require(len(partial) == fault["written"] > 0
            and b"data: [DONE]" not in b"".join(complete) + partial, "Wrong interrupted HTTP chunk")
    row = record["timing"]
    if boundary == "tool":
        request_id = row["request_id"].encode()
        tail = (b'"tool_calls":[{"id":"call_' + request_id
                + b'_0","type":"function","function":{"name":"lookup","arguments":"{')
        require(partial.startswith(b'data: {"id":"' + request_id + b'",') and partial.endswith(tail),
                "Wrong tool arguments cut")
        return

    require(outstanding == len(DONE_EVENT) and partial.endswith(b"\n\n"), "Wrong DONE marker cut")
    events = partial[:-2].split(b"\n\n")
    require(len(events) == 2 and all(event.startswith(b"data: ") for event in events),
            "Missing finish or usage before DONE cut")
    finish, totals = (json.loads(event[6:]) for event in events)
    usage = dict(prompt_tokens=row["prompt_ids"], completion_tokens=row["generated_ids"],
                 total_tokens=row["prompt_ids"] + row["generated_ids"],
                 prompt_tokens_details=dict(cached_tokens=row["cached_ids"]))
    require(finish["id"] == totals["id"] == row["request_id"]
            and finish["choices"] == [dict(index=0, delta={}, finish_reason="length")]
            and finish["usage"] is None and totals["choices"] == [] and totals["usage"] == usage,
            "Wrong finish or usage before DONE cut")


def exposure(events, hz, hardware):
    require(not any(e.get("state") == "offline" for e in events), "Dashboard lost live state")
    result = {}
    for client in CLIENTS:
        polls = [e for e in events if e["client"] == client and e.get("poll")]
        require(len(polls) >= 3, "Too few successful polls")
        duration = (polls[-1]["elapsedMs"] - polls[0]["elapsedMs"]) / 1000
        require(duration > 0, "Invalid sample duration")
        rate = (len(polls) - 1) / duration
        require(.8 * hz <= rate <= 1.1 * hz, f"Unexpected successful poll rate for {client}: {rate}")
        readings = [json.dumps(e["host"], sort_keys=True) for e in polls if e["host"]]
        if hardware:
            require(len(readings) >= 2 and all(any(e["host"].get(k) is not None for k in ("cpu", "gpu"))
                                               for e in polls if e["host"]), "Missing hardware counters")
        else:
            require(not readings, "Unexpected hardware exposure")
        result[client] = dict(polls=len(polls), seconds=duration, hz=rate,
                              host_responses=len(readings), distinct_readings=len(set(readings)))
    return result


def costs(tape):
    cold, warm = tape
    require(cold["cached_ids"] == 0 and warm["cached_ids"] >= DEPTH - 512
            and all(r["prompt_ids"] == DEPTH - 384 and r["generated_ids"] == 384 for r in tape),
            "Expected full cold and populated warm requests")
    return dict(cold_prefill_s=metric(cold, "prefill_s"), warm_ttft_s=metric(warm, "ttft_s"),
                seconds_per_step=metric(warm, "decode_s") / metric(warm, "decode_steps"),
                total_s=sum(metric(r, "request_s") for r in tape))


def compare(pairs, limits):
    require(3 <= len(pairs) <= 5, "Expected 3–5 matched pairs")
    reference = list(map(identity, pairs[0]["off"]))
    ratios = []
    for pair in pairs:
        require(reference == list(map(identity, pair["off"])) == list(map(identity, pair["on"])),
                "Output IDs or prefix drift")
        off, on = costs(pair["off"]), costs(pair["on"])
        ratios.append({key: on[key] / off[key] - 1 for key in off})
    medians = {key: median(r[key] for r in ratios) for key in ratios[0]}
    require(set(limits) == set(medians), "Missing registered limits")
    for key, delta in medians.items():
        require(delta <= metric(limits, key, maximum=1), f"Excessive {key} overhead: {delta}")
    return dict(relative_overhead=ratios, medians=medians)


def workload(boundary, depth, encode):
    system = SYSTEM * 82
    if depth >= DEPTH:
        system += " item" * (depth - 960 - len(encode([dict(role="system", content=system),
                                                       dict(role="user", content="OK")], [])))

    def body(text, limit):
        return request([dict(role="system", content=system), dict(role="user", content=text)]) | {
            "max_tokens": limit, "stream": True, "stream_options": {"include_usage": True}}

    warm = body("Reply with one word: ready.", 8)
    target = body("Enumerate the integers from 1 to 250, separated by commas.", 384)
    if boundary == "prefill":
        target = body("\n".join([f"Entry {i:04d} describes an oak shelf with seven tools." for i in range(512)]
                                + ["List the first fifty integers separated by commas."]), 64)
    elif boundary == "tool":
        target = body("Call lookup exactly once with key oak. Provide no other output.", 128)
        props = {"key": {"type": "string"}}
        tool = dict(name="lookup", description="Look up a key.",
                    parameters=dict(type="object", properties=props, required=["key"]))
        warm["tools"] = target["tools"] = [dict(type="function", function=tool)]
    elif boundary == "overhead":
        warm = body("Enumerate the integers from 4 to 253, separated by commas.", 384)
        for turn in (warm, target):
            messages = turn["messages"]
            messages[0]["content"] += " item" * (depth - 384 - len(encode(messages, [])))
            require(len(encode(messages, [])) == depth - 384, "Tape padding failed")
        require(warm["messages"][0] == target["messages"][0], "Unequal system prompts")
    return warm, target


def wait_for(deadline, probe):
    while True:
        remaining(deadline, 1)
        if result := probe():
            return result
        sleep(.05)


def lines(path):
    return path.read_text(encoding="utf8", errors="replace") if path.exists() else ""


def events(folder):
    return [json.loads(line) for line in lines(folder / "frames.jsonl").splitlines(keepends=True)
            if line.endswith("\n")]


@contextmanager
def dashboards(runtime, folder, hz, expected):
    env = runtime.env | {"LIVE_RECORD_POLLS": "1"}
    if hz != 1:
        env["QWENSTEIN_LIVE_HZ"] = str(hz)
    with ExitStack() as stack:
        def launch(name, *args):
            stdout = stack.enter_context((folder / name).open("wb"))
            stderr = stack.enter_context((folder / (name + ".err")).open("wb"))
            child = subprocess.Popen(["node", *map(str, args)], cwd=ROOT, stdout=stdout, stderr=stderr, env=env)
            stack.callback(terminate, child)
            return child

        web = launch("web.log", ROOT / "tools/live/dashboard.mjs", "web", 0, "--live")
        stop = monotonic() + remaining(runtime.deadline, 15)
        port = wait_for(stop, lambda: re.search(r"127\.0\.0\.1:(\d+)", lines(folder / "web.log")))[1]
        watch = launch("frames.jsonl", HERE / "watch.mjs", env[PORT], port, hz,
                       remaining(runtime.deadline, 86400), *expected)

        def wait(state):
            def ready():
                require(web.poll() is None and watch.poll() in (0, None), "Dashboard exited early")
                return {e["client"] for e in events(folder) if e.get("state") == state} == set(CLIENTS)
            wait_for(monotonic() + remaining(runtime.deadline, 30), ready)

        yield wait
        require(watch.wait(timeout=remaining(runtime.deadline, 30)) == 0, "Rendered state sequence mismatch")


def telemetry(port, deadline, method="GET", path="/telemetry", headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=remaining(deadline, 3))
    try:
        conn.request(method, path, headers=headers or {})
        with conn.getresponse() as response:
            if headers or method != "GET" or path != "/telemetry":
                require(response.status == 404, "Invalid telemetry request accepted")
                return
            require(response.status == 200, "Missing telemetry")
            return json.load(response)
    finally:
        conn.close()


def reset(sock):
    fmt = "HH" if sys.platform == "win32" else "ii"
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(fmt, 1, 0))


def read_cut(response, deadline):
    require(response.chunked, "Injected write requires chunked framing")
    chunks = []
    partial = bytearray()
    captured = 0
    while True:
        remaining(deadline, 1800)
        try:
            # read1 preserves the bytes returned before EOF and stops at each HTTP chunk boundary.
            fragment = response.read1(8192)
        except IncompleteRead:
            outstanding = response.chunk_left
            require(partial and type(outstanding) is int and outstanding > 0, "No interrupted HTTP chunk")
            return dict(chunks=chunks, partial=partial.hex(), outstanding=outstanding)
        require(fragment, "HTTP response completed before the injected cut")
        captured += len(fragment)
        require(captured + response.chunk_left <= CUT_CAPTURE_LIMIT, "Interrupted HTTP response too large")
        partial.extend(fragment)
        if response.chunk_left == 0:
            chunks.append(partial.hex())
            partial.clear()


def stream(port, body, deadline, boundary, wait, session):
    conn = HTTPConnection("127.0.0.1", port, timeout=remaining(deadline, 1800))
    result = dict(content=0, reasoning=0, done=False, calls=[], usage=None, request_id=None)
    injected = boundary in ("tool", "done")
    headers = {"Content-Type": "application/json", "X-Qwenstein-Session": session}
    if injected:
        headers["Connection"] = "close"
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        sock = conn.sock
        if boundary == "prefill":
            wait("prefill:3")
            require(not select([sock], [], [], 0)[0], "HTTP reply already available")
            reset(sock)
            return result
        with conn.getresponse() as response:
            require(response.status == 200, f"HTTP {response.status}")
            if injected:
                result["cut"] = read_cut(response, deadline)
                return result
            for line in response:
                remaining(deadline, 1800)
                if not line.strip():
                    continue
                if line.strip() == DONE_EVENT.strip():
                    result["done"] = True
                    break
                require(line.startswith(b"data: "), "Malformed SSE")
                chunk = json.loads(line[6:])
                require(result["request_id"] in (None, chunk["id"]), "Mixed request IDs")
                result["request_id"] = chunk["id"]
                if chunk.get("usage"):
                    result["usage"] = chunk["usage"]
                for choice in chunk["choices"]:
                    delta = choice["delta"]
                    result["calls"].extend(delta.get("tool_calls", []))
                    if delta.get("reasoning_content"):
                        result["reasoning"] += 1
                    if delta.get("content"):
                        result["content"] += 1
                        if boundary == "decode" and result["content"] == 32:
                            if wait:
                                wait("decode:3")
                            reset(sock)
                            return result
        require(result["done"] == (boundary is None), "Wrong SSE completion")
        return result
    finally:
        conn.close()


def turn(runtime, folder, port, body, number, wait=None, boundary=None, *, session="live", key=None):
    wire = stream(port, body, runtime.deadline, boundary, wait, session)
    log = folder / "server.log"
    marker = "qwenstein request timing "
    def timing():
        rows = [line for line in lines(log).splitlines(keepends=True)
                if line.startswith(marker) and line.endswith("\n")]
        require(len(rows) <= number, "Extra request")
        return json.loads(rows[-1][len(marker):]) if len(rows) == number else None
    row = wait_for(runtime.deadline, timing)
    write(folder / f"turn-{number}.json", dict(session=session, wire=wire, timing=row))
    require(str(row["request_id"]).startswith(f"chatcmpl-{read(folder / 'launch.json')['pid']}-")
            and wire["request_id"] in (None, row["request_id"]), "Request ID mismatch")
    if boundary is None:
        identity(row)
        usage = wire["usage"]
        require(wire["request_id"] and usage and usage["completion_tokens"] == row["generated_ids"]
                and usage["prompt_tokens"] == row["prompt_ids"]
                and usage["prompt_tokens_details"]["cached_tokens"] == row["cached_ids"], "Bad usage")
        if key:
            call, = wire["calls"]
            require(call["function"]["name"] == "lookup" and json.loads(call["function"]["arguments"])
                    == {"key": key}, "Incorrect tool call")
        else:
            require(not wire["calls"], "Unexpected tool call")
    if wait:
        wait(f"{'failed' if boundary else 'complete'}:{number}")
    return row


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check_frames(frames, rows):
    for number, row in enumerate(rows, 1):
        phase = "complete" if row["completed"] else "failed"
        snapshots = [e for e in frames if e.get("phase") == phase and e["request"] == number]
        require({e["client"] for e in snapshots} == set(CLIENTS), "Missing terminal snapshots")
        for event in snapshots:
            require((event["prefix"], event["prompt"], event["output"])
                    == (row["cached_ids"], row["new_ids"], row["generated_ids"]),
                    "Snapshot differs from engine counts")


def policy(folder, depth, fitted):
    row = log_value(lines(folder / "server.log"), "qwenstein server policy")
    if fitted:
        verify_geometry(row, depth, True, "slots_per_pool")
    else:
        require(row["fitted"] is False and row["capacity"] == depth, "Expected static server")
    return row


def same_tape(control, current, reference):
    source, build = current["source_sha"], current["build_sha256"]
    require(control["source_sha"] == reference and hex_digest(control["build_sha256"])
            and (source == reference) == (control["build_sha256"] == build)
            and current == dict(control, source_sha=source, build_sha256=build),
            "Unregistered Live reference or workload drift")
