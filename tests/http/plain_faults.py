"""Verify publication, retry and recovery from recorded plain response faults."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_suite import (CHAT, OK, SERVER, Runtime, Session, log_value,
                        parse, read, require,
                        verify_geometry, verify_loaded)

MARKER = "qwenstein test publication "


def verify(control, attempts, timings, receipts, site):
    seed, continuation, follow = control
    require(seed["cached"] == 0 and all(r["text"] == "OK" and r["stop"] == "stop" for r in control)
            and all(b["cached"] >= a["prompt"] + a["output"] for a, b in zip(control, control[1:])),
            "Missing committed prefix")
    require(attempts == [seed, continuation, continuation, follow], "Retry or subsequent turn drifted")
    require(site in ("checkpoint", "flush") and len(timings) == len(receipts) == 4, "Missing attempts")
    for i, (before, after) in enumerate([(0, 1), (1, 1), (1, 2), (2, 3)]):
        row = timings[i]
        require(row["completed"] is (i != 1 or site == "checkpoint") and
                receipts[i] == dict(request_id=row["request_id"], before=before, after=after, ok=i != 1),
                "Wrong publication or response outcome")


def publications(folder, deadline, audit):
    stop = min(deadline, monotonic() + 8)
    while True:
        text = (folder / "server.log").read_text(encoding="utf8")
        lines = text.splitlines() if audit else text.split("\n")[:-1]
        rows = [parse(s[len(MARKER):]) for s in lines if s.startswith(MARKER)]
        if audit or len(rows) >= 4:
            return rows
        require(monotonic() < stop, "Missing publication evidence")
        sleep(.03)


def exercise(files, shards, out, deadline, site, control, audit):
    runtime = Runtime(files, shards, out, deadline)
    runtime.env["QWENSTEIN_ENGINE_REPLAY_IDS"] = "1"
    if site:
        runtime.env["QWENSTEIN_TEST_PLAIN_FAULT"] = site
    folder = out / (site or "control")
    server = runtime.server(folder, 4096, ram="4G", strict=True, static=True)
    with (nullcontext(None) if audit else server) as port:
        verify_loaded(files, read(folder / "loaded.json"), SERVER, folder.name)
        log = folder / "server.log"
        policy = log_value(log.read_text(encoding="utf8"), "qwenstein server policy")
        verify_geometry(policy, 4096, False, "slots_per_pool")
        require(policy["cache_disk_bytes"] == 0 and policy["cache_ram_active"] is True
                and policy["strict_k2"] is True, "Wrong checkpoint policy")
        client = Session(folder, port, deadline)
        messages = [dict(role="user", content="Archive:" + " item"*1700 + "\nReply with exactly OK.")]
        results = [client.request("seed", CHAT, dict(OK, messages=messages))]
        for name in ("continuation", "follow"):
            messages += [dict(role="assistant", content="OK"), *OK["messages"]]
            body = dict(OK, messages=messages)
            if site and name == "continuation":
                results.append(client.request("failed", CHAT, body, completed=site == "checkpoint"))
            results.append(client.request(name, CHAT, body))
        if site:
            publications(folder, deadline, audit)
    timings = client.finish()
    lines = log.read_text(encoding="utf8").splitlines()
    errors = [s for s in lines if "injected plain " in s]
    if site:
        verify(control, results, timings, publications(folder, deadline, True), site)
        detail = "plain response write failed: " if site == "flush" else ""
        require(errors == [f"qwenstein {timings[1]['request_id']}: {detail}injected plain {site} failure"],
                "Fault missing or applied to another request")
    else:
        require(not errors and len(timings) == 3, "Invalid control")
    return results
