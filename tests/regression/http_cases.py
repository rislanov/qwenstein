"""Frozen G9 and cache scenarios from the reference regression."""

import ast
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from heapq import merge
import http.client
import json
import socket
from threading import Timer
from time import perf_counter

from runtime import remaining, write
from validate import hex_digest, log_value, metric, require, unique_object, verify_geometry

FIELDS = ("early", "middle", "late")


TAGS = dict(zip(FIELDS, ("Q7N-133-ALDER", "V5K-802-FIR", "D3M-069-ASH"), strict=True))


FILLER = "Inventoried archive crate. Record available for inspection. No change logged.\n"


RECEIPT = "CHECK-997-LINDEN"


CODE = ("Reply only with Python source defining adjusted_count(count, damaged, replacements). "
        "Return count minus damaged plus replacements. Do not add a code fence or explanation.")


TAG = "Larch-27"


def padded_history(encode, target):
    def past(n, pad):
        return [{"role": "user", "content": FILLER * n + " Padding:" + " item" * pad
                 + f"\nRemember that the inventory tag is {TAG}. Reply only OK."}]

    lo, hi = 0, target
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(encode(past(mid, 0), [])) <= target:
            lo = mid
        else:
            hi = mid
    remaining = target - len(encode(past(lo, 0), []))
    messages = past(lo, remaining)
    if len(encode(messages, [])) != target:
        raise ValueError("could not match the populated prefix exactly")
    return messages


def cached(row):
    return row["usage"]["prompt_tokens_details"]["cached_tokens"]


def exact(row):
    reply = deepcopy(row["reply"])
    for call in reply["message"].get("tool_calls", []):
        call.pop("id", None)
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode()


def request(messages):
    return {"model": "qwen4-local", "messages": messages, "temperature": 0, "seed": 0,
            "max_tokens": 12, "chat_template_kwargs": {"enable_thinking": False}}


def shared_history(depth, encode):
    common = [{"role": "system", "content": "Inventory reference guide. " * 330},
              {"role": "developer", "content": "Use the inventory request at the end."}]
    # The independent template ends the system/developer block immediately
    # before the next message; the production template encodes the same IDs.
    other = {"role": "user", "content": "Reply only Larch-27."}
    ids = encode(common + [other], [])
    system_end = [i for i, token in enumerate(ids) if token == 248045][-2]
    require(system_end >= 1024, "Shared system prefix is too short")
    history = padded_history(encode, 100000) if depth > 4096 else [
        {"role": "user", "content": "Reply with exactly OK."}]
    return common, history, system_end


def history(encode, length, label):
    messages = padded_history(encode, length)
    messages[0]["content"] = f"Catalog {label}.\n" + messages[0]["content"]
    return messages


def next_request(body, reply):
    messages = body["messages"] + [reply["reply"]["message"],
                                  {"role": "user", "content": "Reply with the original inventory tag only."}]
    return request(messages)


def expression(text, args):
    if len(text) > 4096:
        raise ValueError("return expression is too large")
    tree = ast.parse(text, mode="eval")
    nodes = list(ast.walk(tree))
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.UAdd, ast.USub,
               ast.Name, ast.Load, ast.Constant)
    require(len(nodes) <= 256 and all(isinstance(node, allowed)
            and (not isinstance(node, ast.Name) or node.id in args)
            and (not isinstance(node, ast.Constant) or type(node.value) is int) for node in nodes),
            "expected integer addition and subtraction using function arguments")
    return compile(tree, "<checked expression>", "eval")


def checked_function(text, expression):
    tree = ast.parse(text)
    fn, = tree.body
    args = ["count", "damaged", "replacements"]
    if not isinstance(fn, ast.FunctionDef) or fn.name != "adjusted_count" or fn.decorator_list:
        raise ValueError("wrong function declaration")
    if ([arg.arg for arg in fn.args.args] != args or fn.args.defaults or fn.args.posonlyargs or fn.args.kwonlyargs
            or fn.args.vararg or fn.args.kwarg):
        raise ValueError("wrong function signature")
    stmt, = fn.body
    if not isinstance(stmt, ast.Return):
        raise ValueError("expected a return expression")
    code = expression(ast.unparse(stmt.value), args)
    for values, want in (((8, 3, 5), 10), ((100, 100, 0), 0), ((4, 0, 9), 13), ((0, 0, 0), 0)):
        got = eval(code, {"__builtins__": {}}, dict(zip(args, values, strict=True)))
        if type(got) is not int or got != want:
            raise ValueError("function failed its test")


def strict_call(row, expected):
    reply = row.get("reply")
    if reply is None or reply["finish_reason"] != "tool_calls":
        raise ValueError("expected a complete tool call")
    calls = reply["message"].get("tool_calls", [])
    if len(calls) != 1:
        raise ValueError("expected one tool call")
    call = calls[0]
    name, field, expected_value, _ = expected

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate argument key")
        return obj

    function = call["function"]
    value = json.loads(function["arguments"], object_pairs_hook=unique)
    if (function["name"] != name or not isinstance(value, dict) or value.keys() != {field}
            or type(value[field]) is not type(expected_value) or value[field] != expected_value):
        raise ValueError("wrong tool contract")
    return reply["message"], call["id"]


def verify_registry(reply, expected):
    if reply is None or reply["finish_reason"] != "tool_calls":
        raise ValueError("missing committed registry call")
    call, = reply["message"].get("tool_calls", [])
    args = json.loads(call["function"]["arguments"], object_pairs_hook=unique)
    if call["function"]["name"] != "registry_tags" or args != expected:
        raise ValueError("registry lookup did not return all three exact tags")
    return reply["message"], call["id"]


def unique(pairs):
    output = dict(pairs)
    if len(pairs) != len(output):
        raise ValueError("duplicate registry field")
    return output


def json_hash(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def verify_g9(record, fixture, expression):
    rows = record["turns"]
    require(record["pass"] is True and len(rows) == 3, "Incomplete G9 chain")
    body = deepcopy(fixture["request"])
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}

    def verify_turn(row):
        require(row["http_status"] == 200 and row["request"] == body
                and row["usage"]["prompt_tokens"] == row["expected_prompt_ids"] > 0
                and hex_digest(row["prompt_sha256"]), "G9 turn differs from the frozen tool chain")
        metric(row, "semantic_ttft_s")

    first, second, final = rows
    verify_turn(first)
    require(first["prompt_sha256"] == fixture["sha256"], "Frozen G9 initial ID hash differed")
    assistant, first_call = verify_registry(first["reply"], TAGS)
    tool_result = FILLER * 23 + f"Registry verification passed. New receipt: {RECEIPT}."
    body["messages"].extend([assistant, {"role": "tool", "tool_call_id": first_call, "content": tool_result}])
    verify_turn(second)
    assistant, second_call = strict_call(second, ("confirm_registry", "receipt", RECEIPT, "string"))
    require(first_call != second_call, "Two G9 tool turns had one call ID")
    body["messages"].extend([assistant, {"role": "tool", "tool_call_id": second_call, "content": CODE}])
    verify_turn(final)
    require(final["reply"]["finish_reason"] == "stop" and not final["reply"]["message"].get("tool_calls"),
            "G9 final code did not terminate normally")
    checked_function(final["reply"]["message"]["content"], expression)


def _left(deadline):
    seconds = deadline - perf_counter()
    if seconds <= 0:
        raise TimeoutError("Chat request deadline exceeded")
    return seconds


def _abort(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _frames(read_line, row):
    while True:
        event = read_line()
        require(event["line"], "missing Chat DONE")
        raw = event["line"].rstrip("\r\n")
        # Preserve data-line timestamps and blank-line clocks in their
        # original order. The performance audit indexes this evidence.
        target = row.setdefault("keepalive_events", []) if raw == ": keep-alive" else row["raw_events"]
        target.append(event)
        separator = read_line()
        target.append(separator)
        require(separator["line"] in ("\n", "\r\n"), "incomplete SSE frame")
        if raw == ": keep-alive":
            continue
        require(raw.startswith("data: "), "missing SSE data prefix")
        if raw == "data: [DONE]":
            require(not read_line()["line"], "Chat data after DONE")
            return
        yield json.loads(raw[6:], object_pairs_hook=unique_object), separator["elapsed_s"]


def _add_call(calls, part):
    require(isinstance(part, dict) and type(part.get("index")) is int and part["index"] >= 0,
            "invalid tool index")
    call = calls.setdefault(part["index"], dict(function=dict(name="", arguments="")))
    for key in ("id", "type"):
        value = part.get(key)
        if value is not None:
            require(isinstance(value, str) and call.setdefault(key, value) == value, "changed tool identity")
    function = part.get("function", {})
    require(isinstance(function, dict), "invalid tool function")
    for key in ("name", "arguments"):
        value = function.get(key, "")
        require(isinstance(value, str), "invalid tool text")
        call["function"][key] += value


def _usage(value):
    require(isinstance(value, dict) and all(type(value.get(key)) is int and value[key] >= 0
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")), "missing or invalid Chat usage")
    details = value.get("prompt_tokens_details")
    require(isinstance(details, dict) and type(details.get("cached_tokens")) is int
            and 0 <= details["cached_tokens"] <= value["prompt_tokens"]
            and value["total_tokens"] == value["prompt_tokens"] + value["completion_tokens"],
            "inconsistent Chat usage")
    return value


def _answer(frames, row):
    message = dict(role="assistant", content=None)
    started = False
    finish = None
    calls = {}
    for event, elapsed in frames:
        require(isinstance(event, dict) and "error" not in event and not event.get("truncated"), "failed Chat event")
        require(row.setdefault("model", event.get("model")) == event.get("model"), "mixed Chat models")
        identity = event.get("id")
        require(isinstance(identity, str) and bool(identity)
                and row.setdefault("id", identity) == identity, "missing or mixed Chat identity")
        choices = event.get("choices")
        if choices == []:
            require(finish is not None and "usage" not in row, "misplaced Chat usage")
            row["usage"] = event.get("usage")
            continue
        require(finish is None and event.get("usage") is None and isinstance(choices, list)
                and len(choices) == 1, "misplaced Chat choice")
        choice = choices[0]
        require(isinstance(choice, dict) and type(choice.get("index")) is int and choice["index"] == 0,
                "invalid Chat choice")
        delta = choice.get("delta")
        require(isinstance(delta, dict) and "finish_reason" in choice, "invalid Chat delta")
        finish = choice["finish_reason"]
        if not started:
            require(delta == {"role": "assistant"} and finish is None, "missing assistant role")
            started = True
        elif finish is not None:
            require(not delta and finish in ("stop", "length", "tool_calls"), "invalid Chat finish")
        else:
            require(len(delta) == 1, "unknown Chat delta")
            field, = delta
            value = delta[field]
            if field == "tool_calls":
                require(isinstance(value, list) and bool(value), "missing tool fragments")
                for part in value:
                    _add_call(calls, part)
            else:
                require(field in ("content", "reasoning_content") and isinstance(value, str) and bool(value),
                        "invalid Chat text")
                message[field] = (message.get(field) or "") + value
            if field in ("content", "tool_calls"):
                row.setdefault("semantic_ttft_s", elapsed)
    require(finish is not None and "usage" in row and "semantic_ttft_s" in row
            and bool(calls) == (finish == "tool_calls"), "incomplete Chat answer")
    if calls:
        require(set(calls) == set(range(len(calls))), "incomplete tool indices")
        ordered = [calls[i] for i in range(len(calls))]
        ids = [call.get("id") for call in ordered]
        require(all(ids) and len(set(ids)) == len(ids), "missing or duplicate tool IDs")
        for call in ordered:
            fn = call["function"]
            require(call.get("type") == "function" and bool(fn["name"])
                    and isinstance(json.loads(fn["arguments"], object_pairs_hook=unique_object), dict),
                    "invalid tool call")
        message["tool_calls"] = ordered
    return dict(message=message, finish_reason=finish)


def check_reply(body, row, reply):
    usage = _usage(row["usage"])
    require(row["model"] == body["model"] == "qwen4-local"
            and body["chat_template_kwargs"]["enable_thinking"] is False
            and "reasoning_content" not in reply["message"]
            and 0 < usage["completion_tokens"] <= body["max_tokens"],
            "Chat model, thinking mode or completion budget differs from the request")


def verify_stream(row):
    body = row["request"]
    require(row["http_status"] == 200 and "error" not in row and body.get("stream") is True
            and body.get("stream_options") == {"include_usage": True}, "Invalid Chat exchange")
    wall = metric(row, "request_wall_s")
    raw, keepalive = row.get("raw_events", []), row.get("keepalive_events", [])
    for events in (raw, keepalive):
        require(isinstance(events, list) and len(events) % 2 == 0, "incomplete SSE frame")
        last = 0
        for event in events:
            line, clock = event["line"], event["elapsed_s"]
            require(isinstance(line, str) and line.endswith("\n") and "\n" not in line[:-1]
                    and len(line.encode("utf-8")) <= 1 << 20, "invalid recorded SSE line")
            require(type(clock) in (int, float) and last <= clock <= wall, "invalid SSE clock")
            last = clock

    frames = merge(zip(keepalive[::2], keepalive[1::2]), zip(raw[::2], raw[1::2]),
                   key=lambda pair: (pair[0]["elapsed_s"], pair[1]["elapsed_s"]))
    events = (event for pair in frames for event in pair)
    last = 0

    def read_line():
        nonlocal last
        event = next(events, {"line": ""})
        if event["line"]:
            require(event["elapsed_s"] >= last, "overlapping SSE clocks")
            last = event["elapsed_s"]
        return event

    replay = {"raw_events": []}
    reply = _answer(_frames(read_line, replay), replay)
    require(replay["raw_events"] == raw and replay.get("keepalive_events", []) == keepalive,
            "recorded SSE line classification differs")
    check_reply(body, replay, reply)
    for key in ("id", "model", "usage", "semantic_ttft_s", "reply"):
        value = reply if key == "reply" else replay[key]
        require(row.get(key) == value, f"Chat SSE disagrees with recorded {key}")
    # Validate the recorded types as well as their values, since Python equates bools and ints.
    check_reply(body, row, reply)
    metric(row, "semantic_ttft_s")


def exchange(port, body, key, deadline, row):
    """Return the committed Chat reply and record raw SSE clocks."""
    payload = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key is not None:
        headers["X-Qwenstein-Session"] = key
    row.setdefault("raw_events", [])
    started = perf_counter()
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=_left(deadline))) as conn:
            conn.connect()
            sock = conn.sock
            timer = Timer(_left(deadline), _abort, (sock,))
            timer.daemon = True
            timer.start()
            try:
                sock.settimeout(_left(deadline))
                conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
                sock.settimeout(_left(deadline))
                with conn.getresponse() as reply:
                    row["http_status"] = reply.status
                    require(reply.status == 200 and reply.headers.get_content_type() == "text/event-stream",
                            "expected HTTP 200 Chat SSE")

                    def read_line():
                        sock.settimeout(_left(deadline))
                        line = reply.readline((1 << 20) + 1)
                        elapsed = perf_counter() - started
                        _left(deadline)
                        require(len(line) <= 1 << 20, "oversized SSE line")
                        return {"line": line.decode("utf-8"), "elapsed_s": elapsed}

                    answer = _answer(_frames(read_line, row), row)
                    check_reply(body, row, answer)
                    _left(deadline)
                    return answer
            finally:
                timer.cancel()
    except TimeoutError as error:
        raise TimeoutError("Chat request deadline exceeded") from error
    except (OSError, ValueError, http.client.HTTPException):
        _left(deadline)
        raise
    finally:
        row["request_wall_s"] = perf_counter() - started


def streaming(runtime, port, body, exchange, key=None, timeout=260):
    body = deepcopy(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    row = {"request": body, "raw_events": []}
    try:
        row["reply"] = exchange(port, body, key, perf_counter() + remaining(runtime.deadline, timeout), row)
    except (OSError, ValueError, http.client.HTTPException) as error:
        row["error"] = f"{type(error).__name__}: {error}"
        if isinstance(error, TimeoutError):
            row["timed_out"] = True
    return row


def _require_completion(row):
    if row.get("timed_out"):
        raise TimeoutError(row["error"].partition(": ")[2])
    require(row.get("http_status") == 200 and row.get("reply") is not None,
            row.get("error") or "HTTP completion failed")


def send(runtime, port, body, exchange):
    row = streaming(runtime, port, body, exchange)
    _require_completion(row)
    return row


def g9(out, runtime, data, encode):
    body = deepcopy(data["request"])
    rows = []

    def turn(port):
        ids = encode(body["messages"], body["tools"])
        require(len(ids) + body["max_tokens"] <= 131072, "G9 history exceeded its reserved budget")
        result = streaming(runtime, port, body, exchange, "g9", timeout=720)
        result["expected_prompt_ids"] = len(ids)
        result["prompt_sha256"] = json_hash(ids)
        rows.append(result)
        _require_completion(result)
        require(result["usage"]["prompt_tokens"] == len(ids), "G9 served prompt token count differed")
        return result

    try:
        with runtime.server(out / "g9", 131072, ram="4G") as port:
            first = turn(port)
            require(data["sha256"] == first["prompt_sha256"], "Frozen G9 initial ID hash differed")
            assistant, first_call = verify_registry(first.get("reply"), TAGS)
            tool_result = FILLER * 23 + f"Registry verification passed. New receipt: {RECEIPT}."
            body["messages"].extend([assistant, {"role": "tool", "tool_call_id": first_call, "content": tool_result}])
            assistant, second_call = strict_call(turn(port), ("confirm_registry", "receipt", RECEIPT, "string"))
            require(first_call != second_call, "Two G9 tool turns had one call ID")
            body["messages"].extend([assistant, {"role": "tool", "tool_call_id": second_call, "content": CODE}])
            code = turn(port)
            require(code["reply"]["finish_reason"] == "stop" and not code["reply"]["message"].get("tool_calls"),
                    "G9 final code did not terminate normally")
            checked_function(code["reply"]["message"]["content"], expression)
    except (TypeError, KeyError, ValueError, OSError, SyntaxError) as error:
        write(out / "g9-turns.json", {"turns": rows, "pass": False, "error": f"{type(error).__name__}: {error}"})
        raise
    write(out / "g9-turns.json", {"turns": rows, "pass": True})


def cache_switch(out, runtime, exchange, encode):
    a = request(history(encode, 2048, "north"))
    b = request(history(encode, 1024, "south"))
    with runtime.server(out / "headerless-default", 4096) as port:
        default_first = send(runtime, port, a, exchange)
        default_second = send(runtime, port, next_request(a, default_first), exchange)
    policy_log = (out / "headerless-default/server.log").read_text(encoding="utf-8")
    verify_geometry(log_value(policy_log, "qwenstein server policy"), 4096, True, "slots_per_pool")
    write(out / "headerless-default-turns.json", [default_first, default_second])
    with runtime.server(out / "cache-switch", 4096, ram="4G") as port:
        first = send(runtime, port, a, exchange)
        extended = next_request(a, first)
        second = send(runtime, port, extended, exchange)
        side = send(runtime, port, b, exchange)
        back = send(runtime, port, next_request(extended, second), exchange)
    write(out / "cache-switch-turns.json", [first, second, side, back])
    require(cached(default_first) == 0 and cached(default_second) >= default_first["usage"]["total_tokens"]
            and cached(first) == cached(side) == 0 and cached(second) >= first["usage"]["total_tokens"]
            and cached(back) >= second["usage"]["total_tokens"], "Headerless reuse or session isolation differs")


def disk_restart(out, runtime, exchange, encode):
    catalog = out / "restart-cache"
    common, _, system_end = shared_history(4096, encode)
    record = request(common + history(encode, 100000, "restart"))
    new = request(common + [{"role": "user", "content": "Reply with exactly hello."}])
    with runtime.server(out / "warm-control", 131072, ram="4G") as port:
        first = send(runtime, port, record, exchange)
        follow = next_request(record, first)
        warm = send(runtime, port, follow, exchange)
        after_side = next_request(follow, warm)
        side = send(runtime, port, request(history(encode, 20000, "subagent")), exchange)
        returned = send(runtime, port, after_side, exchange)
    with runtime.server(out / "before-restart", 131072, cache=catalog) as port:
        primed = send(runtime, port, record, exchange)
    require(len(list(catalog.glob("*.qwc"))) >= 2 and not list(catalog.glob("*.tmp")),
            "Disk restart did not publish complete snapshots")
    with runtime.server(out / "after-restart", 131072, cache=catalog) as port:
        shared = send(runtime, port, new, exchange)
        resumed = send(runtime, port, follow, exchange)
    size = sum(path.stat().st_size for path in catalog.iterdir())
    require(0 < size <= 4 << 30, "Disk restart exceeded its snapshot budget")
    read_log = (out / "after-restart/server.log").read_text(encoding="utf-8")
    rows = {"cold_control": first, "primed": primed, "warm_control": warm, "shared": shared, "resumed": resumed,
            "side": side, "returned": returned}
    receipt = {"new_cached": cached(shared), "system_end": system_end,
               "restart_cached": cached(resumed), "restart_floor": primed["usage"]["total_tokens"],
               "restart_ttft_s": resumed["semantic_ttft_s"], "warm_ttft_s": warm["semantic_ttft_s"],
               "equal": exact(primed) == exact(first) and exact(resumed) == exact(warm),
               "catalog_bytes": size, "disk_sources": read_log.count('"cache_source":"disk"'),
               "return_cached": cached(returned), "return_ttft_s": returned["semantic_ttft_s"]}
    write(out / "restart-turns.json", rows)
    write(out / "disk-restart.json", receipt)
    require(receipt["equal"] and receipt["restart_cached"] >= receipt["restart_floor"]
            and receipt["new_cached"] >= receipt["system_end"] and receipt["disk_sources"] >= 2,
            "Disk restart response or reuse differs")
