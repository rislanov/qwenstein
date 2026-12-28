"""Replay frozen streamed chat turns on loopback. PASS means protocol completion only."""
from hashlib import sha256
import http.client
import json
from pathlib import Path
import socket
from threading import Timer
from time import monotonic, perf_counter

CHAT = "/v1/chat/completions"


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _nonfinite(value):
    raise ValueError(f"invalid JSON constant {value}")


def _validate(turns):
    if not isinstance(turns, list) or not turns:
        raise ValueError("expected nonempty turns")
    for i, turn in enumerate(turns, 1):
        body = turn.get("body") if isinstance(turn, dict) else None
        if (not isinstance(body, dict) or turn.get("endpoint", CHAT) != CHAT
                or body.get("stream") is not True or body.get("n", 1) != 1
                or not isinstance(body.get("messages"), list) or not body["messages"]
                or not all(isinstance(m, dict) and m.get("role") for m in body["messages"])):
            raise ValueError(f"turn {i}: expected single-choice streamed chat")
        if "session" in turn:
            value = turn["session"]
            if not isinstance(value, str) or not value or not value.isascii() or not value.isprintable():
                raise ValueError(f"turn {i}: invalid session header")
        _encode(body)
    return turns


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return _validate(data.get("turns") if isinstance(data, dict) else None)


def _remaining(deadline):
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("replay deadline")
    return left


def _abort(sock):
    # A socket read timeout alone restarts on every byte, including HTTP headers.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _events(reply, wire, deadline):
    fields = []
    for line in reply:
        if wire is not None:
            wire.write(line)
        _remaining(deadline)
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            fields.append(line[5:].lstrip(b" "))
        elif not line and fields:
            data = b"\n".join(fields)
            fields.clear()
            if data.strip() == b"[DONE]":
                return
            yield json.loads(data.decode(), parse_constant=_nonfinite)
    raise ValueError("missing [DONE]")


def _tools(calls):
    result = []
    for call in calls:
        fn = call["function"]
        args = json.loads(fn["arguments"], parse_constant=_nonfinite)
        if call.get("type", "function") != "function" or not isinstance(args, dict):
            raise ValueError("invalid function call")
        result.append((fn["name"], args))
    return result


def _matches(messages, following, text, calls):
    i = len(messages)
    if len(following) > i and following[:i] == messages and following[i].get("role") == "assistant":
        msg = following[i]
        try:
            return (msg.get("content") or "", _tools(msg.get("tool_calls") or [])) == (text, calls)
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
    return None


def _consume(events, row, body, following, start):
    text, calls, usage = [], {}, {}
    for event in events:
        elapsed = perf_counter() - start
        if "error" in event or event.get("truncated"):
            raise ValueError("server error or truncated input")
        if event.get("id"):
            if row.setdefault("request_id", event["id"]) != event["id"]:
                raise ValueError("response request ID changed")
        if event.get("usage"):
            usage.update(event["usage"])
        choices = event.get("choices", [])
        if choices == []:
            continue
        if len(choices) != 1 or choices[0].get("index", 0) != 0 or row["finish_reason"] is not None:
            raise ValueError("unexpected choice or data after finish")
        choice = choices[0]
        delta = choice.get("delta") or {}
        if delta.get("reasoning_content") or delta.get("reasoning"):
            if row["reasoning_ttft_s"] is None:
                row["reasoning_ttft_s"] = elapsed
            row["reasoning_last_s"] = elapsed
        if delta.get("content"):
            text.append(delta["content"])
        for fragment in delta.get("tool_calls") or []:
            index = fragment["index"]
            if type(index) is not int or index < 0:
                raise ValueError("invalid call index")
            call = calls.setdefault(index, {"function": {"name": "", "arguments": ""}})
            for key in ("id", "type"):
                if fragment.get(key) is not None and call.setdefault(key, fragment[key]) != fragment[key]:
                    raise ValueError("tool identity changed")
            for key in ("name", "arguments"):
                part = (fragment.get("function") or {}).get(key)
                if part is not None:
                    call["function"][key] += part
        if delta.get("content") or delta.get("tool_calls"):
            last_output = elapsed
        if (text or calls) and row["ttft_s"] is None:
            row["ttft_s"] = elapsed
        row["finish_reason"] = choice.get("finish_reason")
        if row["finish_reason"] == "tool_calls":
            row["complete_tool_call_s"] = elapsed

    row["elapsed_s"] = perf_counter() - start  # End at [DONE], before matching long histories.
    finish = row["finish_reason"]
    if (finish not in ("stop", "length", "tool_calls") or not (text or calls)
            or bool(calls) != (finish == "tool_calls")):
        raise ValueError("missing output or invalid finish")
    ordered = [calls[i] for i in range(len(calls))]
    tools = _tools(ordered)
    ids = [c["id"] for c in ordered]
    names = {tool["function"]["name"] for tool in body.get("tools") or [] if tool.get("type") == "function"}
    if (not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != len(ids)
            or any(name not in names for name, _ in tools)):
        raise ValueError("invalid tool ID or undeclared function")
    content = "".join(text)
    row.update(content=content, tool_calls=ordered,
               output_sha256=sha256(_encode([content, ordered])).hexdigest(),
               next_assistant_match=_matches(body["messages"], following, content, tools))
    counts = dict(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                  cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    details = usage.get("prompt_tokens_details") or {}
    if "replayed_tokens" in details:
        counts["replayed_tokens"] = details["replayed_tokens"]
    if any(type(n) is not int or n < 0 for n in counts.values() if n is not None):
        raise ValueError("invalid usage")
    row.update(counts)
    # Network-visible stream estimate only. Single-burst outputs have no measurable interval.
    count = row["completion_tokens"]
    if count and count > 1 and row["reasoning_ttft_s"] is None and last_output > row["ttft_s"]:
        row["stream_tokens_per_s_estimate"] = (count-1)/(last_output-row["ttft_s"])


def _stream(port, turn, raw, wire, row, following, deadline):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if "session" in turn:
        headers["X-Qwenstein-Session"] = turn["session"]
    row["started_monotonic_s"] = monotonic()
    start = perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=_remaining(deadline))
    try:
        conn.connect()
        timer = Timer(_remaining(deadline), _abort, (conn.sock,))
        timer.start()
        try:
            conn.request("POST", CHAT, raw, headers)
            with conn.getresponse() as reply:
                row["http_status"] = reply.status
                if reply.status != 200 or reply.headers.get_content_type() != "text/event-stream":
                    wire.write(reply.read(65536))
                    raise ValueError(f"expected HTTP 200 SSE, got {reply.status}")
                _consume(_events(reply, wire, deadline), row, turn["body"], following, start)
                _remaining(deadline)
        finally:
            timer.cancel()
    finally:
        conn.close()
        if row["elapsed_s"] is None:
            row["elapsed_s"] = perf_counter() - start
    if row["completion_tokens"] is not None and row["elapsed_s"] > 0:
        row["completion_tokens_per_wall_s"] = row["completion_tokens"] / row["elapsed_s"]


def run(port: int, turns: list[dict], out: Path, deadline: float, model: str = "qwen4-local") -> dict:
    rows = []
    status = "INVALID"
    try:
        _validate(turns)
        for i, turn in enumerate(turns, 1):
            status = "INVALID"
            body = turn["body"]
            raw = _encode(body | {"model": model})
            inputs = _encode({k: v for k, v in body.items() if k != "model"})
            row = dict(input_sha256=sha256(inputs).hexdigest(), body_sha256=sha256(raw).hexdigest(),
                       post_tool=body["messages"][-1]["role"] == "tool", output_sha256=None,
                       ttft_s=None, reasoning_ttft_s=None, reasoning_last_s=None, complete_tool_call_s=None,
                       elapsed_s=None, prompt_tokens=None, completion_tokens=None, cached_tokens=None,
                       completion_tokens_per_wall_s=None, finish_reason=None, next_assistant_match=None)
            rows.append(row)
            following = turns[i]["body"]["messages"] if i < len(turns) else []
            (out / f"http-{i:02d}.request.json").write_bytes(raw)
            with (out / f"http-{i:02d}.sse").open("wb") as wire:
                status = "FAIL"
                _stream(port, turn, raw, wire, row, following, deadline)
                status = "INVALID"
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        reason = "deadline exceeded" if monotonic() >= deadline else f"{type(exc).__name__}: {exc}"
        return dict(status=status, reason=reason, turns=rows)
    return dict(status="PASS", reason="", turns=rows)
