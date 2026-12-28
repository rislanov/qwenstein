"""Collect two cold-request diagnostics from one preflighted llama-server."""

from contextlib import closing, contextmanager, nullcontext
from http.client import HTTPConnection, HTTPException
import json
from math import isfinite
from pathlib import Path
import socket
from threading import Event, Timer
from time import monotonic


CHAT = "/v1/chat/completions"
PROMPT_TOKENS = 4096
OUTPUT_TOKENS = 128
RESPONSE_LIMIT = 1024 * 1024


def _remaining(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("request deadline exceeded")
    return remaining


@contextmanager
def watchdog(sock, deadline):
    """Enforce a total deadline even when the peer keeps sending bytes."""
    expired = Event()

    def abort():
        # On Windows shutdown can wake the reader before the next clock tick.
        expired.set()
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    timer = Timer(_remaining(deadline), abort)
    timer.daemon = True
    timer.start()
    try:
        yield
    except (OSError, HTTPException, ValueError) as error:
        if expired.is_set() or isinstance(error, TimeoutError):
            raise TimeoutError("request deadline exceeded") from error
        _remaining(deadline)
        raise
    else:
        # A local shutdown can also look like a clean EOF.
        if expired.is_set():
            raise TimeoutError("request deadline exceeded")
        _remaining(deadline)
    finally:
        timer.cancel()


def _nonfinite(value):
    raise ValueError(f"invalid JSON constant {value}")


def _finite_float(value):
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"non-finite JSON number {value}")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _blocks(reply, wire, sock, deadline):
    remaining = RESPONSE_LIMIT
    while not reply.isclosed():
        sock.settimeout(_remaining(deadline))
        raw = reply.read1(min(65536, remaining + 1))
        received = monotonic()
        if not raw:
            break
        wire.write(raw)
        _remaining(deadline)
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError("response exceeds size limit")
        yield received, raw
    if reply.length:
        raise HTTPException("incomplete response body")


def _events(blocks):
    pending = bytearray()
    data = []
    for received, raw in blocks:
        pending.extend(raw)
        pos = 0
        while (end := pending.find(b"\n", pos)) >= 0:
            line = bytes(pending[pos:end]).rstrip(b"\r")
            pos = end + 1
            if line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:
                payload = b"\n".join(data)
                data.clear()
                yield received, payload
        del pending[:pos]
    if data or pending.strip():
        raise ValueError("incomplete SSE event")


def _record_count(row, name, value):
    if value is None:
        return
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name}")
    if row[name] is not None and row[name] != value:
        raise ValueError(f"conflicting {name}")
    row[name] = value


def _record_event(event, row, received, started):
    if not isinstance(event, dict) or event.get("error") or event.get("truncated"):
        raise ValueError("invalid, failed or truncated SSE response")
    if event.get("model", row["model"]) != row["model"]:
        raise ValueError("stream returned another model alias")
    if event.get("id"):
        if row.setdefault("request_id", event["id"]) != event["id"]:
            raise ValueError("response request ID changed")
    timings = event.get("timings")
    if timings is not None:
        if not isinstance(timings, dict):
            raise ValueError("invalid native timings")
        for name in ("prompt_n", "predicted_n"):
            if name in timings:
                old = row["native_timings"].get(name, timings[name])
                if type(timings[name]) is not int or old != timings[name]:
                    raise ValueError(f"conflicting native {name}")
        row["native_timings"].update(timings)
        _record_count(row, "cached_tokens", timings.get("cache_n"))
    usage = event.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise ValueError("invalid usage")
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            _record_count(row, name, usage.get(name))
        details = usage.get("prompt_tokens_details", {})
        if not isinstance(details, dict):
            raise ValueError("invalid prompt token details")
        _record_count(row, "cached_tokens", details.get("cached_tokens"))
        output_details = usage.get("completion_tokens_details", {})
        if not isinstance(output_details, dict) or output_details.get("reasoning_tokens"):
            raise ValueError("unexpected reasoning tokens or invalid completion token details")
    choices = event.get("choices")
    if choices == []:
        return
    if not isinstance(choices, list) or len(choices) != 1 or row["finish_reason"] is not None:
        raise ValueError("invalid choice count or data after finish")
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("index") != 0:
        raise ValueError("invalid choice")
    delta = choice.get("delta")
    if not isinstance(delta, dict) or any(delta.get(key) for key in (
        "reasoning", "reasoning_content", "tool_calls", "function_call"
    )):
        raise ValueError("invalid delta or unexpected reasoning or tool call")
    if delta.get("role", "assistant") != "assistant":
        raise ValueError("unexpected role")
    content = delta.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("invalid content")
    if content and row["ttft_ms"] is None:
        row["ttft_ms"] = (received - started) * 1000
    row["finish_reason"] = choice.get("finish_reason")
    if row["finish_reason"] not in (None, "stop", "length"):
        raise ValueError("unexpected finish reason")


def _consume(events, row, started):
    invalid = None
    done = False
    for received, payload in events:
        try:
            if done:
                raise ValueError("unexpected SSE data after [DONE]")
            if payload == b"[DONE]":
                done = True
                continue
            event = json.loads(payload.decode("utf-8"), parse_constant=_nonfinite,
                               parse_float=_finite_float, object_pairs_hook=_unique_object)
            _record_event(event, row, received, started)
        except (ValueError, RecursionError) as error:
            # Drain the HTTP response before issuing another request, even if
            # an earlier event already invalidated this attempt.
            if invalid is None:
                invalid = str(error)
    if not done:
        raise ValueError("missing SSE [DONE]")
    row["stream_complete"] = True
    if invalid is not None:
        raise ValueError(invalid)
    if row["finish_reason"] is None or row["ttft_ms"] is None:
        raise ValueError("missing finish reason or visible content")
    # llama-server counts the sampled EOS token in completion_tokens.
    if row["finish_reason"] != "length":
        raise ValueError("generation stopped before completing the output budget")
    for name, expected in (
        ("prompt_tokens", PROMPT_TOKENS), ("cached_tokens", 0), ("completion_tokens", OUTPUT_TOKENS)
    ):
        if row[name] != expected:
            raise ValueError(f"expected {name} {expected}, got {row[name]}")
    if row["total_tokens"] not in (None, PROMPT_TOKENS + OUTPUT_TOKENS):
        raise ValueError("conflicting total_tokens")
    for name, count in (("prompt_n", PROMPT_TOKENS), ("predicted_n", OUTPUT_TOKENS)):
        actual = row["native_timings"].get(name)
        if actual is not None and (type(actual) is not int or actual != count):
            raise ValueError(f"conflicting native {name}")


def _request(port, body, wire, row, timeout_s, monitor):
    deadline = monotonic() + timeout_s
    with closing(HTTPConnection("127.0.0.1", port, timeout=timeout_s)) as conn:
        conn.connect()
        sock = conn.sock
        with watchdog(sock, deadline):
            sock.settimeout(_remaining(deadline))
            started = monotonic()
            conn.request("POST", CHAT, body, {
                "Content-Type": "application/json", "Accept": "text/event-stream",
            })
            sock.settimeout(_remaining(deadline))
            with monitor(row), conn.getresponse() as reply:
                row["http_status"] = reply.status
                if reply.status != 200 or reply.headers.get_content_type() != "text/event-stream":
                    for _ in _blocks(reply, wire, sock, deadline):
                        pass
                    raise HTTPException(f"expected HTTP 200 SSE, got {reply.status}")
                _consume(_events(_blocks(reply, wire, sock, deadline)), row, started)


def _write(path, row):
    with path.open("x", encoding="utf-8") as file:
        json.dump(row, file, indent=2, allow_nan=False)
        file.write("\n")


def probe(port: int, model: str, messages: list, out: Path, timeout_s: float,
          *, monitor=nullcontext) -> list[dict]:
    """Send two identical requests and save private diagnostic artifacts."""
    if type(port) is not int or not 0 < port < 65536 or not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("expected a valid port and a positive finite request timeout")
    body = json.dumps({
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "n": 1,
        "temperature": 0,
        "max_tokens": OUTPUT_TOKENS,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }, ensure_ascii=False, allow_nan=False).encode("utf-8")
    rows = []
    for attempt in (1, 2):
        name = out / f"request-{attempt}"
        row = dict(attempt=attempt, model=model, status="started", reason="", http_status=None,
                   prompt_tokens=None, cached_tokens=None, completion_tokens=None,
                   total_tokens=None, stream_complete=False, finish_reason=None,
                   ttft_ms=None, native_timings={})
        record = name.with_suffix(".json")
        _write(record, row)
        with name.with_suffix(".sse").open("xb") as wire:
            try:
                _request(port, body, wire, row, timeout_s, monitor)
                row["status"] = "ok"
            except ValueError as error:
                row.update(status="invalid", reason=str(error))
            except (OSError, HTTPException) as error:
                row.update(status="error", reason=str(error))
        finished = name.with_suffix(".json.tmp")
        _write(finished, row)
        finished.replace(record)
        rows.append(row)
        if row["status"] == "error" or not row["stream_complete"]:
            break
    return rows
