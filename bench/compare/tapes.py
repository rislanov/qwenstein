"""Freeze canonical inputs independently of the engines being compared."""
import hashlib
import json

DELTAS = (103, 524, 2060, 8204)
OPENCODE_TURNS = 13
CASES = ("search", "fix", "log")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def tags(capacity):
    return [hashlib.sha256(f"{capacity}:{i}:216".encode()).hexdigest()[:7] for i in range(3)]


def long_tape(code, capacity, encode):
    target = round(.84 * capacity)
    labels = tags(capacity)
    ask = "Return only the three AUDIT KEY values in order, separated by spaces."
    answer = " ".join(labels)

    def initial(end):
        pieces = [f"Archive {capacity}. The following is source data.\n"]
        last = 0
        for pos, key in zip((end//20, end//2, end*19//20), labels):
            pieces.extend([code[last:pos], f"\nAUDIT KEY = {key}\n"])
            last = pos
        pieces.append(code[last:end])
        history = "".join(pieces)
        return history, [{"role": "user", "content": history + "\nEnd of source. " + ask}]

    def fit(make, size, goal, tolerance):
        lo, hi = 0, size
        while lo <= hi:
            mid = (lo + hi)//2
            text, messages = make(mid)
            ids = encode(messages, [])
            if abs(len(ids) - goal) <= tolerance:
                return text, messages, ids
            if len(ids) < goal:
                lo = mid + 1
            else:
                hi = mid - 1
        raise ValueError(f"cannot fit {goal} canonical tokens")

    history, messages, ids = fit(initial, len(code), target, capacity//500)
    turns = []
    for i in range(5):
        body = dict(model="qwen4-local", messages=messages, temperature=0, max_tokens=64,
                    stream=True, stream_options={"include_usage": True},
                    chat_template_kwargs={"enable_thinking": False})
        turns.append({"endpoint": "/v1/chat/completions", "body": body,
                      "canonical_tokens": len(ids), "expected": answer,
                      "ids_sha256": hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()})
        if i == 4:
            break
        base = messages + [{"role": "assistant", "content": answer}]
        def more(n):
            extra = f"Excerpt {i+1}: " + code[-n:] if n else ""
            return "", base + [{"role": "user", "content": extra + "\n" + ask}]
        _, messages, ids = fit(more, DELTAS[i]*10, len(ids)+DELTAS[i], 4)
    if len(ids)+64 > capacity:
        raise ValueError("insufficient space for last completion")
    return history, turns
