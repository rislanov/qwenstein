"""Run against a fresh 4K greedy server with RAM on, disk off and stderr in DIR/server.log.

python -I -B tests/http/cancel_retry.py DIR --port 8080
"""
import argparse
from copy import deepcopy
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import public_bench as bench


def check(ok, description):
    if not ok:
        raise ValueError(description)


def exercise(folder, port):
    def send(body, owner, cut=0):
        headers = {"Content-Type": "application/json"}
        if owner is not None:
            headers["X-Qwenstein-Session"] = owner
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        text, usage, request = [], None, None
        try:
            conn.request("POST", bench.replay.CHAT, bench.encode(body), headers)
            with conn.getresponse() as response:
                check(response.status == 200, "HTTP failure")
                for event in bench.replay._events(response, None, time.monotonic() + 120):
                    check("error" not in event, "generation failure")
                    request = request or event["id"]
                    check(event["id"] == request, "mixed streams")
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event["choices"]:
                        part = choice["delta"].get("content")
                        if part:
                            text.append(part)
                            if len(text) == cut:
                                return request, None, "".join(text)
        finally:
            conn.close()
        check(not cut and usage, "missing cancellation or usage")
        return request, usage, "".join(text)

    def timing(reply):
        request, usage, _ = reply
        row = bench.log_entry(folder, b"request timing", request, time.monotonic() + 10)
        check(row["completed"] is bool(usage), "wrong completion status")
        check(row["generated_ids"] > 0 and row["prompt_ids"] == row["new_ids"] + row["cached_ids"],
              "inconsistent token counts")
        if usage:
            check(usage["prompt_tokens_details"]["cached_tokens"] == row["cached_ids"]
                  and usage["prompt_tokens"] == row["prompt_ids"]
                  and usage["completion_tokens"] == row["generated_ids"], "wire/engine mismatch")
        return row

    for name in ("immediate", "confirmed", "anonymous", "other", "early", "suffix",
                 "mixed", "system", "history", "repeat"):
        body = bench.fixtures(4096)["cold"]
        body.pop("tools")
        body["model"] = bench.MODEL
        owner = None if name == "anonymous" else name
        system, user = body["messages"]
        padding = name + ": ignore padding." + " x" * 2200
        if name == "system":
            system["content"] = padding
        else:
            body["messages"] = [user]
            user["content"] = padding + "\n" + user["content"]
            if name == "mixed":
                body["messages"].insert(0, dict(role="system", content="Be concise."))
            if name == "history":
                start = [dict(role="user", content="Reply with just OK.")]
                prior = send(dict(body, messages=start, max_tokens=8), owner)
                timing(prior)
                body["messages"][:0] = start + [dict(role="assistant", content=prior[2])]
        retry = deepcopy(body)
        if name == "early":
            retry["messages"][-1]["content"] = "Edited " + user["content"]
        if name == "suffix":
            retry["messages"][-1]["content"] += " Please."
        canceled = []
        for count in ([1, 6, 16] if name == "repeat" else [6 if name == "confirmed" else 1]):
            canceled.append(send(body, owner, count))
            if name == "confirmed":
                timing(canceled[-1])
        final = send(retry, "different" if name == "other" else owner)
        attempts = [timing(reply) for reply in canceled]
        row = timing(final)
        check(len({r["request_id"] for r in attempts + [row]}) == len(attempts) + 1, name)
        if name in ("early", "suffix", "other"):
            check(row["cached_ids"] == 0, name)
        elif name == "system":
            check(row["cached_ids"] >= 2200, name)
        else:
            if name == "history":
                check(attempts[0]["cached_ids"] > 0, "missing previous turn")
            for hit in attempts[1:] + [row]:
                check(hit["prompt_ids"] == attempts[0]["prompt_ids"] == hit["cached_ids"]
                      and hit["new_ids"] == 0 and hit["cache_source"] == "ram-active",
                      f"{name}: expected full retry, got {hit['cached_ids']}/{hit['prompt_ids']}")
            check(all(final[2].startswith(r[2]) for r in canceled), "changed output prefix")
        print(name, row["cached_ids"], row["new_ids"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    exercise(args.folder, args.port)
