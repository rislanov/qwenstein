"""Probe how an isolated OpenCode client echoes synthetic read calls over SSE."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clients
import live


class ProbeError(ValueError):
    """Only fixed, public messages may be reported."""


def calls(count, v1=False):
    arguments = ['{"limit":3,"offset":1,"filePath":"README.txt"}',
                 '{"filePath": "solution.py", "offset": 1, "limit": 3.0}']
    if not v1:
        arguments = [args.replace('"filePath"', '"path"') for args in arguments]
    return [dict(id=f"call_read_{i}", type="function",
                 function=dict(name="read", arguments=args))
            for i, args in enumerate(arguments[:count])]


def reply(sent, index):
    if index != 1:
        yield from live.mock_lines()
        return
    deltas = [{"role": "assistant"}] + [
        {"tool_calls": [dict(call, index=i)]} for i, call in enumerate(sent)]
    for delta in deltas + [{}]:
        choice = dict(index=0, delta=delta, finish_reason=None if delta else "tool_calls")
        event = dict(id="mock", model=clients.MODEL, object="chat.completion.chunk",
                     created=1, choices=[choice])
        yield b"data: " + json.dumps(event).encode() + b"\n"
        yield b"\n"
    yield b"data: [DONE]\n"
    yield b"\n"


def compare(original, returned):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ProbeError("ambiguous keys")
        return dict(pairs)

    before = json.loads(original, object_pairs_hook=unique)
    after = json.loads(returned, object_pairs_hook=unique)
    # The second read uses 3.0. JS can return 3 while preserving key order.
    if type(before.get("limit")) is float and before["limit"] == 3.0:
        normalized = dict(before, limit=3)
        if json.dumps(normalized) == json.dumps(after):
            return "number_normalized"
        if json.dumps(normalized, sort_keys=True) == json.dumps(after, sort_keys=True):
            return "reordered_and_number_normalized"
    # Comparing Python dicts directly would conflate true with 1 and ignore order.
    if json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True):
        return "edited"
    if json.dumps(before) != json.dumps(after):
        return "reordered"
    return "unchanged" if original == returned else "reserialized"


def inspect_echo(sent, messages, markers):
    assistant, *results = messages[-len(sent)-1:]
    echoed = assistant["tool_calls"]
    if (assistant["role"] != "assistant" or len(echoed) != len(sent)
            or not all(m["role"] == "tool" for m in results)
            or sorted(m["tool_call_id"] for m in results) != sorted(c["id"] for c in sent)):
        raise ProbeError("missing or unrelated tool results")
    for result in results:
        if markers[result["tool_call_id"]] not in "".join(live.text_parts(result["content"])):
            raise ProbeError("stale or incomplete read result")
    states = []
    for original, call in zip(sent, echoed, strict=True):
        if (call["id"] != original["id"] or call["type"] != "function"
                or call["function"]["name"] != original["function"]["name"]):
            raise ProbeError("tool identity or order changed")
        states.append(compare(original["function"]["arguments"], call["function"]["arguments"]))
    return states


def configure(out, project, port, v1):
    permissions = {"README.txt": "allow", "solution.py": "allow"}
    if v1:
        env = clients.isolated_env(out)
        settings = dict(baseURL=f"http://127.0.0.1:{port}/v1", apiKey="local")
        model = dict(name=clients.MODEL, limit=dict(context=131072, output=4096))
        provider = dict(npm="@ai-sdk/openai-compatible", options=settings, models={clients.MODEL: model})
        config = project / "opencode.jsonc"
        clients.dump(config, dict(
            model=f"qwenstein/{clients.MODEL}", enabled_providers=["qwenstein"],
            autoupdate=False, share="disabled", compaction=dict(auto=False), agent=dict(title=dict(disable=True)),
            provider=dict(qwenstein=provider), permission={"*": "deny", "read": {"*": "deny", **permissions}}))
        env["OPENCODE_CONFIG"] = str(config)
        flags = ["run", "--model", f"qwenstein/{clients.MODEL}", "--format", "json", "--agent", "build"]
    else:
        flags, env = clients.configure(out, project, port, 131072)
        config = Path(env["OPENCODE_CONFIG"])
        settings = json.loads(config.read_bytes())
        settings["permissions"] = [p for p in settings["permissions"]
                                   if p["effect"] == "deny" or p["action"] == "read" and p["resource"] in permissions]
        clients.dump(config, settings)
    # OpenCode matches read permissions relative to the Git worktree.
    subprocess.run(["git", "init", "-q"], cwd=project, env=env, check=True, timeout=10, capture_output=True)
    return flags, env


def version_label(raw):
    match = re.fullmatch(rb"(?:opencode )?v?([0-9]+[.][0-9]+[.][0-9]+)", raw)
    return match[1].decode() if match else "unknown"


def probe(executable, count, v1):
    sent = calls(count, v1)
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp).resolve()
        project = out / "project"
        project.mkdir()
        markers = {call["id"]: secrets.token_hex(16) for call in sent}
        for call in sent:
            name = json.loads(call["function"]["arguments"])["filePath" if v1 else "path"]
            (project / name).write_text("# " + markers[call["id"]], encoding="ascii")
        with live.recorder(out, None, monotonic()+60, None, None,
                           mock_reply=lambda index: reply(sent, index)) as (port, turns):
            flags, env = configure(out, project, port, v1)
            version = subprocess.check_output([executable, "--version"], cwd=project, env=env,
                                              timeout=10, stderr=subprocess.DEVNULL).strip()
            command = [executable, *flags, "--", "Read the project files, then say OK."]
            log = out / "events.jsonl"
            with log.open("xb") as stream, subprocess.Popen(
                    command, cwd=project, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                    stderr=subprocess.DEVNULL) as child:
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    try:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/pid", str(child.pid), "/T", "/F"],
                                           capture_output=True, timeout=5)
                    finally:
                        child.kill()
                    raise ProbeError("client timeout") from None
        if (child.returncode or len(turns) != 2
                or not all(row.get("done") and row.get("status") == 200 for row in turns)
                or turns[0]["tool_calls"] != sent or turns[1]["finish_reason"] != "stop"):
            raise ProbeError("incomplete round trip")
        actions = clients.summarize_cli(log)["actions"]
        if len(actions) != count or not all(
                a["name"] == "read" and a["status"] == "completed" for a in actions):
            raise ProbeError("read calls did not complete")
        messages = json.loads((out / "02.request").read_bytes())["messages"]
        return dict(version=version_label(version), calls=count, arguments=inspect_echo(sent, messages, markers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode", type=Path, required=True)
    parser.add_argument("--v1", action="store_true", help="use the OpenCode 1.x CLI and permission format")
    args = parser.parse_args()
    executable = args.opencode.resolve()
    try:
        with executable.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        for count in (1, 2):
            print(json.dumps(dict(opencode_sha256=digest, v1=args.v1, **probe(executable, count, args.v1))))
    except ProbeError as error:
        sys.exit(f"OpenCode probe incomplete: {error}")
    except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, subprocess.SubprocessError):
        sys.exit("OpenCode probe incomplete. Check the CLI, provider and read permissions.")


if __name__ == "__main__":
    main()
