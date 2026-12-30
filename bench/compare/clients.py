"""Isolated OpenCode settings and event parser."""
import hashlib
import json
import os
from pathlib import Path
import sys

TOKEN_LIMIT = 4096
MODEL = "qwen4-local"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def isolated_env(folder):
    # The installed absolute launcher paths are resolved before relocating profiles.
    env = {key: os.environ[key] for key in (
        "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "OS", "PROCESSOR_ARCHITECTURE",
    ) if key in os.environ}
    for key in ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "TEMP", "TMP",
                "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        location = folder / key.lower()
        location.mkdir()
        env[key] = str(location)
    env.update(OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_MODELS_FETCH="1",
               OPENCODE_DISABLE_LSP="1", OPENCODE_DISABLE_SHARE="1", GIT_CONFIG_NOSYSTEM="1",
               HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
               ALL_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1,localhost",
               PYTHONUTF8="1", PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"])
    return env


def configure(out, project, port, capacity):
    url = f"http://127.0.0.1:{port}/v1"
    env = isolated_env(out)
    permission = [{"action": action, "resource": resource, "effect": effect}
                  for action, resource, effect in [("*", "*", "deny"),
                     ("read", "README.txt", "allow"), ("read", "solution.py", "allow"),
                     ("read", "check.py", "allow"), ("edit", "solution.py", "allow"),
                     ("shell", "python -B check.py", "allow"),
                     ("shell", "python -B check.py log", "allow")]]
    if (project / "remaining.py").is_file():
        permission.extend(dict(action=action, resource="remaining.py", effect="allow")
                          for action in ("read", "edit"))
    config = project / "opencode.jsonc"
    dump(config, {"model": f"qwenstein/{MODEL}", "autoupdate": False, "share": "disabled",
                  "compaction": {"auto": False, "background": False},
                  "agents": {"title": {"disabled": True}},
                  "providers": {"qwenstein": {
                      "package": "@opencode/ai/providers/openai-compatible",
                      "settings": {"baseURL": url, "apiKey": "local"},
                      "models": {MODEL: {"name": MODEL, "limit": {"context": capacity, "output": TOKEN_LIMIT},
                                       "compatibility": {"maxTokensField": "max_tokens"},
                                       "body": {"temperature": 0,
                                                "stream_options": {"include_usage": True},
                                                "chat_template_kwargs": {"enable_thinking": False}}}}}},
                  "permissions": permission})
    env["OPENCODE_CONFIG"] = str(config)
    return ["--standalone", "run", "--model", f"qwenstein/{MODEL}",
            "--format", "json", "--agent", "build"], env


def jsonlines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("{")] if path.is_file() else []


def summarize_cli(path):
    events = jsonlines(path)
    actions = [{"name": event["part"]["tool"], "status": event["part"]["state"]["status"],
                "input": event["part"]["state"].get("input"),
                "denied": str(event["part"]["state"].get("error", "")).startswith("Permission denied:"),
                "timing": event["part"]["state"].get("time")}
               for event in events if event["type"] == "tool_use"]
    answers = [event["part"]["text"] for event in events if event["type"] == "text"]
    return {"actions": actions, "assistant": answers,
            "compaction_events": [event["type"] for event in events if "compact" in event["type"]]}
