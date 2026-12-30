import json
import subprocess
from time import monotonic
import unittest

import replay
import tool_order


class ToolOrderTests(unittest.TestCase):
    def test_argument_controls(self):
        self.assertEqual(tool_order.version_label(b"opencode v2.7.0"), "2.7.0")
        self.assertEqual(tool_order.version_label(b"1.19.6"), "1.19.6")
        self.assertEqual(tool_order.version_label(b"private-path v2.7.0"), "unknown")
        for v1, key in ((False, "path"), (True, "filePath")):
            first, last = [json.loads(c["function"]["arguments"]) for c in tool_order.calls(2, v1)]
            self.assertEqual(list(first), ["limit", "offset", key])
            self.assertEqual(list(last), [key, "offset", "limit"])
            self.assertIs(type(last["limit"]), float)
        raw = '{"limit":3,"active":true}'
        for returned, expected in [
                (raw, "unchanged"),
                ('{ "limit": 3, "active": true }', "reserialized"),
                ('{"active":true,"limit":3}', "reordered"),
                ('{"limit":"3","active":true}', "edited"),
                ('{"limit":3,"active":1}', "edited")]:
            self.assertEqual(tool_order.compare(raw, returned), expected)
        self.assertEqual(tool_order.compare('{"limit":3.0}', '{"limit":3}'), "number_normalized")
        self.assertEqual(tool_order.compare('{"limit":3.0}', '{"limit":"3"}'), "edited")
        self.assertEqual(tool_order.compare('{"limit":3.0,"active":true}', '{"active":true,"limit":3}'),
                         "reordered_and_number_normalized")
        with self.assertRaises(ValueError):
            tool_order.compare(raw, '{"limit":7,"limit":3,"active":true}')

        # JavaScript enumerates integer index keys before other string keys.
        js = "process.stdout.write(JSON.stringify(JSON.parse(process.argv[1])))"
        for source, expected in [(raw, "unchanged"), ('{"2":3,"1":true}', "reordered")]:
            result = subprocess.check_output(["node", "-e", js, source], text=True, timeout=5)
            self.assertEqual(tool_order.compare(source, result), expected)

    def test_interrupted_stream_and_stale_echo(self):
        for count in (1, 2):
            sent = tool_order.calls(count)
            lines = list(tool_order.reply(sent, 1))
            with self.assertRaisesRegex(ValueError, "missing"):
                list(replay._events(lines[:-2], None, monotonic()+5))
            events = list(replay._events(lines, None, monotonic()+5))
            echoed = [event["choices"][0]["delta"]["tool_calls"][0] for event in events[1:-1]]
            for index, call in enumerate(echoed):
                self.assertEqual(call.pop("index"), index)
            assistant = dict(role="assistant", tool_calls=echoed)
            markers = {call["id"]: f"marker-{i}" for i, call in enumerate(sent)}
            results = [dict(role="tool", tool_call_id=k, content=v) for k, v in markers.items()]

            def check():
                return tool_order.inspect_echo(sent, [assistant, *results], markers)

            self.assertEqual(check(), ["unchanged"] * count)
            if count == 2:
                echoed.reverse()
                with self.assertRaises(ValueError):
                    check()
                echoed.reverse()
            results[-1]["content"] = "old session"
            with self.assertRaises(ValueError):
                check()
            results[-1]["tool_call_id"] = "unknown"
            with self.assertRaises(ValueError):
                check()

    def test_replay_evidence(self):
        import csv
        import math
        from pathlib import Path

        root = Path(__file__).resolve().parents[2] / "tests/http"
        groups = json.loads((root / "tool-replay.json").read_bytes())
        states = json.loads((root / "tool-state.json").read_bytes())
        with (root / "tool-order.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 58)
        self.assertEqual(len({(r["capacity"], r["transport"], r["calls"], r["case"]) for r in rows}), 58)
        fixtures = {(g["capacity"], len(g["base"]["messages"][2]["tool_calls"]), name): (g, value)
                    for g in groups for name, value in g["variants"].items()}
        self.assertEqual(len(states), 16)
        self.assertEqual({s["witness"] for s in states}, set(range(16)))
        for state in states:
            self.assertTrue(state["cold_first"] and state["cold_top1"])
            self.assertEqual(len(state["cold_rows"]), 4)
            for kl, margin, same in state["cold_rows"]:
                self.assertTrue(math.isfinite(kl) and kl >= 0 and math.isfinite(margin) and margin > 0 and same)
        seen = set()
        for r in rows:
            if r["case"] == "unknown":
                self.assertEqual(r["status"], "400")
                self.assertFalse(r["witness"] or r["cached"])
                continue
            self.assertEqual((r["status"], r["correct"]), ("200", "True"))
            key = int(r["capacity"]), int(r["calls"]), r["case"]
            group, variant = fixtures[key]
            seen.add(key)
            state = states[int(r["witness"])]
            self.assertEqual(state["witness"], int(r["witness"]))
            self.assertEqual((state["capacity"], state["calls"], state["common"]), (*key[:2], int(r["common"])))
            self.assertIn(key[2], state["cases"])
            for k in ("old", "new"):
                self.assertEqual(r[k + "_id"], "" if state[k] is None else str(state[k]))
            self.assertTrue(0 < float(r["engine_ttft_s"]) <= float(r["wall_s"]) < math.inf)
            if r["transport"] == "SSE":
                self.assertTrue(0 < float(r["visible_s"]) <= float(r["wall_s"]))
            else:
                self.assertEqual(r["visible_s"], "")
            self.assertEqual(int(r["initial_prompt"]), group["initial"])
            self.assertEqual(int(r["saved"]), group["saved"])
            self.assertEqual(int(r["cached"]), variant["cached"])
            self.assertEqual(int(r["prompt"]), variant["prompt"])
            self.assertEqual(int(r["common"]), int(r["cached"]) + int(r["replayed"]))
            self.assertEqual(int(r["prompt"]), int(r["common"]) + int(r["novel"]))
            self.assertEqual(int(r["uncached"]), int(r["replayed"]) + int(r["novel"]))
            self.assertEqual(r["first_delta"], r["common"] if int(r["common"]) < group["saved"] else "")
        self.assertEqual(seen, set(fixtures))
        self.assertEqual({int(r["witness"]) for r in rows if r["witness"]}, set(range(16)))
