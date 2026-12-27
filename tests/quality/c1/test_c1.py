import copy
import json
from pathlib import Path
import tempfile
import unittest

import run


class C1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "c1.jsonl"
        body = {"stream": True, "stream_options": {"include_usage": True}, "tools": [], "max_tokens": 8}
        self.steps, self.inputs, self.rows = [], [], []
        for i in range(112):
            request = body | {"seed": i}
            key = str(i)
            self.steps.append({"id": key, "request": request, "request_sha256": run.hash_json(request),
                               "family": "fixture", "expected": {"tool_count": 0}})
            self.inputs.append({"id": key, "input_ids": [i], "ids_sha256": run.hash_json([i]), "max_tokens": 8})
            plain = {"stream": False, "tools": [], "max_tokens": 8, "seed": i}
            reply = {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            self.rows.append({"id": key, "prompt_sha256": run.hash_json([i]), "request": plain,
                              "request_json": run.wire(plain), "http_status": 200, "rubric": None,
                              "usage": usage, "reply": reply,
                              "raw_body": json.dumps({"choices": [reply], "usage": usage})})
        self.panel = run.bind(self.steps, self.inputs)

    def evaluate(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        return run.evaluate(self.path, self.panel)

    def test_requires_every_step_once_in_frozen_order(self):
        self.assertEqual(len(self.evaluate(self.rows)), 112)
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1], self.rows[:1] * 112):
            with self.assertRaises(ValueError):
                self.evaluate(rows)

    def test_prompt_and_request_hashes_are_recomputed(self):
        for field in ["input_ids", "max_tokens", "ids_sha256"]:
            changed = copy.deepcopy(self.inputs)
            changed[4][field] = [9] if field == "input_ids" else 1
            with self.assertRaises(ValueError):
                run.bind(self.steps, changed)
        self.steps[0]["request"]["seed"] = 2
        with self.assertRaises(ValueError):
            run.bind(self.steps, self.inputs)

    def test_rejects_substituted_or_failed_receipts(self):
        for change in [{"request_json": "{}"}, {"request": {}}, {"prompt_sha256": "x"},
                       {"http_status": 500}, {"error": "timeout"}, {"rubric": "forged"},
                       {"usage": {"prompt_tokens": 2}}, {"reply": {}}, {"raw_body": "{}"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.evaluate([self.rows[0] | change] + self.rows[1:])

    def test_no_success_can_be_traded_for_another(self):
        good = self.evaluate(self.rows)
        old = good | {"0": "expected text"}
        changed = good | {"1": "expected text"}
        self.assertEqual(run.losses(old, good), [])
        self.assertEqual(run.losses(old, changed), ["1"])

    def test_cannot_swap_modes_or_report_only_one(self):
        for policy in [{"bare_boolean": "1", "strict_k2": False}, {"bare_boolean": "0", "strict_k2": False}]:
            with self.assertRaises(ValueError):
                run.check_mode(policy, "strict")
        with self.assertRaises(ValueError):
            run.compare({"strict": {}}, {"strict": {}}, {"strict": {}})

    def test_only_explicit_static_runs_override_automatic_selection(self):
        runtime = run.Runtime({name: {"path": name} for name in (run.SERVER, "qwenstein-tests.exe")},
                              ["a.gguf", "b.gguf"], self.path.parent, 0)
        default = [str(Path(run.SERVER).resolve()), "serve", "a.gguf", "b.gguf", "0", "4096"]
        self.assertEqual(runtime.server_command(4096), default)
        self.assertEqual(runtime.server_command(4096, static=True), default + ["--adapt", "0"])

    def test_capture_requires_matching_server_generation_and_frozen_prompt(self):
        from hashlib import sha256
        capture = [dict(id=k, engine="qwenstein", panel_sha256="a"*64, request_sha256=step["request_sha256"],
                        prompt_sha256=data["ids_sha256"], generated_ids=[7], parser_error=None)
                   for k, (step, data, _) in self.panel.items()]
        timing = [dict(request_id=f"req-{k}", completed=True, generated_ids=1, prompt_ids=1,
                       generated_ids_sha256=sha256((7).to_bytes(4, "little")).hexdigest()) for k in self.panel]
        run.match_capture(capture, timing, self.panel, "a"*64)
        for bad in [dict(id="1"), dict(generated_ids=[]), dict(generated_ids=[8]),
                    dict(prompt_sha256="0"*64), dict(engine="v1"), dict(parser_error="invalid")]:
            with self.assertRaises(ValueError):
                run.match_capture([capture[0] | bad, *capture[1:]], timing, self.panel, "a"*64)
        with self.assertRaises(ValueError):
            run.match_capture(capture, timing[:-1], self.panel, "a"*64)

    def test_cold_http_count_must_match_capture(self):
        timing = dict(request_id="x", prompt_ids=10, generated_ids=8, cached_ids=0)
        usage = dict(prompt_tokens=10, completion_tokens=8, total_tokens=18)
        run.cold_usage(timing, dict(id="x", usage=usage))
        for key in usage:
            with self.assertRaises(ValueError):
                run.cold_usage(timing, dict(id="x", usage=usage | {key: 2}))
        with self.assertRaises(ValueError):
            run.cold_usage(dict(timing, cached_ids=1), dict(id="x", usage=usage))
