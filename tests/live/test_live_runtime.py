"""Synthetic rejection controls, with no model or dashboard dependencies."""

from copy import deepcopy
from hashlib import sha256
from http.client import HTTPResponse, IncompleteRead
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_runtime as live

TOOL_CUT = (b'data: {"id":"b","created":0,"object":"chat.completion.chunk","model":"qwen4-local",'
            b'"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_b_0","type":"function",'
            b'"function":{"name":"lookup","arguments":"{')


class LiveRuntime(unittest.TestCase):
    def setUp(self):
        self.row = dict(completed=True, cached_ids=1495, prompt_ids=1521, new_ids=26,
                        generated_ids=384, generated_ids_sha256="a" * 64, request_id="a",
                        prefill_s=1, ttft_s=1, decode_s=8, decode_steps=383, request_s=10)
        self.canceled = dict(self.row, completed=False, request_id="b", generated_ids=33)
        self.retry = dict(self.row, request_id="c")

    def test_cancellation_tapes_keep_explicit_off_and_exact_prompt_ids(self):
        cases = (
            ("decode", 4096, [1512, 1522], "8a40cf72d687ccccf73e8561bdbebb46ec5a0111a9d20daf9f972024ee869ab2"),
            ("done", 4096, [1512, 1522], "8a40cf72d687ccccf73e8561bdbebb46ec5a0111a9d20daf9f972024ee869ab2"),
            ("prefill", 65536, [1512, 9194], "984d0fc731fe1007e2184dd1240b63ed617565efad83c884b99983ab48b80a87"),
            ("tool", 4096, [1653, 1659], "90d79f0fe2f0198b92dd7b0aa824126e47872b7b7edbbcce454bcdcd91535481"),
        )
        historical = {
            "decode": ([1511, 1521], "d189f805b5884155f9ebe5b466ca39c99e11a777714d49c47e0683235cd4c20a"),
            "prefill": ([1511, 9193], "ec75718f8a6aab3504960be95603a9799a08aa19ea01e9f8af3d30fd1ad9f691"),
        }
        for scenario, depth, ids, tape_hash in cases + tuple((s, 65536, ids, pin) for s, d, ids, pin in cases if d == 4096):
            tape = live.workload(scenario, depth, None)
            self.assertTrue(all(row["chat_template_kwargs"] == {"enable_thinking": False} for row in tape))
            self.assertEqual(sha256(json.dumps(tape, sort_keys=True).encode()).hexdigest(), tape_hash)
            binding = dict(scenario=scenario, depth=depth, prompt_ids=ids, tape_sha256=tape_hash)
            live.check_cancellation_binding(binding)
            for wrong in (dict(prompt_ids=list(reversed(ids))), dict(tape_sha256="a"*64)):
                with self.assertRaises(ValueError):
                    live.check_cancellation_binding(binding | wrong)
            if scenario in historical:
                old_ids, old_hash = historical[scenario]
                default_tape = tuple({k: v for k, v in row.items() if k != "chat_template_kwargs"} for row in tape)
                self.assertEqual(sha256(json.dumps(default_tape, sort_keys=True).encode()).hexdigest(), old_hash)
                for wrong in (dict(prompt_ids=old_ids), dict(tape_sha256=old_hash)):
                    with self.assertRaises(ValueError):
                        live.check_cancellation_binding(binding | wrong)
        receipts = live.ROOT / "tests/live/fixtures"
        for name in ("cancellation-receipt.json", "cancellation-1hz-receipt.json"):
            old = live.read(receipts / name)["control"]["request_timing"]
            self.assertEqual((old["prompt_ids"], old["cached_ids"], old["new_ids"]), (1521, 1495, 26))
        old = live.read(receipts / "prefill-cancellation-receipt.json")
        self.assertEqual((old["retry_wire"]["usage"]["prompt_tokens"], old["retry"]["prefix"],
                          old["retry"]["prompt"]), (9193, 1495, 7698))

    def test_decode_receipts_require_exact_timings_and_real_content_boundary(self):
        binding = dict(scenario="decode", depth=4096, prompt_ids=[1512, 1522],
                       tape_sha256="8a40cf72d687ccccf73e8561bdbebb46ec5a0111a9d20daf9f972024ee869ab2")
        control = dict(self.row, prompt_ids=1522, new_ids=27, reasoning_ids=0)
        seed = dict(control, prompt_ids=1512, cached_ids=0, new_ids=1512, request_id="seed", generated_ids=2)
        canceled = dict(control, completed=False, request_id="b", generated_ids=33)
        retry = dict(control, request_id="c")
        turns = [dict(timing=row, wire=dict(content=n, reasoning=0, done=row["completed"]))
                 for row, n in zip((seed, control, canceled, retry), (1,384,32,384))]
        live.check_cancellation_receipts(binding, turns)
        for where, section, change in (
            (0, "timing", dict(prompt_ids=1511, new_ids=1511)),
            (1, "timing", dict(prompt_ids=1521, new_ids=26)),
            (2, "wire", dict(content=0, reasoning=32)),
            (2, "wire", dict(content=31)),
            (2, "wire", dict(done=True)),
            (2, "timing", dict(reasoning_ids=1)),
            (3, "wire", dict(content=0)),
        ):
            with self.subTest(where=where, section=section, change=change):
                bad = deepcopy(turns)
                bad[where][section].update(change)
                with self.assertRaises(ValueError):
                    live.check_cancellation_receipts(binding, bad)

    def test_decode_stream_counts_content_separately_from_reasoning(self):
        connection = MagicMock()
        response = connection.getresponse.return_value.__enter__.return_value
        response.status = 200
        deltas = [{"reasoning_content": "think"}] * 2 + [{"content": "word"}] * 32
        response.__iter__.return_value = [
            ("data: " + json.dumps({"id": "req", "choices": [{"delta": delta}]}) + "\n").encode()
            for delta in deltas
        ]
        with patch.object(live, "HTTPConnection", return_value=connection), patch.object(live, "reset") as reset:
            wire = live.stream(1, {}, live.monotonic() + 5, "decode", None, "owner")
        self.assertEqual((wire["content"], wire["reasoning"], wire["done"]), (32, 2, False))
        reset.assert_called_once_with(connection.sock)
        self.assertNotIn("Connection", connection.request.call_args.args[3])

    def test_injected_stream_preserves_fragmented_chunks(self):
        prefix = b": keep-alive\n\n"
        partial = TOOL_CUT
        connection = MagicMock()
        response = connection.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.chunked = True
        reads = iter(((prefix[:3], len(prefix) - 3), (prefix[3:], 0),
                      (partial[:6], len(partial) - 6 + 19), (partial[6:], 19)))

        def read1(_size):
            read = next(reads, None)
            if read is None:
                raise IncompleteRead(b"")
            fragment, response.chunk_left = read
            return fragment

        response.read1.side_effect = read1
        with patch.object(live, "HTTPConnection", return_value=connection):
            wire = live.stream(1, {}, live.monotonic() + 5, "tool", None, "owner")
        self.assertEqual(connection.request.call_args.args[3]["Connection"], "close")
        self.assertFalse(wire["done"])
        self.assertEqual(wire["cut"], dict(chunks=[prefix.hex()], partial=partial.hex(), outstanding=19))
        live.check_injected_cut("tool", dict(attempt=3, boundary="tool", written=len(partial)),
                                dict(wire=wire, timing=self.canceled))

    def test_http_response_retains_incomplete_chunk_bytes_at_eof(self):
        complete = b": keep-alive\n\n"
        partial = b'data: {"arguments":"{'
        header = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        data = f"{len(complete):x}\r\n".encode() + complete + b"\r\n"
        cut = f"{len(partial) + 12:x}\r\n".encode() + partial
        sock = MagicMock()
        sock.makefile.return_value = BytesIO(header + data + cut)
        with HTTPResponse(sock) as response:
            response.begin()
            self.assertEqual(live.read_cut(response, live.monotonic() + 5),
                             dict(chunks=[complete.hex()], partial=partial.hex(), outstanding=12))

    def test_injected_stream_rejects_timeout_and_missing_partial(self):
        for read, error in ((TimeoutError(), TimeoutError), (b"", ValueError),
                            (IncompleteRead(b""), ValueError)):
            with self.subTest(read=read):
                connection = MagicMock()
                response = connection.getresponse.return_value.__enter__.return_value
                response.status = 200
                response.chunked = True
                response.chunk_left = 0
                response.read1.side_effect = [read]
                with patch.object(live, "HTTPConnection", return_value=connection), self.assertRaises(error):
                    live.stream(1, {}, live.monotonic() + 5, "done", None, "owner")
                self.assertEqual(connection.request.call_args.args[3]["Connection"], "close")

        response.read1.side_effect = None
        response.read1.return_value = b"x"
        response.chunk_left = live.CUT_CAPTURE_LIMIT
        with patch.object(live, "HTTPConnection", return_value=connection), self.assertRaisesRegex(ValueError, "too large"):
            live.stream(1, {}, live.monotonic() + 5, "done", None, "owner")

    def test_replay_requires_exact_tool_and_done_cuts(self):
        finish = {"id": "b", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": None}
        totals = {"id": "b", "choices": [], "usage": {"completion_tokens": 384, "prompt_tokens": 1522,
                  "prompt_tokens_details": {"cached_tokens": 1495}, "total_tokens": 1906}}

        def event(message):
            return b"data: " + json.dumps(message).encode() + b"\n\n"

        done = event(finish) + event(totals)
        for boundary, partial, outstanding in (("tool", TOOL_CUT, 19), ("done", done, 14)):
            fault = dict(attempt=3, boundary=boundary, written=len(partial))
            wire = dict(done=False, cut=dict(chunks=[], partial=partial.hex(), outstanding=outstanding))
            record = dict(timing=dict(self.row, request_id="b", prompt_ids=1522, new_ids=27), wire=wire)
            live.check_injected_cut(boundary, fault, record)
            for change in (dict(attempt=2), dict(written=len(partial) - 1), dict(boundary="decode")):
                with self.assertRaises(ValueError):
                    live.check_injected_cut(boundary, fault | change, record)
            for change in (dict(outstanding=0), dict(outstanding=live.CUT_CAPTURE_LIMIT),
                           dict(partial=""), dict(chunks=[b"data: [DONE]\n\n".hex()])):
                with self.assertRaises(ValueError):
                    live.check_injected_cut(boundary, fault, record | {"wire": wire | {"cut": wire["cut"] | change}})
            tool_wrong = (TOOL_CUT[:-1] + b"[", TOOL_CUT.replace(b'"id":"b"', b'"id":"a"'),
                          TOOL_CUT.replace(b"call_b_0", b"call_a_0"), TOOL_CUT.replace(b"lookup", b"search"))
            for wrong in (tool_wrong if boundary == "tool" else
                          (event(finish), event(finish) + event(totals | {"usage": {}}), done[:-1])):
                bad = wire | {"cut": wire["cut"] | {"partial": wrong.hex()}}
                with self.assertRaises(ValueError):
                    live.check_injected_cut(boundary, fault | {"written": len(wrong)}, record | {"wire": bad})
            if boundary == "done":
                bad = wire | {"cut": wire["cut"] | {"outstanding": 15}}
                with self.assertRaises(ValueError):
                    live.check_injected_cut(boundary, fault, record | {"wire": bad})

    def test_prefill_cancellation_receipt_has_no_wire_response(self):
        binding = dict(scenario="prefill", depth=65536, prompt_ids=[1512, 9194],
                       tape_sha256="984d0fc731fe1007e2184dd1240b63ed617565efad83c884b99983ab48b80a87")
        control = dict(self.row, prompt_ids=9194, new_ids=7699, generated_ids=64)
        seed = dict(control, prompt_ids=1512, cached_ids=0, new_ids=1512, request_id="seed", generated_ids=2)
        canceled = dict(control, completed=False, request_id="b", generated_ids=1)
        retry = dict(control, request_id="c")
        empty = dict(content=0, reasoning=0, done=False, calls=[], usage=None, request_id=None)
        turns = [dict(timing=row, wire=deepcopy(empty)) for row in (seed,control,canceled,retry)]
        live.check_cancellation_receipts(binding, turns)
        for patch in (dict(content=1), dict(reasoning=1), dict(calls=[{}]), dict(usage={}),
                      dict(request_id="b"), dict(done=True), dict(content=False)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                bad = deepcopy(turns)
                bad[2]["wire"].update(patch)
                live.check_cancellation_receipts(binding, bad)

    def test_retry_identity(self):
        live.check_retry(self.row, self.canceled, self.retry, "decode")
        for key, value in (("completed", False), ("request_id", "a"), ("generated_ids", 383),
                           ("cached_ids", 0), ("generated_ids_sha256", "b" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                live.check_retry(self.row, self.canceled, dict(self.retry, **{key: value}), "decode")

    def test_missing_disconnect(self):
        for key, value in (("completed", True), ("generated_ids", 0), ("cached_ids", 1494)):
            with self.assertRaises(ValueError):
                live.check_retry(self.row, dict(self.canceled, **{key: value}), self.retry, "decode")

    def test_polls(self):
        events = [dict(client=c, poll=True, elapsedMs=n * 1000, host={"gpu": n // 2})
                  for c in ("terminal", "web") for n in range(10)]
        self.assertEqual(live.exposure(events, 1, True)["web"]["distinct_readings"], 5)
        for bad in (events[:10], [dict(e, host=None) for e in events],
                    [dict(e, elapsedMs=e["elapsedMs"] * 2) for e in events]):
            with self.assertRaises(ValueError):
                live.exposure(bad, 1, True)

    def test_pairing(self):
        cold = dict(self.row, cached_ids=0, prompt_ids=130688, new_ids=130688)
        warm = dict(self.row, cached_ids=130662, prompt_ids=130688)
        tape = [cold, warm]
        pairs = [dict(off=tape, on=deepcopy(tape)) for _ in range(4)]
        limits = dict.fromkeys(live.costs(tape), .03)
        live.compare(pairs, limits)
        for change in (dict(ttft_s=2), dict(generated_ids_sha256="c" * 64), dict(cached_ids=1)):
            bad = deepcopy(pairs)
            for pair in bad:
                pair["on"][1].update(change)
            with self.assertRaises(ValueError):
                live.compare(bad, limits)


    def test_tool_short_write_precedes_eos(self):
        live.check_retry(self.row, self.canceled, self.retry, "tool")
        with self.assertRaises(ValueError):
            live.check_retry(self.row, self.canceled, self.retry, "done")
        with self.assertRaises(ValueError):
            live.check_retry(self.row, dict(self.canceled, generated_ids=385), self.retry, "tool")

    def test_both_views_have_attempt_counts(self):
        frames = [dict(phase="failed", request=1, client=c, prefix=1495, prompt=26, output=33)
                  for c in live.CLIENTS]
        live.check_frames(frames, [self.canceled])
        with self.assertRaises(ValueError):
            live.check_frames(frames[:1], [self.canceled])
        frames[1]["output"] = 384
        with self.assertRaises(ValueError):
            live.check_frames(frames, [self.canceled])

    def test_no_poll_outage(self):
        events = [dict(client=c, poll=True, elapsedMs=n * 1000, host=None)
                  for c in live.CLIENTS for n in range(10)]
        live.exposure(events, 1, False)
        events.insert(2, dict(client="web", state="offline"))
        with self.assertRaises(ValueError):
            live.exposure(events, 1, False)

    def test_night_requires_resumed_ids(self):
        import night_sessions as night
        tool = dict(self.row, prompt_ids=130200, cached_ids=130174, generated_ids=24)
        rows = [dict(tool, request_id=str(i)) for i in range(3)]
        rows.extend(dict(r, prompt_ids=130200, cached_ids=130174)
                    for r in (self.row, self.canceled, self.retry))
        night.verify_sample(131072, rows)
        for index, patch in [(2, dict(generated_ids_sha256="f" * 64)), (1, dict(cached_ids=0)),
                             (4, dict(completed=True)), (5, dict(prompt_ids=100))]:
            bad = deepcopy(rows)
            bad[index].update(patch)
            with self.assertRaises(ValueError):
                night.verify_sample(131072, bad)

    def test_persistent_night_windows(self):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        import night_sessions as night

        runtime = Mock()
        runtime.server.return_value = nullcontext(1234)
        prepared = night.tape(131072, lambda messages, tools: range(130200))
        requests = []
        corrupt = False

        def reply(_, folder, port, body, number, session, boundary=None, key=None):
            requests.append((session, key, boundary))
            return dict(self.row, cached_ids=130174 if number > 1 else 0,
                        new_ids=26 if number > 1 else 130200, prompt_ids=130200,
                        request_id=str(number), completed=boundary is None,
                        generated_ids_sha256=("f" if corrupt and number == 13 else "a") * 64,
                        generated_ids=33 if boundary else 384)

        with TemporaryDirectory() as directory, patch.object(night, "turn", reply), \
                patch.object(night, "policy"), patch.object(night, "memory", return_value={}):
            out = Path(directory)
            (out / "131072").mkdir()
            night.write(out / "131072/launch.json", {"pid": 123})
            log = out / "131072/server.log"
            log.write_text('{"prefill_retry":true}\n')
            night.collect(runtime, 131072, out, prepared, {})
            runtime.server.assert_called_once()
            report = night.read(out / "131072.json")
            self.assertEqual([len(report[k]) for k in ("early", "late")], [3, 3])
            self.assertEqual(len(requests), 43)
            for i in range(1, 43, 6):
                self.assertEqual(requests[i:i+3], [("A", "oak", None), ("B", "ash", None), ("A", "oak", None)])
                self.assertEqual(requests[i+4], ("A", None, "decode"))
            corrupt = True
            with self.assertRaisesRegex(ValueError, "Retry differs"):
                night.collect(runtime, 131072, out, prepared, {})
            status = night.read(out / "status.json")
            self.assertEqual((status["last_attempted_turn"], status["last_completed_turn"],
                              status["last_successful_turn"]), (13, 13, 7))

    def test_server_retry_or_timeout(self):
        import night_sessions as night
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            for line in ("prefill retry {}", "cpu timeout", "job timed out", "retrying prompt"):
                path.write_text(line)
                with self.assertRaises(ValueError):
                    night.clean_server_log(path)

    def test_live_control_is_independent_and_uses_the_same_tape(self):
        control = dict(source_sha="a"*40, build_sha256="a"*64, depth=131072,
                       scenario="overhead", tape_sha256="d"*64, inputs_sha256="f"*64)
        candidate = dict(control, source_sha="b"*40, build_sha256="c"*64)
        live.same_tape(control, candidate, "a"*40)
        for wrong in [dict(depth=4096), dict(tape_sha256="a"*64), dict(inputs_sha256="e"*64),
                      dict(build_sha256="a"*64), dict(source_sha="a"*40)]:
            with self.assertRaises(ValueError):
                live.same_tape(control, candidate | wrong, "a"*40)
        with self.assertRaises(ValueError):
            live.same_tape(candidate, candidate, "a"*40)
