"""Offline controls for the Windows regression evidence gate."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from http_cases import CODE, FILLER, RECEIPT, TAGS, request
import validate


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def with_sse(row):
    row.update(id="chatcmpl-local", request_wall_s=row["semantic_ttft_s"] + 1)
    row["request"].update(stream=True, stream_options={"include_usage": True})
    reply = row["reply"]
    message = reply["message"]
    delta = {"content": message["content"]}
    if "tool_calls" in message:
        delta = {"tool_calls": [{"index": i} | call for i, call in enumerate(message["tool_calls"])]}

    def choice(delta, finish=None):
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "usage": None}

    def frame(data, elapsed):
        return [{"line": data + "\n", "elapsed_s": elapsed - 0.01}, {"line": "\n", "elapsed_s": elapsed}]

    ttft = row["semantic_ttft_s"]
    row["raw_events"] = []
    for offset, payload in ((-0.1, choice({"role": "assistant"})), (0, choice(delta)),
                            (0.1, choice({}, reply["finish_reason"])), (0.2, {"choices": [], "usage": row["usage"]})):
        event = {"id": row["id"], "model": row["model"]} | payload
        row["raw_events"].extend(frame("data: " + json.dumps(event), ttft + offset))
    row["raw_events"].extend(frame("data: [DONE]", ttft + 0.3))
    row["keepalive_events"] = frame(": keep-alive", ttft - 0.05)
    return row


class RegressionEvidenceTest(unittest.TestCase):
    source_sha = "a" * 40

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.report = self.root / "report"
        self.profile = self.root / "default.qprof"
        self.profile.write_bytes(b"profile")
        self.build = self.root / "build.json"
        self.reference = self.root / "reference.json"
        names = (
            "qwenstein.exe", "qwenstein-tests.exe", "qwenstein_backend.dll", "qwenstein_ggml.dll",
            "cublas64_13.dll", "cublaslt64_13.dll", "cudart64_13.dll",
        )
        files = {}
        for name in names:
            path = self.root / "bin" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(name.encode())
            files[name] = {"path": str(path), "sha256": digest(path.read_bytes())}
        manifest = {
            "source_sha": self.source_sha,
            "profile_sha256": digest(self.profile.read_bytes()),
            "features": ["runtime"],
            "rustflags": None,
            "cargo_encoded_rustflags": None,
            "settings": {},
            "toolchain": {key: "1" for key in ("rustc", "cargo", "msvc", "cmake", "cuda", "driver", "python")},
            "files": files,
        }
        write(self.build, manifest)
        self.lock = self.root / "inputs.lock.json"
        entries = []

        def pin(name, purpose, content=b"input"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            entries.append({"path": name, "purpose": purpose, "size": len(content), "sha256": digest(content)})
            return str(path)

        shards = [pin(f"weights/{index}.gguf", "GGUF weights", bytes([index])) for index in (1, 2)]
        self.profile = Path(pin("profiles/default.qprof", "Profile", b"profile"))
        corpus = pin("tests/quality/kld/corpus.json", "Quick")
        ref = str(self.root / "ref_cpu")
        for subset in ("code", "tools", "prose_ru"):
            pin(f"ref_cpu/{subset}/0.bin", "Full KLD CPU logits")
        tapes = {str(depth): pin(f"tapes/fixed-{depth}-2048.json", "Tape", str(depth).encode())
                 for depth in (65536, 131072, 262144)}
        fixture = {"request": request([{"role": "user", "content": "Lookup"}]), "sha256": "f" * 64, "n": 1}
        self.fixture = fixture
        g9 = pin("g9-input-131072/chain.json", "Tool story", json.dumps(fixture).encode())
        write(self.lock, {"files": entries})
        driver = str(Path(__file__).resolve().with_name("run.py"))
        run_cmd = [sys.executable, "-I", "-O", "-B", driver, str(self.report), "--build-manifest", str(self.build),
                   "--source-sha", self.source_sha, "--inputs-root", str(self.root), "--inputs-lock", str(self.lock)]
        self.run = {"source_sha": self.source_sha, "mode": "full", "exit": 0,
                    "host_launched": False, "command": run_cmd, "inputs_root": str(self.root),
                    "command_cwd": str(self.root), "options": {"out": str(self.report), "source_sha": self.source_sha,
                    "inputs_root": str(self.root), "inputs_lock": str(self.lock), "build_manifest": str(self.build)},
                    "inputs": {"profile": str(self.profile), "shards": shards, "corpus": corpus,
                               "cpu_reference": ref, "tapes": tapes, "g9": g9}}
        self.test_env = {"QWEN_SHARD1": shards[0], "QWEN_SHARD2": shards[1], "QWENSTEIN_ENGINE_BARE_BOOLEAN": "0",
                         "QWEN_QUICK": corpus, "QWEN_QUICK_PROFILE": str(self.profile), "QWEN_QUICK_REF": ref}
        write(self.report / "run.json", self.run)
        self.server = {name: file["sha256"] for name, file in files.items() if name != "qwenstein-tests.exe"}
        self.tests = {name: file["sha256"] for name, file in files.items() if name != "qwenstein.exe"}
        write(self.report / "runtime.json", {"server": self.server, "tests": self.tests})
        fixed = {"first": 0, "predictions": [1] * 2048, "logits": ["2020"] * 16,
                 "warm": [2], "cursor": 10}
        identity = digest(json.dumps(fixed, sort_keys=True, separators=(",", ":")).encode())
        self.reference_values = {}
        self.fixed = fixed | {"prefill_s": 1.0, "decode_s": 2.0}
        for depth, slots, arms in ((131072, [581, 1644, 558], "AB"),
                                   (262144, [392, 1194, 424], "AB"),
                                   (65536, [672, 1872, 625], "B")):
            for arm in arms:
                folder = f"tape-{depth}" if depth == 65536 else f"tape-{depth}-{arm}"
                session = {"capacity": depth, "fitted": arm == "B", "hc0": False, "slots": slots,
                           "geometry": {"mode": "fixed", "level": "primary"}}
                self.write_test_receipt(folder, "runtime::engine::gates::gate_fixed",
                                  f"gate_session {json.dumps(session)}\ngate_fixed {json.dumps(self.fixed)}\n",
                                  extra={"QWEN_TAPE": tapes[str(depth)], "QWEN_CAPACITY": str(depth),
                                         "QWEN_ARM": arm, "QWEN_ADMIT": str(self.report / folder / "admit")})
            self.reference_values[f"fixed-{depth}"] = identity
        quick = self.report / "quick-4096"
        self.write_test_receipt(quick.name, "runtime::kld::server_quick_4k")
        write(quick / "report.json", {"status": "PASS", "count": 5952, "decode_tps": [60.0] * 3,
                                      "slots_per_pool": [782, 2130, 730]})
        positions = b"{}\n" * 5952
        (quick / "positions.jsonl").write_bytes(positions)
        self.reference_values[quick.name] = digest(positions)
        write(self.reference, self.reference_values)
        self.trusted_reference = self.root / "pinned-reference.json"
        write(self.trusted_reference, self.reference_values)
        write(self.report / "observed-hashes.json", self.reference_values)
        ordered = ("fixed-131072", "fixed-262144", "quick-4096", "fixed-65536",
                   "g9-short", "headerless-and-switch", "disk-restart", "gpu-window")
        self.results = [{"gate": name, "pass": True, "result": self.reference_values.get(name, True)}
                        for name in ordered]
        self.results[-1]["elapsed_s"] = 1000
        write(self.report / "results.json", self.results)
        write(self.report / "policy-65536.json",
              {"runtime": self.server, "policy": {"source": "automatic", "capacity": 65536,
                                                   "fitted": True, "hc0": False, "slots_per_pool": [672, 1872, 625],
                                                   "geometry": {"mode": "fixed", "level": "primary"}}})
        for folder in ("g9", "headerless-default", "cache-switch", "warm-control", "before-restart", "after-restart"):
            write(self.report / folder / "loaded.json", self.server)
        body = deepcopy(fixture["request"])
        body.update(stream=True, stream_options={"include_usage": True})
        def g9_turn(reply):
            return {"http_status": 200, "request": deepcopy(body), "semantic_ttft_s": 1, "reply": reply,
                    "model": "qwen4-local", "usage": {"prompt_tokens": 1, "total_tokens": 2, "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 0}}, "expected_prompt_ids": 1, "prompt_sha256": fixture["sha256"]}
        def call(name, fields, identity, output):
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": identity, "type": "function", "function": {
                "name": name, "arguments": json.dumps(fields)}}]}
            row = g9_turn({"finish_reason": "tool_calls", "message": message})
            body["messages"].extend([message, {"role": "tool", "tool_call_id": identity, "content": output}])
            return row
        first = call("registry_tags", TAGS, "1", FILLER * 23 + f"Registry verification passed. New receipt: {RECEIPT}.")
        second = call("confirm_registry", {"receipt": RECEIPT}, "2", CODE)
        final = g9_turn({"finish_reason": "stop", "message": {"role": "assistant", "content":
                         "def adjusted_count(count, damaged, replacements):\n    return count - damaged + replacements"}})
        write(self.report / "g9-turns.json", {"pass": True, "turns": [first, second, final]})
        def turn(total, cached):
            return {"http_status": 200, "semantic_ttft_s": 1,
                    "model": "qwen4-local", "request": request([]),
                    "reply": {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"},
                    "usage": {"total_tokens": total, "prompt_tokens": total-1, "completion_tokens": 1,
                              "prompt_tokens_details": {"cached_tokens": cached}}}
        write(self.report / "headerless-default-turns.json", [turn(1, 0), turn(2, 1)])
        write(self.report / "cache-switch-turns.json", [turn(1, 0), turn(2, 1), turn(1, 0), turn(3, 2)])
        policy = {"capacity": 4096, "fitted": True, "hc0": False, "slots_per_pool": [782, 2130, 730],
                  "geometry": {"mode": "fixed", "level": "primary"}}
        (self.report / "headerless-default/server.log").write_text(
            "qwenstein server policy " + json.dumps(policy), encoding="utf-8")
        write(self.report / "disk-restart.json", {"equal": True, "system_end": 1352, "new_cached": 1352,
                                                 "restart_floor": 101345, "restart_cached": 101345,
                                                 "disk_sources": 2, "restart_ttft_s": 1.4, "warm_ttft_s": 0.2})
        reply = {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
        primed = turn(101345, 0) | {"request": request([]) | {"tag": "prime"}, "reply": reply}
        warm = turn(101370, 101345) | {"request": request([]) | {"tag": "resume"}, "reply": reply, "semantic_ttft_s": 0.2}
        resumed = warm | {"semantic_ttft_s": 1.4}
        write(self.report / "restart-turns.json", {"cold_control": primed, "primed": primed,
              "warm_control": warm, "resumed": resumed, "shared": turn(1360, 1352),
              "side": turn(20000, 0), "returned": turn(101395, 101370)})
        (self.report / "after-restart/server.log").write_text("\n".join(
            "qwenstein request timing " + json.dumps({"completed": True, "cache_source": "disk", "cached_ids": ids})
            for ids in (1352, 101345)), encoding="utf-8")
        for name in ("before-restart", "after-restart"):
            write(self.report / name / "shutdown.json", {"graceful": True, "exit": 0})

        self.control_data = self.prepare_control()

    def write_sse(self):
        for filename in ("g9-turns.json", "headerless-default-turns.json", "cache-switch-turns.json", "restart-turns.json"):
            path = self.report / filename
            record = validate.read(path)
            rows = record["turns"] if filename == "g9-turns.json" else record
            for row in rows.values() if isinstance(rows, dict) else rows:
                with_sse(row)
            write(path, record)

    def write_test_receipt(self, folder, name, output="", extra=None):
        directory = self.report / folder
        write(directory / "receipt.json", {"command": [str(self.root / "bin/qwenstein-tests.exe"), name,
                                                         "--exact", "--ignored", "--nocapture", "--test-threads=1"],
                                           "environment": self.test_env | (extra or {}),
                                           "exit": 0, "loaded_sha256": self.tests})
        logfile = f"running 1 test\ntest {name} ... {output}ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n"
        (directory / "run.log").write_text(logfile, encoding="utf-8")

    def verify(self):
        with (patch.object(validate, "REFERENCE", self.trusted_reference),
              patch.object(validate, "REFERENCE_SHA", validate.digest(self.trusted_reference)),
              patch.object(validate, "LOCK", self.lock)):
            return validate.verify(self.report, self.build, self.source_sha, self.reference, self.profile, self.lock, "c"*40)

    def test_complete_report(self):
        self.verify()

    def prepare_control(self):
        from inputs import generated_tapes
        self.write_sse()
        control = self.root / "control.json"
        build = validate.read(self.build)
        build["source_sha"] = "c"*40
        for image in build["files"].values():
            original = Path(image["path"])
            path = self.root / "control" / original.name
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(original, path)
            image["path"] = str(path)
        write(control, build)
        self.run["mode"] = "corpus"
        self.run["command"] += ["--control-manifest", str(control), "--control-sha", "c"*40]
        self.run["options"]["control_sha"] = "c"*40
        self.run["options"]["control_manifest"] = str(control)
        write(self.report / "run.json", self.run)
        corpus = Path(self.run["inputs"]["corpus"])
        shutil.copyfile(Path(validate.__file__).parents[1] / "quality/kld/corpus.json", corpus)
        lock = validate.read(self.lock)
        pin, = [e for e in lock["files"] if e["purpose"] == "Quick"]
        pin.update(size=corpus.stat().st_size, sha256=validate.digest(corpus))
        write(self.lock, lock)
        for depth, raw in generated_tapes(corpus).items():
            tape = Path(self.run["inputs"]["tapes"][str(depth)])
            tape.write_bytes(raw)
            name = f"tape-{depth}" + ("-B" if depth != 65536 else "")
            folder = self.report / "control" / name
            shutil.copytree(self.report / name, folder)
            receipt = validate.read(folder / "receipt.json")
            receipt["command"][0] = build["files"][validate.TESTS]["path"]
            receipt["environment"]["QWEN_ADMIT"] = str(folder / "admit")
            write(folder / "receipt.json", receipt)
        return control, build, folder, tape, raw

    def test_corpus_run_requires_verified_control_and_reproducible_tapes(self):
        control, build, folder, tape, raw = self.control_data
        with patch.object(validate, "LOCK", self.lock):
            self.verify()
            record = self.report / "g9-turns.json"
            original = record.read_bytes()
            changed = validate.read(record)
            changed["turns"][0]["model"] = "wrong"
            write(record, changed)
            with self.assertRaisesRegex(ValueError, "Chat .*model"):
                self.verify()
            record.write_bytes(original)
            tape.write_bytes(b"forged")
            with self.assertRaisesRegex(ValueError, "corpus tape"):
                self.verify()
            tape.write_bytes(raw)
            log = folder / "run.log"
            log.write_text(log.read_text().replace('"first": 0', '"first": 7'))
            with self.assertRaisesRegex(ValueError, "digests"):
                self.verify()
            build["source_sha"] = self.source_sha
            write(control, build)
            with self.assertRaisesRegex(ValueError, "source SHA"):
                self.verify()

    def test_corpus_turns_bind_raw_sse_to_committed_summaries(self):
        import http_cases
        self.write_sse()
        files = validate.read(self.build)["files"]
        cases = [
            ("g9-turns.json", "turns", {"raw_events": []}, "missing Chat DONE"),
            ("headerless-default-turns.json", None, {"id": "forged"}, "Chat .*id"),
            ("cache-switch-turns.json", None, {"semantic_ttft_s": 0.5}, "Chat .*semantic_ttft"),
            ("restart-turns.json", "shared", {"request_wall_s": 0.9}, "SSE clock"),
            ("restart-turns.json", "shared", {"reply": {"message": {"content": "forged"}}}, "Chat .*reply"),
        ]
        for filename, key, changes, message in cases:
            with self.subTest(filename=filename, changes=changes):
                path = self.report / filename
                original = path.read_bytes()
                record = validate.read(path)
                turn = record[key] if key else record
                if isinstance(turn, list):
                    turn = turn[0]
                turn.update(changes)
                write(path, record)
                with self.assertRaisesRegex(ValueError, message):
                    validate.verify_turns(self.report, files, self.fixture, http_cases)
                path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "Frozen G9 initial ID count"):
            validate.verify_turns(self.report, files, self.fixture | {"n": 2}, http_cases)

    def test_corpus_rejects_truncated_or_extra_sse_and_changed_cached_usage(self):
        import http_cases
        self.write_sse()
        files = validate.read(self.build)["files"]
        path = self.report / "headerless-default-turns.json"
        original = path.read_bytes()
        for issue, message in (("missing DONE", "missing Chat DONE"), ("extra DONE", "Chat data after DONE"),
                               ("changed cache", "Chat SSE disagrees with recorded usage")):
            with self.subTest(issue=issue):
                rows = json.loads(original)
                row = rows[1]
                raw = row["raw_events"]
                if issue == "missing DONE":
                    del raw[-2:]
                elif issue == "extra DONE":
                    raw.extend([{"line": "data: [DONE]\n", "elapsed_s": 1.4}, {"line": "\n", "elapsed_s": 1.41}])
                else:
                    row["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
                write(path, rows)
                with self.assertRaisesRegex(ValueError, message):
                    validate.verify_turns(self.report, files, self.fixture, http_cases)

    def test_missing_reordered_or_duplicate_result(self):
        for rows in (self.results[:3] + self.results[4:], self.results[1:] + self.results[:1],
                     self.results[:3] + self.results[2:]):
            with self.subTest(rows=[row["gate"] for row in rows]):
                write(self.report / "results.json", rows)
                with self.assertRaisesRegex(ValueError, "eight ordered"):
                    self.verify()

    def test_wrong_or_extra_digest(self):
        for patch in ({"fixed-65536": "0" * 64}, {"extra": "0" * 64}):
            with self.subTest(patch=patch):
                write(self.report / "observed-hashes.json", self.reference_values | patch)
                with self.assertRaisesRegex(ValueError, "digests"):
                    self.verify()

    def test_changed_reference_cannot_bless_a_changed_result(self):
        changed = self.reference_values | {"fixed-65536": "0" * 64}
        write(self.reference, changed)
        write(self.report / "observed-hashes.json", changed)
        with self.assertRaisesRegex(ValueError, "pinned regression oracle"):
            self.verify()

    def test_experiment_flag_swapped_tape_or_profile(self):
        path = self.report / "tape-131072-A/receipt.json"
        receipt = json.loads(path.read_bytes())
        for env in ({"QWEN_ON_DEMAND": "1"}, {"QWEN_QUICK_PROFILE": str(self.root / "other.qprof")},
                    {"QWEN_TAPE": self.run["inputs"]["tapes"]["262144"]}):
            with self.subTest(env=env):
                write(path, receipt | {"environment": receipt["environment"] | env})
                with self.assertRaisesRegex(ValueError, "input environment differs"):
                    self.verify()

    def test_run_command_rejects_archived_driver_before_path_resolution(self):
        command = self.run["command"].copy()
        command[4] = str(self.root / "benchmarks" / "legacy" / "regress.py")
        receipt = self.report / "run.json"
        write(receipt, {"command": command})
        with self.assertRaisesRegex(ValueError, "archived reports"):
            self.verify()
        receipt.unlink()
        with self.assertRaisesRegex(ValueError, "archived reports"):
            self.verify()

    def test_run_command_rejects_swapped_distribution(self):
        build = str(self.root / "other-build.json")
        command = [build if arg == str(self.build) else arg for arg in self.run["command"]]
        write(self.report / "run.json", self.run | {"command": command})
        with self.assertRaisesRegex(ValueError, "Run command paths"):
            self.verify()

    def test_actual_command_may_use_the_registered_default_lock(self):
        driver = self.root / "tests/regression/run.py"
        driver.parent.mkdir(parents=True)
        driver.touch()
        command = self.run["command"].copy()
        i = command.index("--inputs-lock")
        del command[i:i+2]
        command[4] = str(driver)
        write(self.report / "run.json", self.run | {"command": command})
        self.verify()

    def test_disk_aggregate_cannot_hide_changed_continuation(self):
        path = self.report / "restart-turns.json"
        record = json.loads(path.read_bytes())
        record["resumed"]["reply"]["message"]["content"] = "Incorrect"
        with_sse(record["resumed"])
        write(path, record)
        with self.assertRaisesRegex(ValueError, "changed the continued request or response"):
            self.verify()

    def test_disk_aggregate_cannot_hide_missing_disk_hit(self):
        path = self.report / "after-restart/server.log"
        lines = path.read_text().splitlines()
        path.write_text(lines[0], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "server log disagrees"):
            self.verify()

    def test_g9_must_prove_the_tool_chain_even_after_three_successful_http_statuses(self):
        path = self.report / "g9-turns.json"
        record = json.loads(path.read_bytes())
        record["turns"][2]["request"]["messages"][-1]["tool_call_id"] = "other"
        write(path, record)
        with self.assertRaisesRegex(ValueError, "G9 turn differs"):
            self.verify()

    def test_native_qsa_distribution(self):
        manifest = validate.read(self.build)
        files = manifest["files"]
        old = files.pop("cublas64_13.dll")
        with self.assertRaises(ValueError):
            validate.verify_build(manifest, self.source_sha, self.profile)
        manifest["qsa_backend"] = "native"
        with self.assertRaises(ValueError):
            validate.verify_build(manifest, self.source_sha, self.profile)
        Path(old["path"]).unlink()
        extra = files.pop("cublaslt64_13.dll")
        with patch.object(validate, "native_revision", return_value=True):
            with self.assertRaises(ValueError):
                validate.verify_build(manifest, self.source_sha, self.profile)
            Path(extra["path"]).unlink()
            checked = validate.verify_build(manifest, self.source_sha, self.profile)
            loaded = {k: v["sha256"] for k, v in checked.items() if k != validate.TESTS}
            loaded.pop("cudart64_13.dll")  # The backend can link the CUDA runtime statically.
            validate.verify_loaded(checked, loaded, validate.SERVER, "native")
            with self.assertRaises(ValueError):
                validate.verify_loaded(checked, loaded | {"cublas64_13.dll": old["sha256"]}, validate.SERVER, "native")
            runtime = files.pop("cudart64_13.dll")
            with self.assertRaises(ValueError):
                validate.verify_build(manifest, self.source_sha, self.profile)
            files["cudart64_13.dll"] = runtime
            files["cudart64_13.dll"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                validate.verify_build(manifest, self.source_sha, self.profile)

    def test_native_qsa_loaded_modules(self):
        from runtime import Runtime, binding
        from time import monotonic
        manifest = validate.read(self.build)
        manifest["qsa_backend"] = "native"
        for name in ("cublas64_13.dll", "cublaslt64_13.dll"):
            Path(manifest["files"].pop(name)["path"]).unlink()
        with patch.object(validate, "native_revision", return_value=True):
            files = validate.verify_build(manifest, self.source_sha, self.profile)
        runtime = Runtime(files, [], self.root, monotonic() + 10)
        expected = runtime.expected(validate.SERVER)
        exe = runtime.images[validate.SERVER]
        modules = [files[name]["path"] for name in expected]
        with patch("runtime.subprocess.run") as run:
            run.return_value.stdout = "\n".join(modules)
            self.assertEqual(binding(1, exe, expected, monotonic() + 5), expected)
            for name in ("cuBLAS64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"):
                run.return_value.stdout = "\n".join(modules + [str(self.root / "foreign" / name)])
                with self.assertRaises(ValueError):
                    binding(1, exe, expected, monotonic() + 5)

    def test_changed_binary(self):
        (self.root / "bin/qwenstein.exe").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "binary digest"):
            self.verify()

    def test_wrong_build_sha(self):
        with self.assertRaisesRegex(ValueError, "source SHA"):
            validate.verify(self.report, self.build, "c" * 40, self.reference, self.profile)

    def test_loaded_different_binary(self):
        write(self.report / "warm-control/loaded.json", self.server | {"qwenstein.exe": "0" * 64})
        with self.assertRaisesRegex(ValueError, "loaded modules"):
            self.verify()

    def test_host_helper_uses_the_registered_distribution(self):
        path = self.root / "bin/qwenstein-host.exe"
        path.write_bytes(b"host")
        sha = digest(path.read_bytes())
        build = json.loads(self.build.read_bytes())
        build["files"][path.name] = {"path": str(path), "sha256": sha}
        write(self.build, build)
        write(self.report / "run.json", self.run | {"host_launched": True})
        host = {"exit": 0, "path": str(path), "sha256": sha}
        write(self.report / "host.json", host)
        self.verify()
        write(self.report / "host.json", host | {"path": str(self.root / "other/qwenstein-host.exe")})
        with self.assertRaisesRegex(ValueError, "host helper identity"):
            self.verify()

    def test_missing_metrics(self):
        write(self.report / "quick-4096/report.json", {"status": "PASS", "count": 5952})
        with self.assertRaisesRegex(ValueError, "decode_tps"):
            self.verify()

    def test_timeout_or_truthy_pass(self):
        for patch in ({"elapsed_s": 2100.01}, {"pass": 1}):
            with self.subTest(patch=patch):
                write(self.report / "results.json", [*self.results[:-1], self.results[-1] | patch])
                with self.assertRaises(ValueError):
                    self.verify()

    def test_empty_selection(self):
        (self.report / "quick-4096/run.log").write_text("running 0 tests\n")
        with self.assertRaisesRegex(ValueError, "exactly one test"):
            self.verify()

    def test_fixed_tape_change_is_detected_from_log_bytes(self):
        path = self.report / "tape-131072-A/run.log"
        path.write_text(path.read_text().replace('"first": 0', '"first": 7'))
        with self.assertRaisesRegex(ValueError, "tape digest"):
            self.verify()

    def portable_command(self):
        portable = self.root / "tests/regression"
        portable.mkdir(parents=True)
        for name in ("validate.py", "inputs.py", "runtime.py", "http_cases.py"):
            shutil.copyfile(Path(validate.__file__).with_name(name), portable / name)
        shutil.copyfile(self.trusted_reference, portable / "reference.json")
        return [sys.executable, "-I", "-O", "-B", str(portable / "validate.py"), str(self.report),
                "--build-manifest", str(self.build), "--source-sha", self.source_sha,
                "--control-sha", "c"*40, "--reference", str(self.reference),
                "--profile", str(self.profile), "--inputs-lock", str(self.lock)]

    def test_isolated_cli_validates_complete_report(self):
        command = self.portable_command()
        # Bind only the temporary validator to the synthetic control used by this test.
        script = self.root / "tests/regression/validate.py"
        source = script.read_text(encoding="utf-8")
        script.write_text(source.replace(validate.REFERENCE_SHA, validate.digest(self.trusted_reference)),
                          encoding="utf-8")
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Eight regression results", result.stdout)

    def test_diagnostic_mode_cannot_pass_with_assertions_disabled(self):
        command = self.portable_command()
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unregistered regression digests", result.stderr)
        for patch in ({"mode": "full"}, {"mode": "diagnostic"}, {"command": ["run.py", "--record-reference"]}, {"exit": 124}):
            with self.subTest(patch=patch):
                write(self.report / "run.json", self.run | patch)
                result = subprocess.run(command, capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("full regression run", result.stderr)



    def test_production_rejects_test_only_builds(self):
        manifest = validate.read(self.build)
        for change in (dict(test_patch_sha256="f"*64), dict(product_source_sha="b"*40)):
            with self.assertRaises(ValueError):
                validate.verify_build(manifest | change, self.source_sha, self.profile)


if __name__ == "__main__":
    unittest.main()
