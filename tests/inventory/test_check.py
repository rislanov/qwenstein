import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check


class InventoryTests(unittest.TestCase):
    def test_model_registrations(self):
        manifest = check.index([["lib", name, level, "local", "pass", "ignored"]
                                for name, level in zip("abc", "123")])
        cases = [{"name": n, "level": i} for i, n in enumerate("abc", 1)]
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan"
            plan.write_text(json.dumps({"cases": cases}))
            check.registrations(manifest, plan)
            for invalid in (cases[1:], cases + cases[:1], cases + [{"name": "old", "level": 3}],
                            cases[:2] + [dict(cases[2], level=2)], [dict(cases[0], path="extra"), *cases[1:]]):
                plan.write_text(json.dumps({"cases": invalid}))
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    check.registrations(manifest, plan)
            plan.write_text('{"cases":[],"cases":[]}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check.registrations(manifest, plan)

    def test_offline_rejects_stale_registration_before_discovery(self):
        manifest = check.load(check.HERE / "manifest.csv")
        manifest["lib", "stale_level1_registration"] = ("1", "local", "pass", "ignored")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(check.subprocess, "check_output",
                         side_effect=AssertionError("offline test discovery started")),
            self.assertRaisesRegex(ValueError, "missing .*stale_level1_registration"),
        ):
            check.offline(manifest, Path(tmp))

    def test_exact_selection(self):
        check.exact(["a", "b"], ["b", "a"])
        for names in ([], ["a"], ["a", "b", "b"], ["a", "b", "c"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                check.exact(["a", "b"], names)
        with self.assertRaises(ValueError):
            check.exact([], [])

    def test_reject_invalid_outcome(self):
        check.results(["a"], [["a", "pass", 0.1]])
        for row in (["a", "skip", 1], ["a", "fail", 1], ["a", "pass", -1],
                    ["a", "pass", True], ["a", "pass", float("nan")]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                check.results(["a"], [row])

    def test_ignore_drift(self):
        listing = "a: test\nb: test\n\n2 tests, 0 benchmarks"
        check.rust_lists({"a": False, "b": True}, listing, "b: test\n1 test, 0 benchmarks")
        for ignored in ("", "a: test\n1 test, 0 benchmarks", "b: test\nb: test\n2 tests, 0 benchmarks"):
            with self.assertRaises(ValueError):
                check.rust_lists({"a": False, "b": True}, listing, ignored)

    def test_duplicate_or_unclassified(self):
        row = ["lib", "a", "0", "local", "pass", "ordinary"]
        for rows in ([row, row], [row[:2] + [""] + row[3:]], [row[:-1] + ["unknown"]]):
            with self.assertRaises(ValueError):
                check.index(rows)

    def test_node_skip(self):
        with self.assertRaises(ValueError):
            check.results(["x"], check.tap("ok 1 - x # SKIP\n  duration_ms: 1"))

    def test_rust_summary(self):
        for report in ("", "running 0 tests", "test a ... ignored", "test b ... ok",
                       "test a ... ok\ntest a ... ok"):
            with self.assertRaises(ValueError):
                check.rust_pass("a", report)
        check.rust_pass("a", "running 1 test\ntest a ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.00s")

    def test_missing_ignored_list(self):
        with self.assertRaises(ValueError):
            check.rust_lists({"a": False}, "a: test\n1 test, 0 benchmarks", "")

    def rust_fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        manifest = {(target, "a"): ("0", "local", "pass", "ordinary") for target in check.RUST}
        rows = []
        for target in check.ARTIFACTS.values():
            kind, name = target.split("-", 1)
            rows.append(dict(reason="compiler-artifact", target=dict(kind=[kind], name=name),
                             executable=target, profile=dict(test=True),
                             features=["chat-http", "ggml-cpu", "runtime"]))
            empty = "0 tests, 0 benchmarks"
            listing = "a: test\n1 test, 0 benchmarks"
            (directory / (target + ".list")).write_text(listing)
            (directory / (target + ".ignored.list")).write_text(empty)
        return directory, manifest, rows

    @patch.object(check.sys, "platform", "win32")
    def test_cargo_requires_one_final_success(self):
        directory, manifest, rows = self.rust_fixture()
        build = directory / "build.jsonl"
        ok = dict(reason="build-finished", success=True)
        with patch.object(check.subprocess, "check_output") as run:
            for tail in ([], [dict(ok, success=False)], [dict(ok, success=1)], [ok, ok], [ok, {}]):
                build.write_text("\n".join(map(json.dumps, rows + tail)))
                with self.subTest(tail=tail), self.assertRaises(ValueError):
                    check.rust(manifest, directory, build, False)
                run.assert_not_called()
            build.write_text("\n".join(map(json.dumps, rows + [ok])))
            run.side_effect = lambda cmd, **kwargs: (directory / (
                cmd[0] + (".ignored.list" if "--ignored" in cmd else ".list"))).read_text()
            check.rust(manifest, directory, build, False)
            self.assertEqual(run.call_count, 2 * len(rows))
