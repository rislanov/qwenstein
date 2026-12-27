"""Small controls for the Full KLD runner, without model or GPU access."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import tempfile
import unittest

import full_kld as k


class FullTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.corpus = {"score_from": 1023, "sets": {"code": [[0] * 2049]}}
        self.ref = self.root / "code" / "0.bin"
        self.ref.parent.mkdir()
        row = bytearray(1540)
        struct.pack_into("<ee", row, 1028, 3, 1)
        self.ref.write_bytes(struct.pack("<4sII", b"QKL2", 1026, 256) + row * 1026)
        self.rows = [dict(set="code", sequence=0, pos=i, kld=.01, top1=1, top5=.8, margin=2)
                     for i in range(1023, 2049)]
        self.limits = dict(mean_max=.05, p99_max=.1, p999_max=.2, top1_min=.9,
                           sets_mean_max={"code": .04}, late_to_early_mean_max=2,
                           conf_tau=2, conf_top1_min=.95, baseline=dict(mean=.02, p99=.03, top1=.99))
        self.report = k.report.summarize(self.rows, self.corpus)
        self.report.update(engine="qwenstein", selection="full", mode="decode", status="PASS", failed=[],
                           tier_b_version="2.2", elapsed_s=10)

    def check(self):
        return k.score(self.rows, self.report, self.corpus, self.root, self.limits)

    def test_full_shape_and_reference_margins(self):
        self.assertEqual(self.check()["count"], 1026)
        for key, value in (("pos", 1024), ("margin", 1.99999), ("top1", True), ("top5", .9),
                           ("kld", float("nan"))):
            with self.subTest(key=key):
                original = self.rows[0]
                self.rows[0] = dict(original, **{key:value})
                with self.assertRaises(ValueError):
                    self.check()
                self.rows[0] = original
        self.ref.write_bytes(b"QKL2")
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_mode_and_report(self):
        original = self.report
        for change in (dict(mode="prefill"), dict(selection="quick"), dict(status="FAIL"), dict(adapt=True),
                       dict(regression_advisory=[]), dict(count=5952), dict(p999=.02), dict(sets={})):
            self.report = dict(original, **change)
            with self.assertRaises(ValueError):
                self.check()
        self.report = original
        self.rows.reverse()
        with self.assertRaises(ValueError):
            self.check()

    def test_every_tier_b_gate(self):
        for field, value in (("mean_max", .001), ("p99_max", .001), ("p999_max", .001), ("top1_min", 1.1),
                             ("late_to_early_mean_max", .5), ("conf_top1_min", 1.1),
                             ("sets_mean_max", {"code": .001}), ("sets_mean_max", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                k.gate(self.report, dict(self.limits, **{field:value}))
        for field, value in (("mean", .001), ("p99", .001), ("top1", 1.01)):
            limits = deepcopy(self.limits)
            limits["baseline"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                k.gate(self.report, limits)
        self.report["conf"]["2"]["count"] = 0
        with self.assertRaises(ValueError):
            k.gate(self.report, self.limits)

    def test_control_deltas_and_geometry(self):
        control = dict(source="c"*40, inputs={"pins": "abc"}, mode="decode", metrics=self.check())
        candidate = dict(control, source="a"*40)
        k.compare(control, candidate, "c"*40)
        for field in ("mean", "p99", "p999", "top1"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                k.compare(control, dict(candidate, metrics=dict(candidate["metrics"], **{field:.123})), "c"*40)
        for change in (dict(source="c"*40), dict(inputs={}), dict(mode="prefill")):
            with self.assertRaises(ValueError):
                k.compare(control, dict(candidate, **change), "c"*40)

    def test_candidate_cannot_select_itself_as_control(self):
        from unittest.mock import patch
        args = ["full_kld.py", "preflight", "--inputs-root", ".", "--build-manifest", "build.json",
                "--build-sha256", "f"*64, "--control-source", "a"*40, "--source-sha", "a"*40]
        with patch.object(k.sys, "argv", args), self.assertRaisesRegex(ValueError, "distinct candidate"):
            k.main()

    def test_build_manifest_must_be_pinned(self):
        path = self.root/"build.json"
        path.write_text(json.dumps({"source_sha":"c"*40}))
        with self.assertRaisesRegex(ValueError, "manifest"):
            k.build(path, "0"*64, "c"*40, self.root/"profile")

    def test_audit_binds_loaded_modules_command_and_receipt(self):
        from types import SimpleNamespace
        from validate import REQUIRED_LOADED_DLLS
        files = {name: dict(path=str(self.root/name), sha256="f"*64)
                 for name in REQUIRED_LOADED_DLLS | {k.SERVER}}
        data = SimpleNamespace(ref=self.root, corpus=self.corpus, limits=self.limits, pins={},
                               profile="profile", shards=["first", "second"], corpus_path="corpus")
        cmd = k.command(files, data)
        self.assertEqual(cmd[1:], ["kld", "first", "second", "--ref", str(self.root),
                                    "--corpus", "corpus", "--mode", "decode", "--set", "full",
                                    "--profile-file", "profile", "--adapt", "0"])
        (self.root/"positions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in self.rows))
        (self.root/"run.log").write_text("diagnostic log")
        k.write(self.root/"report.json", self.report)
        launch = dict(command=cmd, loaded={name:r["sha256"] for name,r in files.items()}, exit=0)
        k.write(self.root/"launch.json", launch)
        k.audit(self.root, files, data, "b"*40, "a"*64)
        result = k.audit(self.root, files, data, "c"*40, "a"*64)
        result["role"] = "control"
        k.write(self.root/"receipt.json", result)
        path = self.root/"receipt.json"
        sha = k.digest(path)
        self.assertEqual(k.load_control(path, sha, "c"*40), result)
        for change in (dict(command=cmd[:-2]), dict(loaded={}), dict(exit=1)):
            k.write(self.root/"launch.json", dict(launch, **change))
            with self.assertRaises(ValueError):
                k.audit(self.root, files, data, "c"*40, "a"*64)
            with self.assertRaises(ValueError):
                k.load_control(path, sha, "c"*40)
