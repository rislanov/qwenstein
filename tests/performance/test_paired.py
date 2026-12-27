"""Synthetic controls only. These are not acceptance limits."""
import copy
import unittest

import paired


A, B = "a" * 64, "b" * 64


def samples(candidate=False, count=4):
    series = {}
    for key, metrics in paired.WORKLOADS.items():
        kind, depth = key.split("-")
        groups = series[key] = []
        for i in range(count):
            arms = []
            for j, arm in enumerate(("BA" if i % 2 else "AB") if candidate else "AA"):
                setup = dict(driver="test", cuda="test", machine="test", warmup="one",
                             load="idle", cache="reset", geometry="static", mode="graph",
                             protocol="chat-strict" if kind == "sse" else "offline", client="local",
                             transport="sse" if kind == "sse" else "offline",
                             profile_sha256=A, input_sha256=A, output_sha256=A,
                             output_tokens=32, prompt_tokens=int(depth) - 32, capacity=int(depth))
                if kind == "quick":
                    setup.update(capacity=4096, output_tokens=5952)
                if kind == "memory":
                    setup.update(sampler="external", interval_ms=10)
                row = dict(arm=arm, run=f"{candidate}-{key}-{i}-{j}", setup=setup,
                           build_sha256=B if arm == "B" else A, verified=True,
                           telemetry=False, gpu_window=False, errors=[], oom=False, timeout=False,
                           internal_retries=0 if kind == "fixed" else None,
                           metrics={metric: 100 for metric in metrics})
                if kind == "memory":
                    row["samples"] = 100
                arms.append(row)
            groups.append(arms)
    return series


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.aa = samples()
        self.ab = samples(True)
        self.draft = paired.draft(self.aa, A)
        self.baseline = copy.deepcopy(self.draft)
        self.baseline["review"] = {
            "reason": "synthetic unit test",
            "series": {key: dict(pairs=4, limits={m: 0.05 for m in metrics})
                       for key, metrics in paired.WORKLOADS.items()},
        }

    def test_draft_cannot_qualify(self):
        with self.assertRaises(ValueError):
            paired.compare(self.draft, self.ab, B)
        self.assertTrue(paired.compare(self.baseline, self.ab, B)["pass"])

    def test_isolated_regressions(self):
        for kind, metric, value in [
            ("fixed", "decode_tps", 80), ("fixed", "cold_prefill_ms", 120),
            ("sse", "warm_engine_ms", 120), ("sse", "warm_visible_ms", 120),
            ("sse", "verified_task_ms", 120), ("memory", "peak_ram_bytes", 120),
            ("memory", "peak_vram_bytes", 120), ("quick", "quick_ms", 120),
        ]:
            key = kind + "-4096"
            report = copy.deepcopy(self.ab)
            for workload, groups in report.items():
                for pair in groups:
                    for row in pair:
                        row["build_sha256"] = A
                        if workload == key and row["arm"] == "B":
                            row["metrics"][metric] = value
            with self.subTest(metric=metric):
                result = paired.compare(self.baseline, report, A)
                self.assertFalse(result["pass"])
                self.assertEqual(result["failures"], [f"{key}/{metric}"])

    def test_missing_or_wrong_pairs(self):
        with self.assertRaises(ValueError):
            paired.draft(samples(count=2), A)
        for mutate in (lambda rows: rows.pop("quick-4096"),
                       lambda rows: rows["sse-65536"].pop(),
                       lambda rows: rows["fixed-4096"][1].reverse(),
                       lambda rows: rows["memory-131072"].append(rows["memory-131072"][0]),
                       lambda rows: rows["sse-4096"].__setitem__(2, rows["sse-4096"][0])):
            report = copy.deepcopy(self.ab)
            mutate(report)
            with self.assertRaises(ValueError):
                paired.compare(self.baseline, report, B)

    def test_condition_and_status_drift(self):
        for key, value in dict(protocol="other", transport="other", client="other", prompt_tokens=10,
                               geometry="other", mode="other", input_sha256=B,
                               output_sha256=B, cuda="other", driver="other", warmup="none",
                               cache="other", output_tokens=True, load="other", profile_sha256=B,
                               build_sha256=A, telemetry=True, gpu_window=True, verified=1,
                               errors=["failure"], oom=True, timeout=True).items():
            report = copy.deepcopy(self.ab)
            row = report["sse-262144"][0][1]
            (row["setup"] if key in row["setup"] else row)[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                paired.compare(self.baseline, report, B)

    def test_bad_metrics_and_sampling(self):
        for bad in (0, True, -1, float("nan"), float("inf"), None):
            report = copy.deepcopy(self.ab)
            report["fixed-4096"][0][1]["metrics"]["decode_tps"] = bad
            with self.assertRaises(ValueError):
                paired.compare(self.baseline, report, B)
        self.ab["memory-4096"][0][1]["samples"] = 1
        with self.assertRaises(ValueError):
            paired.compare(self.baseline, self.ab, B)

    def test_review_must_cover_noise_and_exact_repeats(self):
        self.aa["fixed-4096"][0][0]["metrics"]["decode_tps"] = 120
        draft = paired.draft(self.aa, A)
        draft["review"] = self.baseline["review"]
        with self.assertRaises(ValueError):
            paired.compare(draft, self.ab, B)
        self.baseline["review"]["series"]["fixed-4096"]["pairs"] = 2
        with self.assertRaises(ValueError):
            paired.compare(self.baseline, self.ab, B)

    def test_populated_context_requires_reserved_output(self):
        for change in [dict(prompt_tokens=262144), dict(capacity=524288), dict(prompt_tokens=64)]:
            raw = samples()
            for group in raw["sse-262144"]:
                for row in group:
                    row["setup"].update(change)
            with self.assertRaises(ValueError):
                paired.draft(raw, A)
        for series in self.ab.values():
            for group in series:
                for row in group:
                    row["build_sha256"] = A
        with self.assertRaises(ValueError):
            paired.compare(self.baseline, self.ab, A)

    def test_quick_is_a_corpus_not_a_fixed_tape(self):
        for report in (self.aa, self.ab):
            for group in report["quick-4096"]:
                for row in group:
                    row["setup"].update(prompt_tokens=2048, capacity=4096, output_tokens=5952)
        baseline = paired.draft(self.aa, A)
        baseline["review"] = self.baseline["review"]
        self.assertTrue(paired.compare(baseline, self.ab, B)["pass"])

    def test_opposite_conclusions_by_order_are_inconclusive(self):
        for a, b in self.ab["fixed-4096"][::2]:
            b["metrics"]["decode_tps"] = 80
        for b, a in self.ab["fixed-4096"][1::2]:
            b["metrics"]["decode_tps"] = 120
        result = paired.compare(self.baseline, self.ab, B)
        self.assertTrue(result["pass"])
        self.assertEqual(result["inconclusive"], ["fixed-4096/decode_tps"])

    def test_median_of_paired_ratios(self):
        for idx, pair in enumerate(self.ab["fixed-4096"]):
            a, b = pair[::(-1 if idx % 2 else 1)]
            a["metrics"]["decode_tps"] = [80, 100, 200, 400][idx]
            b["metrics"]["decode_tps"] = [80, 100, 200, 800][idx]
        report = paired.compare(self.baseline, self.ab, B)
        self.assertEqual(report["summary"]["fixed-4096"]["metrics"]["decode_tps"]["ratio"], 1)

    def test_reject_missing_sample_and_wrong_transport(self):
        for key in ("fixed-4096", "quick-4096", "sse-131072"):
            data = samples()
            data[key][0] = []
            with self.assertRaises(ValueError):
                paired.draft(data, A)
        for pair in self.aa["sse-4096"]:
            for row in pair:
                row["setup"]["transport"] = "plain"
        with self.assertRaises(ValueError):
            paired.draft(self.aa, A)

    def test_mismatched_baseline_and_duplicate_keys(self):
        with self.assertRaises(ValueError):
            paired.unique([("pairs", 3), ("pairs", 4)])
        with self.assertRaises(ValueError):
            paired.reviewed(b"{}", A)
        self.baseline["summary"]["sse-4096"]["pairs"] += 1
        with self.assertRaises(ValueError):
            paired.compare(self.baseline, self.ab, B)
