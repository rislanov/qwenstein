from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from profile_report import report, case, shortlist
from profile_series import PARITY, schedule


def sample(root, cap):
    folder = Path(root) / str(cap)
    folder.mkdir()
    n = cap - 4096
    meta = dict(build="test", source="a", model=["x"], profile="b", toolchain={}, tape=str(n),
                capacity=cap, steps=2048, suffix=103)
    plan = schedule("aa", 5)
    (folder/"plan.json").write_text(json.dumps(dict(identity=meta, mode="aa", plan=plan)))
    rec = dict.fromkeys(PARITY, 1)
    rec.update(capacity=cap, rows=n, steps=2048, greedy=False, retries=0, suffix=103,
               windows=[[i, i*.01, i*3] for i in (32, 128, 512, 2048)],
               prefill_s=20, decode_s=21, warm_s=.2)
    gpu = "GPU, 123, 12, 21, 200"
    with (folder/"runs.jsonl").open("w") as file:
        for label, demand in plan:
            print(json.dumps(dict(label=label, demand=demand, active=False, result=rec,
                                  ok=True, gpu=gpu)), file=file)
    window = dict(span=10, compute=5, copy_without_compute=1, wait_only=2, gap=2, missing=0,
                  kernel_ns={"indexed": 5}, model=dict(eligible=True, baseline_ns=10,
                                                       savings_ns={"63_low_half": 2}))
    windows = [dict(window, kind="batch", position=0, rows=n)]
    windows.extend(dict(window, kind="step", position=n+i) for i in range(2048))
    return folder, dict(identity=meta, receipt=rec, gpu=gpu, nsys="1", active=False, demand=False,
                        windows=windows, time_ratios=dict(prefill_s=1, decode_s=1, warm_s=1))


class ReportTests(unittest.TestCase):
    def test_four_rows(self):
        with tempfile.TemporaryDirectory() as root:
            small, deep = sample(root, 131072), sample(root, 262144)
            rows = report([deep, small])["rows"]
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["baseline"]["pairs"], 5)
            self.assertEqual(rows[2]["tokens_s"], 258048/20)
            self.assertEqual(rows[3]["prefixes"]["513-2048"]["misses"], 1536*3)
            self.assertIn("#63", rows[0]["experiments_to_validate"][0])
            with self.assertRaises(ValueError):
                report([small, small])

    def test_incomplete_or_mismatched_data(self):
        with tempfile.TemporaryDirectory() as root:
            folder, analysis = sample(root, 131072)
            for change in [dict(gpu="other, 123, 0, 0, 200"), dict(active=True),
                           dict(windows=analysis["windows"][:-1])]:
                with self.assertRaises(ValueError):
                    case(folder, {**analysis, **change})
            analysis["receipt"]["prefill_s"] = 25
            analysis["time_ratios"]["prefill_s"] = 1.25
            self.assertFalse(case(folder, analysis)[1][0]["experiments_to_validate"])
            analysis["windows"][0]["model"] = dict(eligible=False)
            self.assertFalse(case(folder, analysis)[1][0]["experiments_to_validate"])

    def test_no_live_replay(self):
        self.assertEqual(shortlist(Counter(indexed=8, k_argmax=2))["uncovered_ns"], 2)
        result = shortlist(Counter(k_wait=4, k_ring=2, k_gdn_chunk_scan=3, mapped=1))
        self.assertEqual(result["candidate_ns"], {"k_gdn_chunk_scan": 3})
        self.assertEqual(result["uncovered_ns"], 7)
