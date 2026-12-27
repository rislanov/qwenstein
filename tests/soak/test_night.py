import unittest
import os
from pathlib import Path
from night import assess, drift


class NightTests(unittest.TestCase):
    def test_missing_interrupted_failed_or_late(self):
        self.assertEqual(assess(1000, 999, {}), "scheduled")
        self.assertEqual(assess(1000, 1301, {}), "missed")
        self.assertEqual(assess(1000, 1500, {"started": 1010, "waiter": os.getpid()}), "running")
        self.assertEqual(assess(1000, 1500, {"started": 1010}), "interrupted")
        self.assertEqual(assess(1000, 1500, {"started": 1010, "exit": 1}), "failed")
        self.assertEqual(assess(1000, 1500, {"started": 999, "exit": 0}), "missed")
        self.assertEqual(assess(1000, 1500, {"started": 1010, "exit": 0}), "finished")

    def test_long_windows_reject_drift_and_substitutions(self):
        row = dict(capacity=131072, prompt=130048, output=64, tool_turns=3, cancellations=1,
                   switches=2, ids="a"*64, request="b"*64, recovered=True, verified=True,
                   ttft_ms=20, decode_tps=60, private_bytes=1000, free_vram_bytes=100000000)
        early = [row] * 3
        limits = dict(ttft_ms=0.04, decode_tps=0.02)
        drift(131072, early, early, limits)
        for change in (dict(ttft_ms=21), dict(decode_tps=58), dict(prompt=3500),
                       dict(private_bytes=20000000), dict(free_vram_bytes=70000000),
                       dict(cancellations=0), dict(switches=1), dict(recovered=False),
                       dict(request="e"*64), dict(ids="c"*64), dict(verified=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                drift(131072, early, [dict(row, **change)] * 3, limits)

    def test_partial_night_never_reports_success(self):
        from night import outcome
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "short").mkdir()
            (out / "short/receipt.json").write_bytes(b"ok")
            h = sha256(b"ok").hexdigest()
            state = dict(started=1000, schedule="a", receipt=h, exit=0)
            self.assertEqual(outcome(out, state, 1000, 1200, "a", {}), "finished")
            for invalid in [state, dict(state, drift=h), dict(state, exit=1)]:
                self.assertEqual(outcome(out, invalid, 1000, 1200, "a", {"long_seconds": 50}), "failed")
            (out / "drift.json").write_bytes(b"ok")
            self.assertEqual(outcome(out, dict(state, drift=h), 1000, 1200, "a", {"long_seconds": 50}), "failed")
            self.assertEqual(outcome(out, dict(state, drift=h), 1000, 1200, "b", {"long_seconds": 50}), "failed")

    def test_long_archive_rechecked(self):
        from tempfile import TemporaryDirectory
        from night import ROOT, digest, long_report, outcome, write
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "short").mkdir()
            folder = out / "long"
            folder.mkdir()
            receipt = out / "short/receipt.json"
            write(receipt, dict(verified=True, source="s", build="b"))
            depths = [131072, 262144]
            plan = dict(long_seconds=100, sha="s", build_sha256="b", limits={})
            status = dict(source="s", build="b", inputs=digest(ROOT / "inputs.lock.json"),
                          started=1, ended=50, exit=0, preflight=False, depths=depths, seconds=100,
                          capacity=262144, last_attempted_turn=43, last_completed_turn=43, last_successful_turn=43)
            write(folder / "status.json", status)
            for depth in depths:
                plan["limits"][str(depth)] = dict(ttft_ms=.03, decode_tps=.02)
                server = folder / str(depth)
                server.mkdir()
                (server / "server.log").write_text("server ready")
                for i in range(1,44):
                    write(server / f"turn-{i}.json", dict(turn=i))
                rows = [dict(capacity=depth, prompt=depth-500, output=384, tool_turns=3,
                             cancellations=1, switches=2, ids="a"*64, request="b"*64,
                             recovered=True, verified=True, ttft_ms=20, decode_tps=60,
                             private_bytes=1000, free_vram_bytes=100000000, last_turn=n)
                        for n in range(7,44,6)]
                write(folder / f"{depth}.json", dict(warmup=rows[0], early=rows[1:4],
                                                     late=rows[4:], request="b"*64))
            write(out / "schedule.json", plan)
            write(out / "drift.json", long_report(plan, out))
            state = dict(started=1000, schedule="a", receipt=digest(receipt),
                         drift=digest(out / "drift.json"), exit=0)
            def check():
                return outcome(out, state, 1000, 1200, "a", plan)
            self.assertEqual(check(), "finished")
            for file in ("long/status.json","long/131072.json","long/262144.json",
                         "long/262144/turn-6.json","long/131072/server.log","schedule.json"):
                path = out / file
                raw = path.read_bytes()
                path.unlink()
                self.assertEqual(check(), "failed", file)
                path.write_bytes(b"{}" if file == "schedule.json" else raw + b" ")
                self.assertEqual(check(), "failed", file)
                path.write_bytes(raw)
            plan["long_seconds"] = 200
            write(out / "schedule.json", plan)
            self.assertEqual(check(), "failed")
