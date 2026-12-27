import json
import tempfile
import unittest
from pathlib import Path

from short import verify_cycles, LIMIT


class SoakTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "load-000.log").write_text("    Finished `release` profile [optimized] target(s) in 9s\n")
        self.lines = [f"bench soak cycle={i} cold_tokens=97 committed_decode={i*500}" for i in range(1, 101)]
        self.lines += [f"bench soak cycle={i} rss_bytes=1 private_bytes=2 vram_free_bytes=3"
                       for i in range(10, 101, 10)]
        self.base = dict(engine="qwenstein", mode="soak", profile="default.qprof", cold_requests=100,
                         tier_a_checks=10, decode_tokens=50000, token_timeouts=0, cpu_failures=0,
                         restore_checks=300, build_cycles=33, builds_completed=1, build_phase_s=10,
                         memory_pass=True, private_start_bytes=2, private_end_bytes=2+LIMIT,
                         private_delta_bytes=LIMIT, vram_start_bytes=LIMIT+1, vram_end_bytes=1,
                         vram_delta_bytes=-LIMIT, elapsed_s=90)

    def check(self, **change):
        return verify_cycles(json.dumps(self.base | change), "\n".join(self.lines), self.out)

    def test_boundaries(self):
        self.check()
        for change in (dict(token_timeouts=1), dict(cpu_failures=1), dict(restore_checks=299),
                       dict(builds_completed=0), dict(builds_completed=True), dict(decode_tokens=49999),
                       dict(memory_pass=False), dict(private_end_bytes=3+LIMIT, private_delta_bytes=LIMIT+1),
                       dict(vram_start_bytes=LIMIT+2, vram_delta_bytes=-LIMIT-1),
                       dict(private_delta_bytes=0), dict(build_phase_s=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(**change)

    def test_missing_cycle_or_build(self):
        first = self.lines.pop(0)
        with self.assertRaises(ValueError):
            self.check()
        self.lines.insert(0, first)
        (self.out / "load-000.log").write_text("error: failed")
        with self.assertRaises(ValueError):
            self.check()
