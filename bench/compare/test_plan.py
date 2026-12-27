import unittest

from plan import remaining, schedule, smoke


class PlanTest(unittest.TestCase):
    def test_population_and_order(self):
        rows = schedule()
        self.assertEqual([j["id"] for j in smoke()], ["smoke-qwenstein", "smoke-256",
                         "isolated-opencode-search", "isolated-opencode-fix", "isolated-opencode-log"])
        self.assertEqual([j["id"] for j in rows],
                         ["02-3", "03-4", "04-2", "05-1", "07-4", "10-3", "12-2", "14-3", "16-2"])
        for job in smoke() + rows:
            self.assertEqual(job["engine"], "qwenstein")
            self.assertEqual(job["client"], "fixed" if job["task"] in ("smoke", "http") else "opencode")
        self.assertEqual([j["repeat"] for j in rows if j["task"] == "replay"], [1, 2, 3])
        self.assertEqual([j["task"] for j in rows if j["phase"] == "live"], ["repair", "log", "repo", "repo"])
        self.assertEqual([j["capacity"] for j in rows if j["task"] == "http"], [131072, 262144])
        for phase, window in (("speed", 14400-3600), ("live", 32400-14400)):
            self.assertLessEqual(sum(r["budget_s"] for r in rows if r["phase"] == phase), window)

    def test_no_restart_or_borrowing_report_time(self):
        start = 1000
        for budget in (3600, 14400, 32400):
            end = start + budget
            self.assertEqual(remaining(start, budget, end - 60, 60), 60)
            for now, needed in ((start - 1, 0), (end, 0), (start, -1), (end - 59, 60)):
                with self.subTest(now=now, needed=needed), self.assertRaises(ValueError):
                    remaining(start, budget, now, needed)
