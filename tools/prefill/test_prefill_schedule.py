import unittest

from pftrace import Chunk, Layer
from schedule import plan, synthetic


class ScheduleTests(unittest.TestCase):
    def test_checkpoint_limits(self):
        for tokens, singles in ((130608, 16), (261680, 32)):
            for save in (False, True):
                data = synthetic(tokens, 8192, ram=True, prefix=save)
                self.assertEqual(plan(data, 1)["group_count"], singles)
                for size in (2, 4):
                    self.assertEqual(plan(data, size)["group_count"], singles // 2 + save)
        self.assertEqual(plan(synthetic(3632, 4096), 4)["group_count"], 1)

    def test_cut_short_tail_and_cancel(self):
        chunks = synthetic(33000, 8192, [16400])
        result = plan(chunks, 4, 10000)
        self.assertEqual([g["commit"] for g in result["groups"]], [16384, 16400, 32784, 33000])
        self.assertEqual(result["groups"][1]["mode"], "short")
        self.assertEqual(result["cancel"]["native_group_start"], 0)
        self.assertEqual(result["cancel"]["extra_prefix_rows_to_replay"], 8192)
        self.assertEqual(plan(chunks, 4, 16400)["cancel"]["native_group_start"], 16400)
        with self.assertRaises(ValueError):
            plan(chunks, 2, 33000)
        with self.assertRaises(ValueError):
            synthetic(1000, 4096, [200, 150])

    def test_keep_assignments_and_split_on_residency(self):
        a, b, c = [Chunk(i * 100, 100, 4096) for i in range(3)]
        a.layers = [Layer((12,), "1", "-")]
        b.layers = [Layer((10,), "1", "-")]
        c.layers = [Layer((10,), "0", "-")]
        chunks = [a, b, c]
        baseline = plan(chunks, 1)
        grouped = plan(chunks, 4)
        self.assertEqual(grouped["group_count"], 2)
        self.assertEqual(grouped["groups"][0]["chunks"],
                         [g["chunks"][0] for g in baseline["groups"][:2]])
        b.lease = 1
        self.assertEqual(plan(chunks, 4)["group_count"], 3)

    def test_every_cut_is_a_commit(self):
        for chunk in (2048, 4096, 8192):
            for tail in (1, 63, 64, chunk - 1):
                cuts = [chunk + tail, 4 * chunk]
                data = synthetic(8 * chunk + tail, chunk, cuts, True, True)
                for size in (1, 2, 4):
                    parts = plan(data, size)["groups"]
                    self.assertTrue(set(cuts) <= {g["commit"] for g in parts})
                    self.assertTrue(all(len(g["chunks"]) <= size for g in parts))
                    self.assertEqual([c["start"] for g in parts for c in g["chunks"]],
                                     [c.start for c in data])

    def test_tail_layout_transition(self):
        for tail in (64, 1024, 2048, 4096, 4097):
            parts = plan(synthetic(8192 + tail, 8192), 2)
            self.assertEqual(parts["group_count"], 2 if tail <= 4096 else 1)
