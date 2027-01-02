import unittest

from memory import MIB, SIZES, estimate, geometry, remaining, staged
from pftrace import Chunk


class MemoryTests(unittest.TestCase):
    def test_staging_breakdown(self):
        chunks = geometry(8192, [392, 1194, 424])
        self.assertEqual(estimate(chunks[:1])["extra_bytes"], 0)
        self.assertEqual(staged(8192)["residual"], 256 * MIB)
        pair = estimate(chunks[:2])
        self.assertEqual(pair["components"]["routes"], 8192 * 104)
        self.assertEqual(estimate(chunks)["extra_bytes"], 3 * pair["extra_bytes"])
        self.assertEqual(pair["residual_spill_roundtrip_bytes"], 156 * 256 * MIB)
        self.assertEqual(estimate(chunks[:2], residual_only=True)["extra_bytes"], 256 * MIB)
        self.assertEqual(estimate(chunks[:1])["residual_spill_roundtrip_bytes"], 0)
        chunks[-1].rows = 6144
        self.assertEqual(estimate(chunks)["residual_spill_roundtrip_bytes"], 78 * (3 * 256 + 192) * MIB)
        ordered = estimate(chunks[:2], ordered=True)
        self.assertEqual(ordered["components"]["pending_down"], 512 * MIB)
        self.assertGreater(ordered["extra_bytes"], pair["extra_bytes"] + 512 * MIB)
        self.assertFalse(pair["fits_without_displacement"])
        self.assertTrue(estimate(chunks[:2], headroom=pair["extra_bytes"])["fits_without_displacement"])

    def test_partial_slot_and_pool_boundary(self):
        budget = sum(SIZES)
        for lease, expected in ((0, [1, 1, 1]), (1, [1, 1, 0]),
                                (SIZES[2], [1, 1, 0]), (SIZES[2] + 1, [1, 0, 0])):
            self.assertEqual(remaining([1, 1, 1], budget, lease), expected)

    def test_compact_and_over_budget(self):
        chunks = geometry(4096, [600, 400, 100], lease_mib=1328)
        result = estimate(chunks, extra=5000 * MIB)
        self.assertGreater(result["over_budget"], 0)
        self.assertFalse(result["fits_without_displacement"])
        with self.assertRaises(ValueError):
            geometry(8192, [1, 1, 1])
        self.assertEqual(estimate([Chunk(4096, 31)])["short_rows"], 31)
