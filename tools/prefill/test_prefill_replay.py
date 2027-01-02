import unittest

from pftrace import Chunk, Layer, payload
from replay import banks, report


def chunk(start, offset=0):
    c = Chunk(start, 64, 4096, reference=10, restore=12)
    for _ in range(40):
        row = Layer((0,) * offset + (64,) * 8 + (0,) * (248 - offset),
                    "1" * offset + "2" * 8 + "1" * (248 - offset),
                    "-" * offset + "d" * 8 + "-" * (248 - offset))
        c.layers.append(row)
    return c


class ReplayTests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        a, b = chunk(0), chunk(64)
        one = sum(payload(i) * 8 for i in range(40))
        result = report([a, b], 0)
        self.assertEqual(result["observed"]["total"], 2 * (one + 22))
        self.assertEqual(result["models"][1]["current_minus_floor"], 0)
        self.assertEqual(result["models"][2]["two_bank_stream"], one)
        self.assertEqual(result["models"][2]["ideal_total_floor"], one + 22)
        self.assertEqual(report([a, chunk(64, 8)], 0)["models"][2]["two_bank_stream"], 2 * one)

    def test_eviction_and_prediction_waste(self):
        a, b = set(range(16)), set(range(16, 32))
        self.assertEqual(banks([a, b, a]), (32, 16, 0))
        self.assertEqual(banks([a, b, {32}, a]), (49, 0, 0))
        self.assertEqual(banks([b, {32}, a], a), (49, 0, 16))
        self.assertEqual(banks([a, b], a), (32, 16, 0))

    def test_previous_group_only(self):
        a, b = chunk(0), chunk(64, 8)
        result = report([a, b], 4)["models"]
        self.assertEqual(result[2]["unused_prediction_bytes"], 0)
        a.reference, b.restore = 20, 18
        varied = report([a, b], 0)
        self.assertEqual(varied["models"][2]["retained_lease_floor"],
                         varied["observed"]["demand"] + 20 + 18)
        self.assertEqual(result[1]["unused_prediction_bytes"], 4 * sum(payload(i) for i in range(1, 40)))
        self.assertEqual(report([a, chunk(64)], 4)["models"][1]["predictions_used"], 4 * 39)

    def test_observed_actions_and_cut(self):
        a, b = chunk(0), chunk(64)
        a.barriers = ("cut",)
        a.layers[0].actions = "hhddddddp" + "-" * 247
        result = report([a, b, Chunk(128, 3)], 0)
        self.assertEqual(result["models"][4]["batch_groups"], 2)
        self.assertEqual(result["observed"]["ring_hits"], 2)
        self.assertEqual(result["observed"]["unused_prefetch"], payload(0))
        self.assertEqual(result["short_rows"], 3)
        self.assertEqual(result["models"][1]["grouping_only_ideal_savings"], 0)
        self.assertEqual(result["models"][1]["current_minus_floor"], payload(0))
        self.assertEqual(result["observed"]["uploads"], 641)
