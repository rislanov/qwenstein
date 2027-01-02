import unittest

from group_workspace import price, scenarios
from memory import MIB, geometry
from restore_replay import capture
from test_restore_replay import records


class GroupTests(unittest.TestCase):
    def test_pair_margins(self):
        group = geometry(8192, [392, 1194, 424])[:2]
        for mode, margin in (("residual", 69.675), ("inputs", 4.235), ("ordered", -571.796)):
            result = price(group, 262144, False, mode)
            self.assertAlmostEqual(result["D"]["margin"] / MIB, margin, places=3)
            self.assertLess(result["A"]["margin"], 0)
            self.assertEqual(result["D"]["fits_fixed_lease"], margin > 0)
        self.assertFalse(price(group, 262144, False, "inputs", 5 * MIB)["D"]["fits_fixed_lease"])
        self.assertFalse(price(group * 2, 262144, False, "inputs")["D"]["fits_fixed_lease"])

    def test_no_double_credit(self):
        group = geometry(4096, [581, 1644, 558])[:2]
        with self.assertRaises(ValueError):
            price(group, 4096, False, "inputs")
        compact = geometry(2048, [581, 1644, 558])[:2]
        self.assertFalse(price(compact, 131072, True, "inputs")["D"]["fits_fixed_lease"])
        pair = price(group, 131072, False, "inputs")["D"]
        single = price(group[:1], 131072, False, "inputs")["D"]
        self.assertEqual(single["untouched_tail"] - pair["untouched_tail"], pair["staged"])
        self.assertAlmostEqual(pair["margin"] / MIB, 118.735, places=3)
        self.assertEqual(price(group[:1], 131072, False, "inputs")["A"]["untouched_tail"], 0)
        self.assertIsNone(price(group, 131072, False, "ordered")["D"]["untouched_tail"])

    def test_barriers_and_maps(self):
        chunks = geometry(4096, [581, 1644, 558])
        chunks[1].barriers = ("ram",)
        self.assertEqual([x["rows"] for x in scenarios([(c, None) for c in chunks], 4, "inputs",
                                                       capacity=131072)], [[4096, 4096]] * 2)
        first, obs = capture(records())[0]
        second, changed = capture(records())[0]
        second.start = first.end
        changed.generation ^= 1
        group = [(first, obs), (second, changed)]
        self.assertEqual(len(list(scenarios(group, 2, "inputs"))), 2)
        changed.generation = obs.generation
        changed.pools = ((0, *obs.pools[0][1:]), *obs.pools[1:])
        self.assertEqual(len(list(scenarios(group, 2, "inputs"))), 2)
        changed.pools = ((1, *obs.pools[0][1:]), *obs.pools[1:])
        self.assertEqual(len(list(scenarios(group, 2, "inputs"))), 1)
