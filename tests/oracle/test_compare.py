import unittest

from compare import compare_inventories


class InventoryComparisonTest(unittest.TestCase):
    def setUp(self):
        self.expected = [
            (1, "blk.0.weight", 12, (256, 2), 1024, 288),
            (2, "per_layer_token_embd.weight", 20, (32, 3), 192, 54),
        ]

    def test_exact_inventory_matches(self):
        compare_inventories(self.expected, list(self.expected))

    def test_changed_tensor_fields_are_rejected(self):
        for index, replacement in enumerate((2, "other", 13, (2, 256), 1056, 144)):
            actual = [list(row) for row in self.expected]
            actual[0][index] = replacement
            with self.subTest(field=index), self.assertRaises(ValueError):
                compare_inventories(self.expected, [tuple(row) for row in actual])

    def test_missing_extra_and_duplicate_entries_are_rejected(self):
        for actual in (self.expected[:-1], self.expected + self.expected[:1], [self.expected[0]] * 2):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare_inventories(self.expected, actual)


if __name__ == "__main__":
    unittest.main()
