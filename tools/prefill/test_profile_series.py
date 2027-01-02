import unittest

from profile_series import PARITY, effective, schedule, validate_tape, check, environment


class SeriesTests(unittest.TestCase):
    def test_paired_order_and_modes(self):
        arms = schedule("demand", 10)
        self.assertEqual(arms[0], ("warmup", False))
        self.assertEqual([on for _, on in arms[1:5]], [False, True, True, False])
        self.assertEqual(len(arms), 21)
        self.assertEqual(schedule("trace", 0), [("trace", False)])
        with self.assertRaises(ValueError):
            schedule("demand", 5)
        env = environment({"QWEN_ON_DEMAND": "1", "QWENSTEIN_ENGINE_EAGER": "1"}, False, "aa")
        self.assertNotIn("QWEN_ON_DEMAND", env)
        self.assertNotIn("QWENSTEIN_ENGINE_EAGER", env)
        key = "QWENSTEIN_ENGINE_PROFILE_NVTX"
        self.assertNotIn(key, env)
        self.assertNotIn(key, environment({}, False, "observe"))
        self.assertEqual(environment({}, True, "trace")[key], "1")

    def test_shapes_and_mismatch(self):
        tape = dict(capacity=131072, cold=[3] * 126976, targets=[4] * 2048, warm=[7] * 524)
        validate_tape(tape, 2048, 524)
        with self.assertRaises(ValueError):
            validate_tape(tape, 128, 103)
        tape["warm"] = []
        tape["cold"].pop()
        with self.assertRaises(ValueError):
            validate_tape(tape, 2048, 0)
        base = dict.fromkeys(PARITY, 1)
        for key in PARITY:
            with self.assertRaisesRegex(ValueError, key):
                check(base, {**base, key: 2})

    def test_bypass_or_retry(self):
        for rows in (19, 52, 63, 1025):
            self.assertFalse(effective([], True, rows))
        self.assertTrue(effective([b'warm prefill {"rows":103,"W":1}'], True, 103))
        with self.assertRaises(ValueError):
            effective([], True, 524)
        with self.assertRaises(ValueError):
            effective([b"prefill retry {}"], False, 103)
