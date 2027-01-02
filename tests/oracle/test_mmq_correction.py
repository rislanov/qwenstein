"""Scalar model of routed Q4_K/Q5_K MMQ on finite, unpacked inputs.

Compare the two DS4 passes with one integer dot feeding two accumulators.
Vary contraction independently in packing and accumulation. CUDA code
generation, tile addressing and device parity still need separate checks.
"""

import ctypes
import random
import struct
import sys
import unittest


# Python 3.12 has no single-precision fused multiply-add.
try:
    fmaf = ctypes.CDLL("ucrtbase.dll" if sys.platform == "win32" else None).fmaf
except AttributeError:
    # Some Linux interpreters do not expose libm symbols globally.
    from ctypes.util import find_library
    fmaf = ctypes.CDLL(find_library("m")).fmaf
fmaf.argtypes = (ctypes.c_float,) * 3
fmaf.restype = ctypes.c_float


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def single(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def separate(a, b, c):
    return single(single(a * b) + c)


def quantize(block):
    # moe_quant.cuh chooses the first signed absolute maximum across 256 lanes.
    peak = max(block, key=abs)
    if not peak:
        return 0.0, [0] * 256
    inverse = single(-127.0 / peak)
    return single(1.0 / inverse), [min(127, round(single(x * inverse))) for x in block]


def groups(blocks):
    for values, d, dmin, weights in blocks:
        scale, codes = quantize(values)
        for i, (sc, minimum, quants) in enumerate(weights):
            row = codes[32 * i:32 * (i + 1)]
            # mmq-load-tiles.cuh applies the 6-bit factors in half precision.
            yield half(d * sc), half(-dmin * minimum), quants, row, scale


def reference(blocks, madd, pack_madd=separate):
    # pack_routed_q8k followed by two independent indexed MMQ traversals.
    sums = []
    for low in (False, True):
        acc = 0.0
        for d, m, weights, row, scale in groups(blocks):
            total = sum(row)
            scaled_sum = single(scale * total)
            ds, ss = half(scale), half(scaled_sum)
            if low:
                ds = half(single(scale - ds))
                ss = half(pack_madd(scale, total, -ss))
            dot = sum(w * q for w, q in zip(weights, row, strict=True))
            acc = madd(single(d * ds), dot, acc)
            acc = madd(m, ss, acc)
        sums.append(acc)
    return sums[0], sums[1], single(sums[0] + sums[1])


def reuse_dot(blocks, madd, pack_madd):
    high = low = 0.0
    for d, m, weights, row, scale in groups(blocks):
        dot = total = 0
        for w, q in zip(weights, row, strict=True):
            dot += w * q
            total += q
        scaled_sum = single(total * scale)
        ds = half(scale)
        ss = half(scaled_sum)
        residual_d = half(single(scale - ds))
        residual_s = half(pack_madd(scale, total, -ss))
        high = madd(single(d * ds), dot, high)
        low = madd(single(d * residual_d), dot, low)
        high = madd(m, ss, high)
        low = madd(m, residual_s, low)
    return high, low, single(high + low)


class CorrectionTest(unittest.TestCase):
    def check_row(self, blocks):
        for pack_madd in (separate, fmaf):
            for madd in (separate, fmaf):
                expected = reference(blocks, madd, pack_madd)
                actual = reuse_dot(blocks, madd, pack_madd)
                self.assertEqual(struct.pack("<3f", *actual), struct.pack("<3f", *expected),
                                 (actual, expected, madd, pack_madd))

    def test_scaled_sum_contraction(self):
        # A code sum of 9 puts the residual on opposite sides of a half rounding boundary.
        values = [1.0, -1.0, single(-9 / 127)] + [0.0] * 253
        blocks = [(values, 1.0, 1.0, [(0, 1, [0] * 32)] * 8)]
        self.check_row(blocks)
        self.assertEqual(reference(blocks, fmaf, separate)[1], 72 * 2.0**-24)
        self.assertEqual(reference(blocks, fmaf, fmaf)[1], 73 * 2.0**-24)

    def test_signed_peak_and_rounding(self):
        self.assertEqual(quantize([0.0] * 256), (0.0, [0] * 256))
        for sign in (1, -1):
            values = [0.0] * 256
            values[31], values[32] = sign * 127.0, -sign * 127.0
            values[-2:] = [0.5, 1.5]
            scale, codes = quantize(values)
            self.assertEqual(scale, -sign)
            self.assertEqual(codes[31:33], [-127, 127])
            self.assertEqual(codes[-2:], [0, -2 * sign])

    def test_extreme_codes_and_zero(self):
        for bits in (4, 5):
            limit = (1 << bits) - 1
            weights = [(63, 63, [limit] * 32)] * 8
            for value in (0.0, 127.0, -127.0):
                blocks = [([value] * 256, 1.0, 1.0, weights)] * 2
                self.check_row(blocks)
                expected = 512 * 63 * (limit - 1) * value
                self.assertEqual(reference(blocks, fmaf), (expected, 0.0, expected))

    def test_scale_and_sum_residuals(self):
        # Codes -127 and -64 give a scaled sum of 191/127 before rounding.
        # In units of 2**-24 the half residuals are -8 and +516.
        values = [1.0, 0.5] + [0.0] * 254
        for sc, minimum, correction in ((1, 0, 191 * 8), (0, 1, -516)):
            blocks = [(values, 1.0, 1.0, [(sc, minimum, [1] * 32)] * 8)]
            self.check_row(blocks)
            high, low, result = reference(blocks, fmaf)
            self.assertEqual(low, correction * 2.0**-24)
            self.assertNotEqual(high, result)

    def test_seeded_projections(self):
        rng = random.Random(63)
        for bits in (4, 5):
            for width in (512, 2048):
                for trial in range(12):
                    blocks = []
                    for _ in range(width // 256):
                        values = [single(rng.uniform(-7, 7)) for _ in range(256)]
                        weights = [(rng.randrange(64), rng.randrange(64),
                                    [rng.randrange(1 << bits) for _ in range(32)]) for _ in range(8)]
                        blocks.append((values, half(rng.random()), half(rng.random()), weights))
                    with self.subTest(bits=bits, width=width, trial=trial):
                        self.check_row(blocks)


if __name__ == "__main__":
    unittest.main()
