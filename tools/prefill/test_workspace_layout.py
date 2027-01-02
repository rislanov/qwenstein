from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from workspace_layout import MIB, layouts, measure


class LayoutTests(unittest.TestCase):
    def test_reference_sizes_and_aliases(self):
        for n, full, shared in [(1024, 666.887, 430.887), (4096, 1516.543, 1256.543),
                                (8192, 2654.325, 2362.325)]:
            stages = layouts(n, n, 262144)
            self.assertAlmostEqual(stages["A"].used / MIB, full, places=3)
            self.assertAlmostEqual(stages["D"].used / MIB, shared, places=3)
            self.assertEqual(stages["B"].written, stages["A"].used)
            self.assertEqual(stages["C"].used - stages["D"].used, 228 * MIB)
            self.assertEqual(stages["C"].packed, stages["A"].packed)
            self.assertEqual(stages["C"].low, 0)
            self.assertEqual(stages["A"].low, n * 2048 * 4)

    def test_capacity_and_ring_policy(self):
        for capacity in (64, 1024, 2048, 3073):
            small = layouts(64, capacity, capacity)
            self.assertEqual(small["A"].written, 1536 * MIB)
            self.assertEqual(small["E"].rows, capacity)
        for capacity in (4096, 4097, 65536, 65537, 131072, 262144, 524288, 1048576):
            stages = layouts(4096, 4096, capacity)
            self.assertEqual(bool(stages["C"].low), capacity <= 4096)
            self.assertEqual(stages["A"].written, 1536 * MIB)
            self.assertTrue(stages["D"].fits)
        for rows in (2048, 4096):
            shared = layouts(rows, rows, 131072, True)
            self.assertEqual(shared["A"].written, (768 if rows == 2048 else 1328) * MIB)
            self.assertEqual(shared["C"], shared["D"])
        with self.assertRaises(ValueError):
            layouts(4096, 4096, 65536, True)

    def test_short_eligibility_and_qsa_fallback(self):
        for n, expected in [(64, 256), (103, 256), (256, 256), (257, 512), (512, 512),
                            (513, 1024), (524, 1024), (1024, 1024)]:
            self.assertEqual(layouts(n, 1024, 262144)["E"].rows, expected)
            self.assertEqual(layouts(n, 4096, 262144)["E"].rows, 4096)
        self.assertEqual(layouts(1025, 4096, 262144)["E"].rows, 4096)
        self.assertFalse(measure(256, 1048576, True, False, 1536 * MIB).fits)
        self.assertEqual(layouts(103, 1024, 1048576)["E"].rows, 1024)
        with self.assertRaises(ValueError):
            layouts(63, 1024, 131072)

    def test_alignment_and_down_pack(self):
        for n in (256, 512, 1024, 2048, 4096, 8192):
            size = layouts(n, n if n >= 1024 else 1024, 131072, shared=n == 2048)["E"]
            self.assertEqual(size.ring % 256, 0)
            self.assertEqual(size.arena % 256, 0)
            self.assertGreaterEqual(size.ring, size.qsa)
            self.assertTrue(size.down_pack_fits)

    def test_host_offsets(self):
        # Keep the offline suite usable with just Python, Git and Node. When a
        # compiler is present, check the actual production header at compile time.
        checks = ['#include "prefill_layout.hpp"',
                  'constexpr size_t strides[] = {1835008, 1900544, 2301952};']
        for n in (64, 256, 512, 1024, 2048, 3073, 4096, 8192):
            for shared in (0, 1):
                for low in (0, 1):
                    item = measure(n, max(n, 4096), shared, low, 2688 * MIB)
                    self.assertTrue(item.fits)
                    name = f"w{n}_{shared}_{low}"
                    tiles = (n * 8 // 32 + 256) * 16
                    checks.append(f"constexpr PrefillLayout {name}({n}, {item.packed}, {tiles}, "
                                  f"strides, {shared}, {low});")
                    checks.append(f"static_assert({name}.ring_begin == {item.ring} && "
                                  f"{name}.arena == {item.arena});")
                    fields = ("mixed write_gate router routes counts offsets cursors sorted_rows "
                              "rank_to_sorted classes ring_slots bank_offsets bank_rows up down "
                              "bank_down correction low_packed packed tiles shared_down shared_scale "
                              "job_spec bank[0]").split()
                    for left, right in zip(fields, fields[1:]):
                        op = "==" if left == "low_packed" and not low else "<"
                        checks.append(f"static_assert({name}.{left} % 256 == 0 && "
                                      f"{name}.{left} {op} {name}.{right});")
        include = Path(__file__).resolve().parents[2] / "native/cuda/src"
        if shutil.which("cl.exe"):
            cmd = ["cl.exe", "/nologo", "/std:c++20", "/Zs", f"/I{include}"]
        elif shutil.which("c++"):
            cmd = ["c++", "-std=c++20", "-fsyntax-only", f"-I{include}"]
        else:
            return
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "check.cpp"
            source.write_text("\n".join(checks), encoding="ascii")
            subprocess.run([*cmd, str(source)], cwd=directory, check=True)
