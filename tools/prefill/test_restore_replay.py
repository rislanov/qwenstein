import unittest

from pftrace import parse
from restore_replay import capture, compare, report
from test_prefill_trace import fixture
from workspace_layout import MIB, STRIDES, layouts


def records(n=103, warm=1):
    # One mandatory reference replacement before the lease, a split copy on
    # the left edge and one late occupied slot. The middle pool is empty.
    layout = 1024 if n <= 1024 else 4096
    a = layouts(n, layout, 262144)["A"]
    size, _, last = STRIDES
    budget = 1536 * MIB + size + 256
    m = 600
    slots = "7d" + "0" * 14
    others = "0" * 170 + "5" + "0" * (m - 171)
    stream = 7 * (8 * size + 24 * STRIDES[1] + 8 * last)
    yield f"QWPF1 begin 4096 {4096+n}\n".encode()
    yield (f"QWPF1 batch 4096 {n} {layout} {a.lease} {a.written} {budget} 16 0 {m} "
           f"{size} {2*size+last} 1 3 2\n").encode()
    for line in list(fixture())[2:42]:
        yield line.replace(b"64 ", f"{n} ".encode())
    yield (f"QW60V1 layout 4096 262144 1 {warm} 0 {a.ring} {a.arena} {a.io} {a.qsa} "
           f"3 {size} 840 {stream} 10 {2*size+last}\n").encode()
    yield f"QW60V1 slots 4096 0 {slots}\n".encode()
    yield b"QW60V1 slots 4096 1 -\n"
    yield f"QW60V1 slots 4096 2 {others}\n".encode()
    yield f"QWPF1 step {4096+n} 0 0 0\n".encode()
    yield f"QWPF1 end {4096+n}\n".encode()


class RestoreTests(unittest.TestCase):
    def test_occupied_edges_and_replacements(self):
        data = list(records())
        self.assertEqual(parse(data)[0].restore_copies, 3)
        batch, observed = capture(data)[0]
        result = compare(batch, observed)
        self.assertEqual(result["A"]["restore_calls"], 10)
        self.assertEqual(result["E"]["restore_calls"], 7)
        self.assertEqual(result["E"]["saved_bytes"], STRIDES[2])
        self.assertEqual(result["E"]["mandatory_slots"], 1)
        self.assertEqual(result["D"]["saved_bytes"], 0)
        self.assertEqual(result["E"]["overlap_slots"], 1)
        self.assertEqual(result["E"]["saved_slots"], 1)

    def test_full_batch_and_warm_modes(self):
        for rows, warm in [(4096, 0), (524, 2), (103, 1)]:
            batch, observed = capture(records(rows, warm))[0]
            self.assertEqual(observed.warm, warm)
            self.assertEqual(compare(batch, observed)["A"]["saved_bytes"], 0)
        batch, observed = capture([*records(), *records(524, 2)], 2)[0]
        self.assertEqual(batch.rows, 524)
        self.assertEqual(observed.warm, 2)

    def test_short_steps_and_empty_references(self):
        short = [b"QWPF1 begin 1024 1043\n", b"QWPF1 step 1043 0 0 0\n", b"QWPF1 end 1043\n"]
        self.assertEqual(report(*capture(short)[0]), dict(start=1024, unobserved_rows=19))
        # A reference in a vacant slot needs no restore. Move the first
        # reference to the straddling slot and reject the impossible map.
        raw = list(records())
        with self.assertRaises(ValueError):
            capture(line.replace(b"7d0", b"1f0").replace(b"5971968 1 3", b"4136960 1 2")
                    .replace(b"10 5971968", b"7 4136960") for line in raw)
        batch, obs = capture(line.replace(b"7d0", b"2d0").replace(b"5971968 1 3", b"4136960 1 2")
                             .replace(b"10 5971968", b"7 4136960") for line in raw)[0]
        self.assertEqual(compare(batch, obs)["A"]["mandatory_slots"], 0)

    def test_invalid_or_missing_sideband(self):
        raw = list(records())
        for data in (list(fixture()), raw[:-1], raw[:42] + raw[43:], raw[:44] + raw[45:],
                     raw[:44] + raw[43:], raw[:42] + raw[46:]):
            with self.assertRaises(ValueError):
                capture(data)
        for old, new in ((b"7d0", b"750"), (b"7d0", b"5d0"), (b"7d0", b"710"),
                         (b"7d0", b"7d5"), (b"840 ", b"839 "), (b"slots 4096 1", b"slots 4095 1"),
                         (b"262144 1", b"131072 1"), (b" 10 ", b" 9 ")):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                capture(line.replace(old, new) for line in raw)
