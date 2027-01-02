import unittest

from pftrace import parse


def fixture():
    yield b"QWPF1 begin 0 69\n"
    yield b"QWPF1 batch 0 64 4096 10000 9000 3000000000 500 400 100 0 1835008 0 1 1\n"
    counts = "64 " * 8 + "0 " * 248
    for i in range(40):
        classes = "02222222" + "1" * 248
        actions = "-ddddddd" + "-" * 248
        yield f"QWPF1 layer {i} 16 {classes} {actions} {counts}\n".encode()
    yield b"QWPF1 step 64 1 0 1\n"
    yield b"QWPF1 step 69 0 0 0\n"
    yield b"QWPF1 end 69\n"


class TraceTests(unittest.TestCase):
    def test_complete_capture(self):
        batch, tail = parse([b"other diagnostic\n", *fixture()])
        self.assertEqual(batch.overlapping_slots, 1)
        self.assertEqual(batch.barriers, ("cut", "prefix"))
        self.assertEqual(batch.layers[-1].experts("2"), set(range(1, 8)))
        self.assertEqual((tail.rows, tail.layers), (5, []))
        ram = parse(line.replace(b"step 64 1 0 1", b"step 64 0 1 0") for line in fixture())
        self.assertEqual(ram[0].barriers, ("ram",))
        hits = parse(line.replace(b"-ddddddd-", b"-hddddddp") for line in fixture())
        self.assertEqual(hits[0].layers[1].actions[1], "h")

    def test_missing_failed_or_inconsistent(self):
        data = list(fixture())
        for records in (data[:-1], data[:2] + data[3:], data[:3] + data[2:],
                        [data[0], *data], data[:1] + data[-3:]):
            with self.assertRaises(ValueError):
                parse(records)
        for old, new in ((b"64 64", b"64 63"), (b"-dddd", b"--ddd"),
                         (b"0222", b"0122"), (b"step 64", b"step 63"),
                         (b"-dddd", b"-pddd"), (b"1835008 0 1 1", b"1835008 0 1 2")):
            with self.assertRaises(ValueError):
                parse(line.replace(old, new) for line in data)

    def test_select_request_after_abort(self):
        data = list(fixture())
        self.assertEqual(len(parse(data[:5] + data, 2)), 2)
        with self.assertRaises(ValueError):
            parse(data, 2)
