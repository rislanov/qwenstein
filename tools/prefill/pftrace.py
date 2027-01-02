"""Read one private QWPF1 request from captured stderr. Never print raw rows."""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path


def payload(layer):
    # Two gate-sized planes and one down plane (engine.cuh).
    return 1835008 if layer < 8 else 1900544 if layer < 32 else 2301952


@dataclass
class Layer:
    counts: tuple
    classes: str  # 0 resident, 1 CPU, 2 streamed
    actions: str  # p unused prefetch, h consumed prefetch, d demand upload, - none
    nt: int = 16

    def experts(self, code):
        return {i for i, c in enumerate(self.classes) if c == code}


@dataclass
class Chunk:
    start: int
    rows: int
    layout: int = 0
    lease: int = 0
    written: int = 0
    budget: int = 0
    slots: tuple = ()
    reference: int = 0
    restore: int = 0
    reference_copies: int = 0
    restore_copies: int = 0
    overlapping_slots: int = 0
    layers: list = field(default_factory=list)
    barriers: tuple = ()

    @property
    def end(self):
        return self.start + self.rows

    def compatible(self, other):
        # Each chunk keeps its own CPU/stream decision and token order.
        return (self.layout > 0 and other.layout > 0 and self.end == other.start and not self.barriers
                and (self.layout, self.lease, self.written, self.budget, self.slots)
                == (other.layout, other.lease, other.written, other.budget, other.slots)
                and all(a.experts("0") == b.experts("0")
                        for a, b in zip(self.layers, other.layers, strict=True)))


def require(ok):
    if not ok:
        raise ValueError("invalid or incomplete prefill trace")


def parse_layer(fields, batch):
    index, nt, classes, actions, *raw = fields
    counts = tuple(map(int, raw))
    nt = int(nt)
    require(int(index) == len(batch.layers) < 40 and 0 <= nt <= 31)
    require(len(counts) == len(classes) == len(actions) == 256)
    require(sum(counts) == 8 * batch.rows and actions.count("p") + actions.count("h") <= 16)
    for n, kind, action in zip(counts, classes, actions):
        require(0 <= n <= batch.rows and kind in "012" and action in "-pdh")
        if kind == "0":
            require(action == "-")
        else:
            require(kind == ("1" if n <= nt else "2"))
            require(action in ("-p" if kind == "1" else "dh"))
    return Layer(counts, classes, actions, nt)


def parse(lines, request=1):
    """Requests are one-based. A failed or truncated selected request is rejected."""
    seen = 0
    chunks = []
    batch = None
    require(request >= 1)
    for line in lines:
        if not line.startswith(b"QWPF1 "):
            continue
        try:
            _, event, *data = line.decode("ascii").split()
            require(line.endswith(b"\n"))
            if event == "begin":
                require(seen != request)
                seen += 1
                if seen == request:
                    pos, end = map(int, data)
                    require(0 <= pos < end)
                continue
            if seen != request:
                continue
            if event == "batch":
                (start, rows, layout, lease, written, budget, a, b, c, ref, restore,
                 references, restores, overlapping) = map(int, data)
                require(batch is None and start == pos and 64 <= rows <= layout <= 8192)
                require(0 < written <= lease <= budget and min(a, b, c, ref, restore) >= 0)
                require(a <= 2048 and b <= 6144 and c <= 2048)
                require(a * payload(0) + b * payload(8) + c * payload(32) <= budget)
                require(0 <= overlapping <= restores <= a + b + c and 0 <= references <= a + b + c)
                for count, size in ((references, ref), (restores, restore)):
                    require(count * payload(0) <= size <= count * payload(32))
                batch = Chunk(start, rows, layout, lease, written, budget, (a, b, c),
                              ref, restore, references, restores, overlapping)
            elif event == "layer":
                require(batch is not None)
                batch.layers.append(parse_layer(data, batch))
            elif event == "step":
                stop, cut, snapshot, prefix = map(int, data)
                require(pos < stop <= end and {cut, snapshot, prefix} <= {0, 1})
                if batch is None:
                    require(stop - pos < 64)
                    batch = Chunk(pos, stop - pos)
                else:
                    require(batch.end == stop and len(batch.layers) == 40)
                batch.barriers = tuple(name for name, flag in
                                       (("cut", cut), ("ram", snapshot), ("prefix", prefix)) if flag)
                chunks.append(batch)
                batch = None
                pos = stop
            elif event == "end":
                require(data == [str(end)] and pos == end and batch is None)
                return chunks
            else:
                require(False)
        except ValueError:
            raise ValueError("malformed QWPF1 request") from None
    raise ValueError("missing or incomplete QWPF1 request")


def read(path, request=1):
    with Path(path).open("rb") as lines:
        return parse(lines, request)


def groups(chunks, size):
    """Maximal compatible groups. A short suffix is always a singleton."""
    if size not in (1, 2, 4):
        raise ValueError("group size must be 1, 2 or 4")
    group = []
    for chunk in chunks:
        if group and (len(group) == size or not group[-1].compatible(chunk)):
            yield group
            group = []
        group.append(chunk)
    if group:
        yield group


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("trace", type=Path, help="private stderr capture (QWPF1)")
    parser.add_argument("--request", type=int, default=1, help="one-based prefill request")
    return parser


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    chunks = read(args.trace, args.request)
    print(json.dumps({"start": chunks[0].start, "end": chunks[-1].end,
                      "batches": sum(bool(c.layers) for c in chunks),
                      "short_suffixes": sum(not c.layers for c in chunks),
                      "boundaries": [c.end for c in chunks if c.barriers]}))
