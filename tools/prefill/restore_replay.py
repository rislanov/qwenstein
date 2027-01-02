"""Replay #60 A-E at fixed placement from private #65 stderr with QW60V1.

python -B tools/prefill/restore_replay.py CAPTURE --request 1

Record default and QWEN_ON_DEMAND=1 separately. Only successful expert H2D
submissions are covered. Calls use the observed per-slot registration splits,
so estimates require the same copy strategy. Short steps are unobserved.
"""

from dataclasses import dataclass
import json

from pftrace import arguments, parse, payload, require
from workspace_layout import STRIDES, layouts


@dataclass
class Observed:
    capacity: int
    generation: int
    warm: int
    shared: int
    ring: int
    arena: int
    io: int
    qsa: int
    reference_calls: int
    reference_bytes: int
    streamed_calls: int
    streamed_bytes: int
    restore_calls: int
    restore_bytes: int
    pools: tuple


def decode(batch, lines):
    require(len(lines) == 4)
    kind, start, *fields = lines[0]
    require(kind == b"layout" and int(start) == batch.start and len(fields) == 14)
    pools = []
    for index, (line, n) in enumerate(zip(lines[1:], batch.slots, strict=True)):
        kind, pos, pool, flags = line
        require(kind == b"slots" and int(pos) == batch.start and int(pool) == index)
        if n == 0:
            require(flags == b"-")
            flags = b""
        require(len(flags) == n and all(c in b"01257df" for c in flags))
        pools.append(tuple(int(chr(c), 16) for c in flags))
    observed = Observed(*map(int, fields), tuple(pools))
    require(observed.generation in (0, 1) and observed.warm in (0, 1, 2) and observed.shared in (0, 1))
    require(batch.end <= observed.capacity and (not observed.warm or
            (batch.layout == 1024 and observed.capacity > 1024 and batch.start > 0)))
    stream = [len(layer.actions) - layer.actions.count("-") for layer in batch.layers]
    require(observed.streamed_bytes == sum(n * payload(i) for i, n in enumerate(stream)))
    require(3 * sum(stream) <= observed.streamed_calls <= 4 * sum(stream))
    require(3 * batch.reference_copies <= observed.reference_calls <= 4 * batch.reference_copies)
    references = [sum(bool(flag & 2) for flag in pool) for pool in pools]
    require(sum(references) == batch.reference_copies)
    require(sum(n * size for n, size in zip(references, STRIDES)) == batch.reference == observed.reference_bytes)
    return observed


def capture(lines, request=1):
    """Associate sidebands by request and step, including repeated start positions."""
    sidebands = []

    def records():
        seen = 0
        pending = []
        for line in lines:
            if line.startswith(b"QWPF1 begin "):
                seen += 1
            if seen == request:
                if line.startswith(b"QW60V1 "):
                    require(line.endswith(b"\n") and len(pending) < 4)
                    pending.append(line.split()[1:])
                elif line.startswith(b"QWPF1 step "):
                    sidebands.append(pending)
                    pending = []
                elif line.startswith(b"QWPF1 end "):
                    require(not pending)
            yield line

    chunks = parse(records(), request)
    result = []
    for batch, data in zip(chunks, sidebands, strict=True):
        if not batch.layout:
            require(not data)
            result.append((batch, None))
            continue
        observed = decode(batch, data)
        compare(batch, observed)  # Require exact A reconciliation before returning any data.
        result.append((batch, observed))
    return result


def compare(batch, obs):
    variants = layouts(batch.rows, batch.layout, obs.capacity, obs.shared, batch.lease)
    a = variants["A"]
    require((a.ring, a.arena, a.io, a.qsa, a.written)
            == (obs.ring, obs.arena, obs.io, obs.qsa, batch.written))
    begin = (batch.budget - batch.lease) & ~255
    result = {}
    for name, layout in variants.items():
        end = begin + layout.written
        offset = slots = calls = total = mandatory = overlap = 0
        for pool, size in zip(obs.pools, STRIDES, strict=True):
            for flag in pool:
                if flag & 2:
                    require(offset + size <= begin)
                hit = bool(flag & 1) and offset < end and offset + size > begin
                offset += size
                # A reference may replace a previously empty physical slot.
                replaced = (flag & 3) == 3
                restore = hit or replaced
                if name == "A":
                    require(restore == bool(flag & 4))
                overlap += hit
                mandatory += replaced
                if restore:
                    slots += 1
                    calls += 4 if flag & 8 else 3
                    total += size
        if name == "A":
            require(slots == batch.restore_copies and overlap == batch.overlapping_slots)
            require(total == batch.restore == obs.restore_bytes and calls == obs.restore_calls)
        result[name] = dict(rows=layout.rows, written=layout.written, restore_bytes=total,
                            restore_calls=calls, restore_slots=slots, overlap_slots=overlap,
                            mandatory_slots=mandatory, saved_slots=batch.restore_copies - slots,
                            saved_bytes=batch.restore - total, saved_calls=obs.restore_calls - calls)
    return result


def report(batch, obs):
    if obs is None:
        return dict(start=batch.start, unobserved_rows=batch.rows)
    return dict(start=batch.start, rows=batch.rows, capacity=obs.capacity, warm=obs.warm,
                generation=obs.generation, reference_bytes=obs.reference_bytes,
                reference_calls=obs.reference_calls, streamed_bytes=obs.streamed_bytes,
                streamed_calls=obs.streamed_calls, variants=compare(batch, obs))


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    with args.trace.open("rb") as lines:
        print(json.dumps([report(*pair) for pair in capture(lines, args.request)], indent=2))
