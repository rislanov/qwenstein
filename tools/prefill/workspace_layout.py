"""CPU oracle for #60. All offsets are bytes from the fixed logical lease.

python -B tools/prefill/workspace_layout.py --capacity 262144 --rows 103 --layout 1024

Supply the observed A layout. Ordinary layouts use min(capacity, 4096).
1024 below that limit denotes a compact extension, 8192 a joined batch.
--shared selects an already shared compact-device ring, including its 2048-row
fallback. The model predicts reserved regions. Device writes need validation.
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json

from pftrace import payload

MIB = 1 << 20
STRIDES = tuple(payload(layer) for layer in (0, 8, 32))


def align(n):
    return (n + 255) & ~255


@dataclass(frozen=True)
class Layout:
    rows: int
    ring: int
    arena: int
    io: int
    qsa: int
    low: int
    packed: int
    written: int
    lease: int

    @property
    def used(self):
        return self.arena + self.io

    @property
    def fits(self):
        return self.qsa <= self.ring and self.used <= self.written <= self.lease

    @property
    def down_pack_fits(self):
        # #64: retain both halves of packed and allow the final partial MMQ tile.
        return (8 * self.rows + 31) * (512 // 128) * 144 <= self.packed // 2


def measure(n, capacity, shared, low_part, lease):
    pairs = 8 * n
    mixed = n * 2048 * 4
    down = pairs * 2048 * 4
    low = mixed if low_part else 0
    packed = pairs * (2048 // 128) * 144
    # Independent sum of the regions in prefill_layout.hpp. Gate aliases bank_down.
    ring = sum(map(align, (
        mixed, n * 4 * 4, n * 256 * 4, n * 104,
        256 * 4, 257 * 4, 256 * 4, pairs * 4, pairs * 4, 256,
        256 * 4, 257 * 4, pairs * 4, pairs * 512 * 4,
        down, down, down, low, packed, (pairs // 32 + 256) * 16,
        mixed, n * 4, 2572,
    )))
    arena = ring + 64 * (max(STRIDES) if shared else sum(STRIDES))
    # Input rows and head logits share storage after PLE. Attention uses at
    # most 4096 rows, and must end before the first prefetched expert.
    io = n * 8192 * 4 + max(n * 2568, 16 * 248320 * 4)
    groups = capacity // 4
    qsa = min(n, 4096) * ((8192 + 512 + 4) * 4 + 128 * 2)
    if groups > 512:
        qsa += groups * 128 * 4
    return Layout(n, ring, arena, io, qsa, low, packed, arena + io, lease)


def layouts(rows, layout, capacity, shared=False, lease=None):
    ordinary = min(capacity, 4096)
    compact = layout == 1024 and ordinary > layout
    supported = layout in (ordinary, 8192) or compact or (shared and layout == 2048)
    if not (64 <= rows <= layout <= capacity <= 1048576 and supported
            and (layout == 8192) == (rows > 4096)):
        raise ValueError("unsupported batch geometry")
    if shared and not (65536 < capacity <= 131072 and layout <= 4096):
        raise ValueError("invalid compact device profile")
    # A short layout can also come from the 2048-row compact fallback.
    default = (2688 if layout == 8192 else 1536) * MIB
    if shared:
        default = (768 if layout == 2048 else 1328) * MIB
    if lease is None:
        lease = default
    if lease != default and not (shared and layout == 1024 and lease == 768 * MIB):
        raise ValueError("inconsistent lease")
    b = measure(layout, capacity, shared, True, lease)
    if not b.fits:
        raise ValueError("baseline does not fit")
    a = b if compact else replace(b, written=lease)
    c = measure(layout, capacity, shared, capacity <= 4096, lease)
    if not c.fits:
        c = b
    d = measure(layout, capacity, True, bool(c.low), lease)
    e = d
    if compact:
        for n in (256, 512):
            if n >= rows:
                candidate = measure(n, capacity, True, bool(c.low), lease)
                if candidate.fits:
                    e = candidate
                    break
    return dict(A=a, B=b, C=c, D=d, E=e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--lease-mib", type=int)
    args = parser.parse_args()
    result = layouts(args.rows, args.layout, args.capacity, args.shared,
                     None if args.lease_mib is None else args.lease_mib * MIB)
    print(json.dumps({s: dict(asdict(x), used=x.used, fits=x.fits, down_pack_fits=x.down_pack_fits)
                      for s, x in result.items()}, indent=2))
