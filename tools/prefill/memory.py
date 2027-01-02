"""Estimate extra memory for a staged layer-major group at fixed VRAM reserve.

python -B tools/prefill/memory.py --rows 8192 --slots 581 1644 558
python -B tools/prefill/memory.py --trace CAPTURE --request 1

The current chunk already has scratch. Price residuals alone for sequential
two_bank_stream, or include saved MoE inputs for deferred projections.
Use --ordered-output for ideal_stream_union with a bank-major ordered merge.
This includes all eight pending down results and shared output and scale.
Additional checkpoint, recurrent and allocator costs must be priced separately.
Slot counts describe physical capacity, not identity or actual occupancy.
"""

import argparse
import json
from pathlib import Path

from pftrace import Chunk, groups, payload, read

MIB = 1 << 20
SIZES = (payload(0), payload(8), payload(32))


def align(n):
    return (n + 255) & ~255


def staged(rows):
    # c2.cuh, qw_route_observation, QvMoeStream::map. No token embeddings
    # after PLE, no second full down workspace, no duplication of model state.
    return {
        "residual": align(rows * 8192 * 4),
        "mixed": align(rows * 2048 * 4),
        "write_gate": align(rows * 4 * 4),
        "routes": align(rows * 104),
        "indices": 2 * align(rows * 8 * 4),
        "counts_offsets_classes": align(256 * 4) + align(257 * 4) + align(256),
    }


def remaining(slots, budget, lease):
    # qw_slots_configure lays out consecutive pools. A straddling slot is lost.
    limit = (budget - lease) & ~255
    kept = []
    for n, size in zip(slots, SIZES, strict=True):
        kept.append(max(0, min(n, limit // size)))
        limit -= n * size
    return kept


def estimate(group, extra=0, headroom=0, ordered=False, residual_only=False):
    """Price one group. Headroom must already exclude the required VRAM reserve."""
    first = group[0]
    if not first.layout:
        return {"start": first.start, "short_rows": first.rows}
    if extra < 0 or headroom < 0:
        raise ValueError("negative memory allowance")
    # The last chunk uses the original workspace. Earlier chunks remain staged.
    components = {key: 0 for key in staged(1)}
    for chunk in group[:-1]:
        for name, n in staged(chunk.rows).items():
            components[name] += n
    if residual_only:
        components = {"residual": components["residual"]}
    if ordered:
        components["pending_down"] = sum(align(c.rows * 8 * 2048 * 4) for c in group[:-1])
        components["shared"] = sum(align(c.rows * 2048 * 4) + align(c.rows * 4) for c in group[:-1])
    components["additional_overhead"] = align(extra) if len(group) > 1 else 0
    needed = sum(components.values())
    lease = first.lease + align(max(0, needed - headroom))
    before = remaining(first.slots, first.budget, first.lease)
    after = remaining(first.slots, first.budget, lease)
    lost = [a - b for a, b in zip(before, after)]
    return {
        "start": first.start, "rows": [c.rows for c in group],
        "staging": "ordered" if ordered else "residual" if residual_only else "inputs",
        "components": components, "extra_bytes": needed, "lease_bytes": lease,
        "over_budget": max(0, lease - first.budget),
        "slots_before": before, "slots_after": after, "displaced_slots": lost,
        "displaced_payload": sum(n * size for n, size in zip(lost, SIZES)),
        "fits_without_displacement": lease <= first.budget and not any(lost),
        # With one device workspace, even the final residual must leave it
        # before the first chunk can run at the next layer.
        "residual_spill_roundtrip_bytes": (2 * 39 * sum(align(c.rows * 8192 * 4) for c in group)
                                           if len(group) > 1 else 0),
    }


def geometry(rows, slots, budget_mib=None, lease_mib=None):
    if rows not in (2048, 4096, 8192) or any(
            n < 0 or n > cap for n, cap in zip(slots, (2048, 6144, 2048), strict=True)):
        raise ValueError("invalid rows or slot counts")
    occupied = sum(n * size for n, size in zip(slots, SIZES))
    budget = occupied if budget_mib is None else budget_mib * MIB
    if lease_mib is None:
        lease_mib = {2048: 768, 4096: 1536, 8192: 2688}[rows]
    lease = lease_mib * MIB
    if budget < occupied or not 0 < lease <= budget:
        raise ValueError("baseline does not fit")
    return [Chunk(i * rows, rows, rows, lease, lease, budget, tuple(slots)) for i in range(4)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--rows", type=int, choices=(2048, 4096, 8192))
    parser.add_argument("--request", type=int, default=1)
    parser.add_argument("--slots", nargs=3, type=int, help="three physical pool sizes")
    parser.add_argument("--budget-mib", type=int, help="default: exact occupied slot bytes")
    parser.add_argument("--lease-mib", type=int, help="override standard lease for compact layouts")
    parser.add_argument("--extra-mib", type=int, default=0, help="other group memory including checkpoints")
    parser.add_argument("--headroom-mib", type=int, default=0, help="free beyond the reserve")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--residual-only", action="store_true", help="sequential two-bank policy")
    mode.add_argument("--ordered-output", action="store_true", help="include pending outputs for ordered merge")
    args = parser.parse_args()
    if args.trace:
        if any(x is not None for x in (args.slots, args.budget_mib, args.lease_mib)):
            parser.error("trace already supplies the memory geometry")
        chunks = read(args.trace, args.request)
    elif args.slots is None:
        parser.error("--rows requires --slots")
    else:
        chunks = geometry(args.rows, args.slots, args.budget_mib, args.lease_mib)
    print(json.dumps({size: [estimate(g, args.extra_mib * MIB, args.headroom_mib * MIB,
                                     args.ordered_output, args.residual_only)
                              for g in groups(chunks if args.trace else chunks[:size], size)]
                      for size in (1, 2, 4)}, indent=2))
