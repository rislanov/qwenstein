"""Combine #60 workspace variants with #65 group staging (bytes, no timings).

python -B tools/prefill/group_workspace.py --rows 8192 --capacity 262144 --slots 392 1194 424
python -B tools/prefill/group_workspace.py --trace CAPTURE --request 1 --extra-mib 5

Stage earlier chunks above the largest live workspace for the whole group.
Charge checkpoint/allocator costs separately via --extra-mib. Negative margins
require a different policy. Displacement then describes physical capacity at
a hypothetical larger lease, not a prediction of resident owners or transfers.
"""

import argparse
import json
from pathlib import Path

from memory import MIB, align, estimate, geometry
from restore_replay import capture
from workspace_layout import layouts

MODES = ("residual", "inputs", "ordered")


def price(group, capacity, shared, mode, extra=0):
    if sum(chunk.rows for chunk in group) > capacity:
        raise ValueError("group exceeds context capacity")
    if mode not in MODES:
        raise ValueError("unknown staging mode")
    stages = [layouts(c.rows, c.layout, capacity, shared, c.lease) for c in group]
    result = {}
    for stage in stages[0]:
        active = max(align(options[stage].used) for options in stages)
        written = max(options[stage].written for options in stages)
        lease = group[0].lease
        # Reuse only the existing tail. Neither QSA scratch nor any ring slot
        # is available while another chunk is still in flight.
        model = estimate(group, extra, lease - active, mode == "ordered", mode == "residual")
        staged = model["extra_bytes"]
        margin = lease - active - staged
        bound = max(written, active + staged)
        result[stage] = dict(active=active, staged=staged, margin=margin,
                             fits_fixed_lease=margin >= 0,
                             untouched_tail=lease - bound if margin >= 0 else None,
                             displaced_slots=model["displaced_slots"],
                             over_budget=model["over_budget"])
    return result


def compatible(left, right):
    a, x = left
    b, y = right
    if not a.compatible(b):
        return False
    if x is None or y is None:
        return x is y
    # Only occupancy is known at entry. Upload/restore outcomes depend on
    # routes. The generation is a table index and cannot prove owner identity.
    if (x.capacity, x.shared, x.warm, x.generation) != (y.capacity, y.shared, y.warm, y.generation):
        return False
    return all((u & 1) == (v & 1) for p, q in zip(x.pools, y.pools, strict=True)
               for u, v in zip(p, q, strict=True))


def scenarios(pairs, limit, mode, extra=0, capacity=None, shared=False):
    if limit not in (1, 2, 4):
        raise ValueError("invalid group limit")
    i = 0
    while i < len(pairs):
        first, obs = pairs[i]
        if not first.layout:
            yield dict(start=first.start, unobserved_rows=first.rows)
            i += 1
            continue
        j = i + 1
        while j < min(i + limit, len(pairs)) and compatible(pairs[j - 1], pairs[j]):
            j += 1
        group = [c for c, _ in pairs[i:j]]
        variants = price(group, obs.capacity if obs else capacity,
                         obs.shared if obs else shared, mode, extra)
        yield dict(start=first.start, rows=[c.rows for c in group], lease=first.lease, variants=variants)
        i = j


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--rows", type=int, choices=(2048, 4096, 8192))
    parser.add_argument("--slots", nargs=3, type=int)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--budget-mib", type=int)
    parser.add_argument("--extra-mib", type=int, default=0)
    parser.add_argument("--request", type=int, default=1)
    args = parser.parse_args()
    if args.trace:
        if args.shared or any(x is not None for x in (args.capacity, args.slots, args.budget_mib)):
            parser.error("trace supplies geometry")
        with args.trace.open("rb") as lines:
            pairs = capture(lines, args.request)
    else:
        if args.slots is None or args.capacity is None:
            parser.error("synthetic groups require --slots and --capacity")
        if args.rows == 2048 and not args.shared:
            parser.error("2048 rows require --shared")
        if args.capacity < args.rows:
            parser.error("capacity must fit a full chunk")
        lease = (768 if args.rows == 2048 else 1328) if args.shared else None
        pairs = [(c, None) for c in geometry(args.rows, args.slots, args.budget_mib, lease)]
    results = {}
    for n in (1, 2, 4):
        if not args.trace and n * args.rows > args.capacity:
            results[n] = {"unavailable": "group exceeds context capacity"}
            continue
        sample = pairs if args.trace else pairs[:n]
        results[n] = {mode: list(scenarios(sample, n, mode, args.extra_mib * MIB,
                                           args.capacity, args.shared)) for mode in MODES}
    print(json.dumps(results, indent=2))
