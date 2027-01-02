"""Estimate H2D expert payload at fixed routing. No latency or overlap is inferred.

Run with python -B tools/prefill/replay.py CAPTURE [--request 1].
The two-bank model is a candidate policy. It starts each layer group empty,
retains at most 32 experts and consumes hits before recycling whole banks.
Price sequential reuse with memory.py --residual-only. The union bound
requires simultaneous staging. Price ordered merge with --ordered-output.
"""

import json

from pftrace import arguments, groups, payload, read


def observed(chunks):
    totals = dict(demand=0, prefetch=0, unused_prefetch=0, ring_hits=0,
                  reference=0, restore=0, uploads=0, reference_copies=0,
                  restore_copies=0, overlapping_slots=0)
    for chunk in chunks:
        totals["reference_copies"] += chunk.reference_copies
        totals["restore_copies"] += chunk.restore_copies
        totals["overlapping_slots"] += chunk.overlapping_slots
        totals["reference"] += chunk.reference
        totals["restore"] += chunk.restore
        for layer, row in enumerate(chunk.layers):
            size = payload(layer)
            for action in row.actions:
                if action in "phd":
                    totals["uploads"] += 1
                    totals["prefetch" if action in "ph" else "demand"] += size
                if action == "p":
                    totals["unused_prefetch"] += size
                if action == "h":
                    totals["ring_hits"] += 1
    totals["total"] = sum(totals[k] for k in ("demand", "prefetch", "reference", "restore"))
    return totals


def banks(demands, ahead=()):
    """Prefetch into the first bank, then alternate 16-slot writes after consumption."""
    slots = [set(ahead), set()]
    if len(slots[0]) > 16:
        raise ValueError("prefetch exceeds one bank")
    uploads = len(slots[0])
    next_bank = int(bool(uploads))
    hits = 0
    unused = slots[0].copy()
    evicted = 0
    for need in demands:
        present = slots[0] | slots[1]
        hits += len(need & present)
        unused -= need
        missing = sorted(need - present)
        for i in range(0, len(missing), 16):
            block = set(missing[i:i + 16])
            slots[next_bank] = block
            # Evicted predictions cannot count as later hits.
            if next_bank == 0:
                evicted += len(unused)
                unused.clear()
            next_bank ^= 1
            uploads += len(block)
    return uploads, hits, evicted + len(unused)


def simulate(chunks, size, lookahead):
    if not 0 <= lookahead <= 16:
        raise ValueError("lookahead must fit one 16-expert bank")
    streamed = union = predicted = unused = hits = overhead = count = ungrouped = 0
    previous = None
    for group in groups(chunks, size):
        if not group[0].layers:
            previous = None
            continue
        count += 1
        # Each batch pays for its own reference loads and final restores.
        # The largest set is a floor. Attainability depends on slot identity.
        overhead += max(c.reference for c in group) + max(c.restore for c in group)
        for layer in range(40):
            needs = [c.layers[layer].experts("2") for c in group]
            weight = payload(layer)
            ungrouped += sum(map(len, needs)) * weight
            streamed += banks(needs)[0] * weight
            union += len(set.union(*needs)) * weight
            ahead = []
            if previous is not None and layer:
                # Only a completed group's last chunk is known before this layer.
                past = previous.layers[layer]
                candidates = past.experts("2") - group[0].layers[layer].experts("0")
                ahead = sorted(candidates, key=lambda e: (-past.counts[e], e))[:lookahead]
            copies, _, waste = banks(needs, ahead)
            predicted += copies * weight
            hits += len(ahead) - waste
            unused += waste * weight
        previous = group[-1]

    base = observed(chunks)
    current = base["demand"] + base["prefetch"]
    return dict(batch_groups=count, retained_lease_floor=current + overhead,
                two_bank_stream=streamed, predicted_stream=predicted,
                predictions_used=hits, unused_prediction_bytes=unused,
                ideal_stream_union=union, ideal_total_floor=union + overhead,
                grouping_only_ideal_savings=ungrouped - union,
                current_minus_floor=base["total"] - union - overhead)


def report(chunks, lookahead):
    return {"units": "expert payload bytes except counts, excluding short suffixes",
            "short_rows": sum(c.rows for c in chunks if not c.layers),
            "observed": observed(chunks), "lookahead": lookahead,
            "models": {n: simulate(chunks, n, lookahead) for n in (1, 2, 4)}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--lookahead", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(report(read(args.trace, args.request), args.lookahead), indent=2))
