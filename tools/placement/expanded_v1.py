"""Append missing experts to the immutable v1 prefix using disjoint QWRT captures."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from route_format import EXPERTS, LAYERS, read_routes
from solve import LAYER_BYTES, frequencies


def extend(prefix, train):
    magic, count = struct.unpack_from("<4sI", prefix)
    records = list(struct.iter_unpack("<BBHf", prefix[8:]))
    if magic != b"QV2P" or count != len(records) or count != 3642:
        raise ValueError("expected the 3642-entry bundled profile")
    ordered = [(layer, expert) for layer, _, expert, _ in records]
    seen = set(ordered)
    if len(seen) != count or any(l >= LAYERS or e >= EXPERTS for l, e in ordered):
        raise ValueError("invalid bundled pairs")
    counts = frequencies(train)
    # Rank the tail by observed hits per byte. Use stable IDs for unseen pairs.
    missing = [(l, e) for l in range(LAYERS) for e in range(EXPERTS) if (l, e) not in seen]
    missing.sort(key=lambda pair: (-counts[pair] / LAYER_BYTES[pair[0]], *pair))
    # The file stores non-increasing scores. The engine uses the order only.
    peak = max(counts[l, e] / LAYER_BYTES[l] for l, e in missing)
    scale = records[-1][3] / peak if peak else 0
    result = bytearray(struct.pack("<4sI", magic, LAYERS * EXPERTS) + prefix[8:])
    for l, e in missing:
        score = counts[l, e] / LAYER_BYTES[l] * scale
        result.extend(struct.pack("<BBHf", l, 0, e, score))
    return result, ordered + missing


def coverage(order, routes):
    hits = frequencies(routes)
    result = {}
    for mib in (5120, 6832, 7888, 9318, 13184, 16070, 17510):
        used = slots = matched = 0
        for layer, expert in order:
            size = int(LAYER_BYTES[layer])
            if used + size > mib * 1024**2:
                break
            used += size
            slots += 1
            matched += int(hits[layer, expert])
        result[mib] = dict(slots=slots, bytes=used, hits=matched, routes=routes.size)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--heldout", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    train, _ = read_routes(args.train)
    heldout, _ = read_routes(args.heldout)
    if np.array_equal(train, heldout):
        cli.error("provide independent train and held-out routes")
    prefix = (Path(__file__).resolve().parents[2] / "profiles/default.qprof").read_bytes()
    profile, order = extend(prefix, train)
    initial = order[:3642]
    tail = sorted(order[3642:], key=lambda pair: (pair[1], pair[0]))
    # Evaluate only after freezing the order. These are logical static hits,
    # before adaptive spares, temporary prefill evictions or any runtime timing.
    summary = {
        "profile_sha256": hashlib.sha256(profile).hexdigest(),
        "entries": len(order),
        "heldout_round_robin": coverage(initial + tail, heldout),
        "heldout_ranked": coverage(order, heldout),
    }
    with args.out.open("xb") as file:
        file.write(profile)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
