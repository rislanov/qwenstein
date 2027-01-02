"""Plan layer-major groups without changing the serving schedule.

python -B tools/prefill/schedule.py --tokens 130608 --chunk 8192 --ram --prefix
python -B tools/prefill/schedule.py --trace CAPTURE --cancel-at 9000

Positions are absolute and intervals are half-open. Synthetic RAM snapshots
assume cold input and sufficient cache space. Captured boundaries take priority.
"""

import argparse
import hashlib
import json
from pathlib import Path

from pftrace import Chunk, groups, read


def synthetic(tokens, chunk, cuts=(), ram=False, prefix=False):
    if tokens <= 0 or chunk not in (2048, 4096, 8192):
        raise ValueError("invalid input geometry")
    if list(cuts) != sorted(set(cuts)) or any(not 0 < x < tokens for x in cuts):
        raise ValueError("cuts must be increasing interior positions")
    last = cuts[-1] if cuts else 0
    save = None
    if prefix and tokens - last >= chunk:
        save = last + (tokens - last - 1) // chunk * chunk
    pos = snapshot = 0
    result = []
    for boundary in [*cuts, tokens]:
        while pos < boundary:
            rows = min(boundary - pos, chunk)
            # Split conservatively at a potential compact-layout transition.
            # A capture resolves fallback and actual lease geometry.
            layout = 8192 if rows > 4096 else min(chunk, 4096)
            if rows <= 1024:
                layout = 1024 if rows >= 64 else 0
            item = Chunk(pos, rows, layout)
            pos += rows
            if pos == boundary and pos < tokens:
                item.barriers += ("cut",)
            if ram and pos < boundary and pos - snapshot >= 16384:
                item.barriers += ("ram",)
                snapshot = pos
            if pos == save:
                item.barriers += ("prefix",)
            result.append(item)
    return result


def fingerprint(chunk):
    if not chunk.layers:
        return None
    digest = hashlib.sha256()
    for row in chunk.layers:
        digest.update(row.classes.encode("ascii"))
        for n in row.counts:
            digest.update(n.to_bytes(2, "little"))
    return digest.hexdigest()


def plan(chunks, size, cancel_at=None):
    """Keep the per-chunk classifier intact, even for adjacent small counts.

    A cancel position denotes progress inside a logical chunk before its
    enclosing group commits. These are native rollback boundaries only.
    Rust can rewind the whole request to the original saved prefix.
    """
    if cancel_at is not None and not chunks[0].start <= cancel_at < chunks[-1].end:
        raise ValueError("cancel position outside request")
    result = []
    cancellation = None
    for group in groups(chunks, size):
        start, end = group[0].start, group[-1].end
        result.append({
            "start": start, "commit": end, "barriers": group[-1].barriers,
            "mode": "short" if not group[0].layout else "single" if len(group) == 1 else "layer-major",
            "chunks": [{"start": c.start, "rows": c.rows, "assignment_sha256": fingerprint(c)}
                       for c in group],
        })
        if cancel_at is not None and start <= cancel_at < end:
            current = next(c for c in group if c.start <= cancel_at < c.end)
            cancellation = {"at": cancel_at, "native_group_start": start, "native_chunk_start": current.start,
                            "request_start": chunks[0].start,
                            "extra_prefix_rows_to_replay": current.start - start,
                            "at_risk_rows_upper_bound": end - start}
    return {"groups": result, "group_count": len(result), "cancel": cancellation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--tokens", type=int)
    parser.add_argument("--request", type=int, default=1)
    parser.add_argument("--chunk", type=int, choices=(2048, 4096, 8192))
    parser.add_argument("--cut", action="append", type=int, default=[])
    parser.add_argument("--ram", action="store_true", help="model cold 16K RAM checkpoints")
    parser.add_argument("--prefix", action="store_true", help="save before the last chunk")
    parser.add_argument("--cancel-at", type=int)
    args = parser.parse_args()
    if args.trace:
        if args.chunk or args.cut or args.ram or args.prefix:
            parser.error("use the captured geometry and boundaries with --trace")
        chunks = read(args.trace, args.request)
    else:
        chunks = synthetic(args.tokens, args.chunk or 8192, args.cut, args.ram, args.prefix)
    print(json.dumps({size: plan(chunks, size, args.cancel_at) for size in (1, 2, 4)}, indent=2))
