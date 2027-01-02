"""Window-local counterfactuals on a fixed trace. Times are nanoseconds.

python -B tools/prefill/profile_critical.py timeline.sqlite TRACE_DIRECTORY > private.json

Hold unknown launch gaps and stream order fixed. Infer arrival dependencies
from #65 bank order and completion fences from synchronous runtime calls.
A CPU job keeps its observed ring-to-wait readiness delay. This is a
sensitivity model, not a measurement or an independently validated forecast.
Never add savings. No contention, cache or grouping overhead is predicted.
"""

from collections import defaultdict
import json
import math
import re

from profile_series import require
from profile_sqlite import UPLOADS, analyze, arguments
from pftrace import payload

# Multipliers are deliberately explicit, including the placement penalty.
CASES = {
    "63_low_half": {"low": .5},
    "64_setup_half": {"setup": .5},
    "17_extra_submits_free": {"submit": 0},
    "60_E_restore_removed": {"restore": 0},
    "65_pair_repeat_free": {"repeat": 0},
    "47_wait_half": {"wait": .5},
    "47_wait_half_mapped_plus25": {"wait": .5, "mapped": 1.25},
    "63_and_60": {"low": .5, "restore": 0},
}
RING = re.compile(r"\b(?:k_ring|k_prefill_ring)\b")


def extra_calls(events):
    """Coalescing sensitivity. Keep each registration start when known.

    For opaque reference and restore slots three plane calls cannot rule
    out an exactly aligned internal boundary. Their saving is optimistic.
    """
    if len(events) not in (3, 4):
        return set()
    first = events[0]
    if first.tag == "streamed":
        layer, expert = first.key
        offset = sum(256 * payload(i) for i in range(layer)) + expert * payload(layer)
        extra = set()
        for i, e in enumerate(events):
            if i and offset % (1 << 30):
                extra.add(e.api)
            offset += e.size
        return extra
    # A fourth call identifies a split plane. Keep the first call after
    # the split, wherever that falls in the gate/up/down sequence.
    extra = {e.api for e in events[1:]}
    if len(events) == 4:
        gate = (557056, 589824, 720896)[first.key[0]]
        for i, e in enumerate(events[:3]):
            if i == 2 or e.size < gate:
                extra.discard(events[i+1].api)
                break
    return extra


def tasks(win, gaps=None):
    by_api = defaultdict(list)
    for e in win.events:
        by_api[e.api].append(e)
    streams, uploads, projects = {}, {}, {}
    previous, ring, reference = None, None, None
    latest_upload = None
    extra = set()
    groups = defaultdict(list)
    for e in win.events:
        if e.kind == "h2d" and e.tag in UPLOADS:
            groups[e.tag, e.key].append(e)
    for submissions in groups.values():
        extra.update(extra_calls(submissions))
    # Node 0 is the start of the window. A node contains the observed finish,
    # duration, scaling key and predecessors. All predecessors are earlier nodes.
    nodes = [(win.start, 0, "", (), None)]

    def node(end, duration, key, parents, ready=None):
        require(duration >= 0 and all(nodes[p][0] <= end - duration for p in parents),
                "inconsistent stream or dependency order")
        nodes.append((end, duration, key, parents, ready))
        return len(nodes) - 1

    # In this workload all kernels run on compute. The second of the
    # three restore-phase fences is the explicit copy-stream drain.
    compute = {e.stream for e in win.events if e.kind in ("kernel", "wait")}
    require(len(compute) <= 1, "unknown compute streams")
    restore_fences = 0
    host = 0
    for i, (a, b, _, api, tag) in enumerate(win.calls):
        begin = node(a, 0, "", (host,))
        operations = by_api[i]
        key = "submit" if i in extra else ""
        if len(operations) == 1:
            if operations[0].saved:
                key = "restore"
            elif operations[0].repeat:
                key = "repeat"
        parents = [begin]
        duration = b - a
        if "Synchronize" in api:
            # A host fence can overlap with queued work. Only charge the
            # residual CPU time after the last observed completion in the call.
            if tag == "restore_phase":
                restore_fences += 1
            copy_only = tag == "restore_phase" and restore_fences == 2
            for stream, tail in streams.items():
                if compute and "DeviceSynchronize" not in api and (stream in compute) == copy_only:
                    continue
                require(nodes[tail][0] <= b, "fence precedes stream completion")
                parents.append(tail)
            duration = b - max(nodes[p][0] for p in parents)
        host = node(b, duration, key, parents)
        for e in operations:
            deps = [begin, streams.get(e.stream, 0)]
            key = ""
            ready = None
            if e.kind == "h2d" and e.tag == "arrivals":
                # Order in streamed(): consumed prefetched experts first,
                # then ascending demand IDs in groups of 16.
                bank = e.layer, e.key[0]
                experts = win.arrivals[bank]
                require(len(experts) == e.key[1], "wrong arrival width")
                deps.extend(uploads[(e.layer, expert)] for expert in experts)
            if e.kind == "kernel":
                if e.tag == "mmq_low":
                    key = "low"
                elif e.tag in ("pack", "tiles", "repack"):
                    key = "setup"
                elif "k_stage_mapped_reference" in e.name:
                    key = "mapped"
            elif e.kind == "wait":
                key = "wait"
                ready = ring
                ring = None
            elif e.saved:
                key = "restore"
            elif e.repeat:
                key = "repeat"
            if e.kind == "h2d" and e.tag == "streamed":
                # Do not recycle a physical bank before the prior scatter.
                prior = win.reused.get(e.key)
                if prior is not None:
                    deps.append(projects[prior])
            if win.kind == "batch" and "publish_slot_generation" in e.name and latest_upload is not None:
                # weights.cu records ctx.copied after the entry table or final restore.
                deps.append(latest_upload)
            if e.bank == 0 and reference is not None:
                deps.append(reference)
            if gaps is not None:
                gaps.append(e.start - max(nodes[p][0] for p in deps))
            current = node(e.end, e.end-e.start, key, deps, ready)
            streams[e.stream] = current
            if e.kind == "h2d":
                latest_upload = current
            if e.kind == "h2d" and e.tag == "reference":
                reference = current
            if e.kind == "h2d" and e.tag == "streamed":
                uploads[e.key] = current
            if e.tag == "scatter" and e.bank > 0:
                projects[e.layer, e.bank-1] = current
            if RING.search(e.name):
                ring = current
            previous = current
    require(previous is not None, "no GPU activity")
    node(max([win.end, *(nodes[p][0] for p in streams.values())]), 0, "", [host, *streams.values()])
    return nodes


def solve(nodes, factors):
    require(all(math.isfinite(v) and v >= 0 for v in factors.values()), "invalid scale")
    times = [nodes[0][0]]
    for end, duration, key, parents, ready in nodes[1:]:
        # Preserve measured residual delays relative to the critical predecessor.
        gap = end - duration - max(nodes[p][0] for p in parents)
        start = max(times[p] for p in parents) + gap
        cost = round(duration * factors.get(key, 1))
        if ready is not None:
            # Earlier compute completion exposes more waiting. Additional
            # mapped reads may hide that wait or become the new bottleneck.
            finish = max(start, times[ready] + end - nodes[ready][0] - duration + cost)
        else:
            finish = start + cost
        times.append(finish)
    return times[-1] - times[0]


def replay(win, factors):
    return solve(tasks(win), factors)


def scenarios(win):
    if win.missing:
        return dict(eligible=False, reason="unmatched CUDA launches")
    try:
        gaps = []
        nodes = tasks(win, gaps)
        base = nodes[-1][0] - nodes[0][0]
        require(solve(nodes, {}) == base, "baseline reconstruction failed")
    except (ValueError, KeyError):
        return dict(eligible=False, reason="incomplete dependency evidence")
    # A single unexplained launch delay above 10% of the window can
    # dominate a scenario. Keep the raw partition but withhold predictions.
    info = dict(max_launch_gap_ns=max(gaps), sum_launch_gaps_ns=sum(gaps))
    if max(gaps)*10 > base:
        return dict(eligible=False, reason="large unexplained launch gap", **info)
    return dict(eligible=True, baseline_ns=base, validated=False, **info,
                savings_ns={key: base-solve(nodes, f) for key, f in CASES.items()})


if __name__ == "__main__":
    args = arguments().parse_args()
    print(json.dumps(analyze(args.sqlite, args.trace, scenarios)))
