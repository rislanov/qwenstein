"""Analyze a single-process Nsight Systems export with the #60/#65 sidebands.

nsys export --type sqlite -o timeline timeline.nsys-rep
python -B tools/prefill/profile_sqlite.py timeline.sqlite TRACE_DIRECTORY > private.json

All intervals are nanoseconds. GPU activities are attributed to the submitting
runtime call, never to the range nearest their GPU timestamp. A window is a
native call. CPU worker durations have no shared epoch and stay separate.
"""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sqlite3

from group_workspace import compatible, price
from profile_series import require
from restore_replay import capture, compare
from workspace_layout import STRIDES

ROOTS = {"batch", "step", "window", "adapt_counts", "adapt_swap", "adapt_advance"}
UPLOADS = {"streamed", "restore", "reference"}
WAIT = re.compile(r"\b(?:k_wait|k_prefill_wait)\b")


@dataclass(slots=True)
class Event:
    start: int
    end: int
    stream: int
    kind: str
    name: str
    size: int
    api: int
    tag: str
    layer: int = -1
    key: tuple = ()
    bank: int = -1
    projection: str = ""
    saved: bool = False
    repeat: bool = False


@dataclass
class Window:
    kind: str
    position: int
    rows: int
    start: int
    end: int
    events: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    missing: int = 0
    barriers: tuple = ()
    arrivals: dict = field(default_factory=dict)
    reused: dict = field(default_factory=dict)


def rows(db):
    # Index a private temp table rather than altering the export. One CUDA
    # process and one device/context per workload are required.
    db.execute("pragma trusted_schema=off")
    names = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    prefix = "CUPTI_ACTIVITY_KIND_"
    require({"NVTX_EVENTS", "StringIds", *[prefix + t for t in ("RUNTIME", "KERNEL", "MEMCPY")]}
            <= names, "missing Nsight runtime, node, copy or NVTX tables")
    gpu = []
    for table, payload in [
        ("KERNEL", "'kernel', demangledName, 0"),
        ("MEMCPY", "'copy', copyKind, bytes"),
        ("MEMSET", "'set', 0, bytes"),
    ]:
        if prefix + table in names:
            gpu.append(f"select start,end,globalPid,correlationId,streamId,{payload} from {prefix}{table}")
    db.execute("create temp table activity(a,b,pid,corr,stream,kind,name,size)")
    db.execute("insert into activity " + " union all ".join(gpu))
    db.execute("create index temp.gpu_call on activity(corr)")
    pids = list(db.execute("select distinct pid from activity"))
    require(len(pids) == 1 and pids[0][0] is not None, "expected one CUDA process")
    pid = pids[0][0]
    db.execute("""create temp table ranges as
        select n.start a, n.end b, n.globalTid tid, coalesce(n.text,s.value) label
        from NVTX_EVENTS n left join StringIds s on s.id=n.textId
        where coalesce(n.text,s.value) like 'qw19/%'""")
    threads = list(db.execute("select distinct tid from ranges"))
    require(len(threads) == 1 and threads[0][0] & ~0xffffff == pid, "expected one marked CUDA host thread")
    tid = threads[0][0]
    tags = db.execute("select a,b,label from ranges order by a,b desc")
    # A graph launch can own many kernel nodes. Keep the parent API once.
    calls = db.execute("""
        select r.start,r.end,r.correlationId,s.value,g.a,g.b,g.stream,g.kind,
               case when g.kind='kernel' then k.value else g.name end,g.size
        from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id
        left join activity g on r.correlationId=g.corr
        left join StringIds k on g.kind='kernel' and g.name=k.id
        where r.globalTid=? order by r.start,r.end,r.correlationId,g.a""", (tid,))
    current = next(calls, None)
    stack = []
    for a, b, label in tags:
        require(b is not None and b >= a, "incomplete NVTX range")
        while current and current[0] < a:
            while stack and stack[-1][1] <= current[0]:
                stack.pop()
            if stack:
                yield stack, current
            current = next(calls, None)
        while stack and stack[-1][1] <= a:
            stack.pop()
        _, tag, x, y = label.split("/")
        require(not stack or b <= stack[-1][1], "crossed NVTX ranges")
        stack.append((a, b, tag, int(x), int(y)))
        if tag in ROOTS:
            require(len(stack) == 1, "nested profile window")
            yield stack, None
    while current and stack:
        while stack and stack[-1][1] <= current[0]:
            stack.pop()
        if stack:
            yield stack, current
        current = next(calls, None)


def windows(db):
    win = None
    capturing = False
    for stack, row in rows(db):
        start, end, kind, pos, n = stack[0]
        if row is None:
            require(not capturing, 'unfinished stream capture')
            if win:
                require(all(e.end <= start for e in win.events), "GPU tail crosses next window")
                yield win
            win = Window(kind, pos, n, start, end)
            continue
        if kind not in ROOTS:
            continue
        a, b, corr, api, t, u, stream, op, name, size = row
        require(start <= a <= b <= end, "API outside marked window")
        if not win.calls or win.calls[-1][:3] != (a, b, corr):
            win.calls.append((a, b, corr, api, stack[-1][2]))
        if api.startswith("cudaStreamBeginCapture"):
            require(not capturing, "nested stream capture")
            capturing = True
        elif api.startswith("cudaStreamEndCapture"):
            require(capturing, "orphan stream capture end")
            capturing = False
        if t is None:
            if not capturing and api.startswith(("cudaLaunchKernel", "cudaGraphLaunch", "cudaMemcpyAsync")):
                win.missing += 1
            continue
        require(a <= t <= u and name is not None, "invalid GPU activity or symbol")
        tags = {tag: (x, y) for _, _, tag, x, y in stack}
        tag = stack[-1][2]
        if op == "copy":
            op = {1: "h2d", 2: "d2h", 8: "d2d"}.get(name, "other_copy")
            name = op
        elif op == "kernel" and WAIT.search(name):
            op = "wait"
        elif op == "set":
            name = "memset"
        # A prefetch targets the next layer while its parent is still running.
        layer = tags.get("streamed", tags.get("layer", (-1,)))[0]
        proj = next((p for p in ("gate", "up", "down") if p in tags), "")
        win.events.append(Event(t, u, stream, op, name, size, len(win.calls)-1,
                                tag, layer, tags[tag], tags.get("project", (-1,))[0], proj))
    require(win is not None and not capturing, "missing or incomplete profile windows")
    yield win


def banks(win, batch, shared=False):
    # Replay the physical writes in prefill_stream.cu, including unused
    # prefetches and reuse of the same half-ring two layers later.
    consumed = {}
    for index, layer in enumerate(batch.layers):
        pool = 0 if shared or index < 8 else 1 if index < 32 else 2
        half = pool, index % 2

        def write(slot, expert, bank):
            prior = consumed.pop((half, slot), None)
            if prior is not None:
                win.reused[index, expert] = prior
            if bank is not None:
                consumed[half, slot] = (index, bank)

        ahead = [i for i, a in enumerate(layer.actions) if a in "hp"]
        hits = [i for i in ahead if layer.actions[i] == "h"]
        require(len(ahead) <= 16, "oversized prefetch")
        for slot, expert in enumerate(ahead):
            write(slot, expert, 0 if expert in hits else None)
        if hits:
            win.arrivals[index, 0] = hits
        demand = [i for i, action in enumerate(layer.actions) if action == "d"]
        for start in range(0, len(demand), 16):
            bank = int(bool(hits)) + start//16
            win.arrivals[index, bank] = demand[start:start+16]
            for slot, expert in enumerate(win.arrivals[index, bank]):
                write((bank % 2)*16 + slot, expert, bank)


def retained(layer):
    # Same empty-start, whole-bank replacement policy as #65 replay.banks.
    # Preserve the last two blocks, including a partial final block.
    ids = sorted(layer.experts("2"))
    return set(ids[max(0, ((len(ids)+15)//16 - 2) * 16):])


def reconcile(win, batch, obs):
    require(obs is not None and (win.position, win.rows) == (batch.start, batch.rows), "wrong batch")
    require(not win.missing, "unmatched prefill submissions")
    banks(win, batch, obs.shared)
    win.barriers = batch.barriers
    variants = compare(batch, obs)
    offsets = [0, batch.slots[0] * STRIDES[0], sum(n*s for n, s in zip(batch.slots[:2], STRIDES))]
    limit = ((batch.budget - batch.lease) & ~255) + variants["E"]["written"]
    copies, sizes, streams, slots = Counter(), Counter(), Counter(), Counter()
    for e in win.events:
        if e.tag not in UPLOADS or e.kind != "h2d":
            continue
        copies[e.tag] += 1
        sizes[e.tag] += e.size
        pool, slot = e.key
        if e.tag == "streamed":
            streams[e.key] += e.size
        else:
            require(0 <= pool < 3 and 0 <= slot < batch.slots[pool], "invalid slot")
            slots[e.tag, pool, slot] += e.size
            flags = obs.pools[pool][slot]
            require(flags & (2 if e.tag == "reference" else 4), "wrong slot reason")
            if e.tag == "restore":
                e.saved = not flags & 2 and offsets[pool] + slot * STRIDES[pool] >= limit
    for (_, pool, _), size in slots.items():
        require(size == STRIDES[pool], "incomplete or duplicated physical upload")
    for tag in UPLOADS:
        require((copies[tag], sizes[tag]) == (getattr(obs, tag + "_calls"), getattr(obs, tag + "_bytes")),
                "expert uploads differ from #60")
    expected = {(i, j): STRIDES[0 if i < 8 else 1 if i < 32 else 2]
                for i, layer in enumerate(batch.layers) for j, act in enumerate(layer.actions) if act != "-"}
    reads = Counter(e.layer for e in win.events if e.tag == "route_reads" and e.kind == "d2h")
    require(reads == Counter({i: 4 for i in range(40)}), "missing routing transfers")
    require(streams == expected, "streamed experts differ from #65")
    require(sum(e.size for e in win.events if e.saved) == variants["E"]["saved_bytes"], "restore mismatch")
    return variants


def metrics(win):
    # Sweep disjoint intervals. API sync time may overlap all GPU categories.
    changes, phases, symbols, transfers = [], Counter(), Counter(), Counter()
    by_layer, banks, submitted, copied = Counter(), Counter(), Counter(), Counter()
    calls, payloads = Counter(), set()
    for e in win.events:
        if e.layer >= 0:
            by_layer[f"{e.layer}/{e.tag}"] += e.end - e.start
        if e.bank >= 0 and e.kind == "kernel":
            pool = 0 if e.layer < 8 else 1 if e.layer < 32 else 2
            banks[f"{pool}/{'resident' if not e.bank else 'streamed'}/{e.projection}/{e.tag}"] += e.end - e.start
        if e.tag in UPLOADS and e.kind == "h2d":
            a, b, *_ = win.calls[e.api]
            calls[e.tag] += 1
            payloads.add((e.tag, e.key))
            submitted[e.tag] += b - a
            copied[e.tag] += e.end - e.start
        key = "compute" if e.kind == "kernel" else "wait" if e.kind == "wait" else "copy"
        changes.extend(((e.start, key, 1), (e.end, key, -1)))
        if key == "compute":
            phases[e.tag] += e.end - e.start
            symbols[e.name] += e.end - e.start
        if key == "copy":
            transfers[e.tag if e.tag in UPLOADS else e.kind] += e.size
    active, times = Counter(), Counter()
    last = win.start
    for t, key, delta in sorted(changes):
        dt = t - last
        if any(active.values()):
            times["busy"] += dt
            category = "compute" if active["compute"] else "copy_without_compute" if active["copy"] else "wait_only"
            times[category] += dt
            if active["copy"] and active["compute"]:
                times["overlap"] += dt
        active[key] += delta
        last = t
    span = max(last, win.end) - win.start
    return dict(kind=win.kind, position=win.position, rows=win.rows, span=span,
                busy=times["busy"], gap=span-times["busy"], wait_only=times["wait_only"],
                compute=times["compute"], copy_without_compute=times["copy_without_compute"], overlap=times["overlap"],
                sync_api=sum(b-a for a,b,_,api,_ in win.calls if "Synchronize" in api),
                missing=win.missing, phases_ns=dict(phases), kernel_ns=dict(symbols),
                transfer_bytes=dict(transfers), barriers=win.barriers,
                layer_activity_ns=by_layer, bank_kernel_ns=banks,
                upload_calls=calls, payloads=Counter(tag for tag, _ in payloads),
                upload_api_ns=submitted, upload_device_ns=copied)


def inputs(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    run, = [json.loads(line) for line in (folder / "runs.jsonl").read_bytes().splitlines()]
    require(plan["mode"] == "trace" and run["ok"], "need one successful traced run")
    log = folder / "trace.stderr"
    workers = Counter()
    with log.open("rb") as lines:
        for line in lines:
            match = re.match(rb"prefill CPU layer=(\d+) experts=\d+ rows=\d+ cpu_job_ms=([\d.]+)", line)
            if match:
                workers[int(match[1])] += float(match[2])
    batches = []
    for request in range(1, 3 if run["result"]["suffix"] else 2):
        with log.open("rb") as lines:
            batches.extend(capture(lines, request))
    return plan, run, workers, batches


def graph(win):
    launches = [i for i, call in enumerate(win.calls) if call[3].startswith("cudaGraphLaunch")]
    require(len(launches) == 1, "need a single replay per decode step")
    nodes = [e for e in win.events if e.api == launches[0]]
    markers = [m[0] for e in nodes if (m := re.search(r"\b(?:k_ring|k_wait)\b", e.name))]
    require(markers == ["k_ring", "k_wait"] * 40, "missing or unordered graph nodes")


def analyze(path, folder, model=None):
    plan, run, workers, batches = inputs(folder)
    pending = iter((b, o) for b, o in batches if o)
    result, positions = [], []
    receipt = run["result"]
    previous = None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for win in windows(db):
            if win.kind == "step" and receipt["rows"] <= win.position < receipt["rows"] + receipt["steps"]:
                positions.append(win.position)
                graph(win)
            if win.kind == "batch":
                batch, obs = next(pending, (None, None))
                variants = reconcile(win, batch, obs)
                pair = previous and compatible(previous, (batch, obs))
                if pair and price([previous[0], batch], obs.capacity, obs.shared,
                                  "residual")["D"]["fits_fixed_lease"]:
                    hits = [retained(a) & b.experts("2") for a, b in
                            zip(previous[0].layers, batch.layers, strict=True)]
                    for e in win.events:
                        if e.kind == "h2d" and e.tag == "streamed":
                            e.repeat = e.key[1] in hits[e.layer]
                    previous = None
                else:
                    previous = (batch, obs)
            row = metrics(win)
            if win.kind == "batch":
                row["restore_variants"] = variants
            if model and win.kind in ("batch", "step"):
                row["model"] = model(win)
            result.append(row)
    require(next(pending, None) is None, "missing batch")
    require(positions == list(range(receipt["rows"], receipt["rows"] + receipt["steps"])), "decode gap")
    return dict(identity=plan["identity"], receipt=receipt, time_ratios=run["time_ratios"],
                demand=run["demand"], active=run["active"], gpu=run["gpu"], nsys=plan["nsys"],
                cpu_job_ms_by_layer=workers, windows=result)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("trace", type=Path)
    return parser


if __name__ == "__main__":
    args = arguments().parse_args()
    print(json.dumps(analyze(args.sqlite, args.trace)))
