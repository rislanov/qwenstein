"""Select resident experts from the train split of QWRT route captures."""

import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np


from route_format import EXPERTS, LAYERS, RANKS, read_routes
TRAFFIC = json.loads((Path(__file__).parents[1] / "sol_traffic.json").read_text(encoding="utf-8"))
POOL_COSTS = TRAFFIC["expert_bytes_per_layer_group"]
LAYER_BYTES = np.repeat(POOL_COSTS, [8, 24, 8]).astype(np.int64)
SHARED_BYTES = 3 * 512 * 2048 * 34 // 32


def frequencies(routes):
    return np.stack([
        np.bincount(routes[:, layer, :].ravel(), minlength=EXPERTS) for layer in range(LAYERS)
    ])


class Timing:
    def __init__(self, cpu_us_per_mb, gpu_us_per_mb):
        if not all(math.isfinite(v) and v > 0 for v in (cpu_us_per_mb, gpu_us_per_mb)):
            raise ValueError("bandwidth times must be positive microseconds per decimal MB")
        if cpu_us_per_mb <= gpu_us_per_mb:
            raise ValueError("CPU transfer time must exceed GPU transfer time")
        self.cpu = LAYER_BYTES * (cpu_us_per_mb / 1e6)
        self.gpu = LAYER_BYTES * (gpu_us_per_mb / 1e6)
        self.shared = SHARED_BYTES * gpu_us_per_mb / 1e6

    def tail(self, layer, hits):
        misses = RANKS - hits
        overlap = self.shared + hits * self.gpu[layer]
        return np.where(misses, np.maximum(0.0, misses * self.cpu[layer] + 15.0 - overlap), 0.0)


def greedy(scores, budget, slots):
    chosen = np.zeros((LAYERS, EXPERTS), dtype=np.bool_)
    used = 0
    filled = 0
    for rank in np.argsort(-scores.ravel(), kind="stable"):
        if filled == slots:
            break
        layer, expert = divmod(int(rank), EXPERTS)
        size = int(LAYER_BYTES[layer])
        if used + size <= budget:
            chosen[layer, expert] = True
            used += size
            filled += 1
    return chosen, used


def layer_hits(selected, routes, layer):
    return selected[layer, routes[:, layer, :]].sum(axis=1)


def balance(chosen, used, budget, counts, routes, timing):
    hits = [layer_hits(chosen, routes, layer) for layer in range(LAYERS)]
    tails = np.array([timing.tail(layer, selected).mean() for layer, selected in enumerate(hits)])
    changes = []
    for sweep in range(3):
        for receiver in np.argsort(-tails, kind="stable"):
            candidates = np.flatnonzero(~chosen[receiver])
            if not len(candidates):
                continue
            add = candidates[np.argmax(counts[receiver, candidates])]
            after_recv = hits[receiver] + (routes[:, receiver, :] == add).any(axis=1)
            receiver_tail = timing.tail(receiver, after_recv).mean()
            for donor in np.argsort(tails, kind="stable"):
                if donor == receiver or tails[donor] >= tails[receiver]:
                    continue
                donors = np.flatnonzero(chosen[donor])
                if not len(donors):
                    continue
                new_size = used + int(LAYER_BYTES[receiver] - LAYER_BYTES[donor])
                if new_size > budget:
                    continue
                drop = donors[np.argmin(counts[donor, donors])]
                after_donor = hits[donor] - (routes[:, donor, :] == drop).any(axis=1)
                donor_tail = timing.tail(donor, after_donor).mean()
                reduction = tails[receiver] + tails[donor] - receiver_tail - donor_tail
                if reduction <= 0 or donor_tail > tails[receiver]:
                    continue
                chosen[donor, drop] = False
                chosen[receiver, add] = True
                hits[donor], hits[receiver] = after_donor, after_recv
                tails[donor], tails[receiver] = donor_tail, receiver_tail
                used = new_size
                changes.append({"pass": sweep + 1, "from": [int(donor), int(drop)],
                                "to": [int(receiver), int(add)], "delta_us": float(reduction)})
                break
    return used, changes


def report(selected, routes, phase, timing):
    hits = [layer_hits(selected, routes, layer) for layer in range(LAYERS)]
    per_layer = np.array([h.mean() / RANKS for h in hits])
    wait = [timing.tail(layer, h).mean() for layer, h in enumerate(hits)]
    return {
        "tokens": len(routes), "prefill_tokens": int((phase == 0).sum()),
        "decode_tokens": int((phase == 1).sum()),
        "hit_rate": float(per_layer.mean()), "hit_rate_by_layer": per_layer.tolist(),
        "open_wait_us_per_token": float(sum(wait)),
        "open_wait_us_by_layer": [float(x) for x in wait],
    }


def write_profile(path, chosen, scores):
    members = [(float(scores[i, j]), int(i), int(j)) for i, j in zip(*np.nonzero(chosen))]
    members.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(struct.pack("<4sI", b"QV2P", len(members)))
        for score, layer, expert in members:
            out.write(struct.pack("<BBHf", layer, 0, expert, score))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--heldout", type=Path, required=True)
    cli.add_argument("--budget-bytes", type=int, required=True)
    cli.add_argument("--cpu-us-per-mb", type=float, required=True, help="microseconds per decimal MB")
    cli.add_argument("--gpu-us-per-mb", type=float, required=True, help="microseconds per decimal MB")
    cli.add_argument("--slots", type=int, default=3840)
    cli.add_argument("--out", type=Path, default=Path("profiles/default.qprof"))
    args = cli.parse_args()
    if args.budget_bytes <= 0 or not 0 < args.slots <= LAYERS * EXPERTS:
        cli.error("budget must be positive and slot ceiling must be 1–10240")
    if args.train.resolve() == args.heldout.resolve():
        cli.error("train and heldout must be separate route captures")

    timing = Timing(args.cpu_us_per_mb, args.gpu_us_per_mb)
    train, train_phase = read_routes(args.train)
    heldout, heldout_phase = read_routes(args.heldout)
    counts = frequencies(train)
    scores = counts * ((timing.cpu - timing.gpu) / LAYER_BYTES)[:, None]
    chosen, used = greedy(scores, args.budget_bytes, args.slots)
    initial = report(chosen, heldout, heldout_phase, timing)
    used, changes = balance(chosen, used, args.budget_bytes, counts, train, timing)
    baseline = np.zeros_like(chosen)
    baseline[:15] = True
    reference = report(baseline, heldout, heldout_phase, timing)
    observed = report(chosen, heldout, heldout_phase, timing)
    saving = 1.0 - observed["open_wait_us_per_token"] / reference["open_wait_us_per_token"]
    summary = {
        "profile": str(args.out), "budget_bytes": args.budget_bytes, "allocated_bytes": used,
        "slots": int(chosen.sum()), "slots_by_pool": [int(chosen[a:b].sum()) for a, b in [(0, 8), (8, 32), (32, 40)]],
        "train": report(chosen, train, train_phase, timing), "heldout": observed,
        "heldout_greedy": initial, "heldout_v1_layers": reference, "relative_wait_reduction": saving,
        "train_balance_changes": changes,
        "meets_targets": observed["hit_rate"] >= 0.60 and saving >= 0.25,
    }
    if observed["hit_rate"] < 0.60:
        curve = []
        for slots in sorted({args.slots, max(1, args.slots // 2), max(1, args.slots * 3 // 4)}):
            trial, size = greedy(scores, args.budget_bytes * slots // args.slots, slots)
            result = report(trial, heldout, heldout_phase, timing)
            curve.append({"slots": int(trial.sum()), "bytes": size, "hit_rate": result["hit_rate"]})
        summary["heldout_greedy_curve"] = curve
    write_profile(args.out, chosen, scores)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
