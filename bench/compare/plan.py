"""Frozen jobs and explicit cumulative second budgets."""
from pathlib import Path

import tapes

ROOT = Path(__file__).resolve().parents[2]
D128, D256 = 131072, 262144

# Retain the original slot IDs, order and time limits for the Qwenstein runs.
BLOCKS = (
    # id, phase, task, client, capacity, repeat, whole slot in seconds
    ("02-3", "speed", "replay", "opencode", D128, 1, 165),
    ("03-4", "speed", "http", "fixed", D128, 1, 375),
    ("04-2", "speed", "http", "fixed", D256, 1, 615),
    ("05-1", "speed", "replay", "opencode", D128, 2, 165),
    ("07-4", "speed", "replay", "opencode", D128, 3, 165),
    ("10-3", "live", "repair", "opencode", D128, 1, 180),
    ("12-2", "live", "log", "opencode", D128, 1, 180),
    ("14-3", "live", "repo", "opencode", D128, 1, 480),
    ("16-2", "live", "repo", "opencode", D256, 1, 720),
)


def schedule():
    return [dict(id=slot, phase=phase, engine="qwenstein", task=task, client=client,
                 capacity=depth, repeat=repeat, budget_s=seconds)
            for slot, phase, task, client, depth, repeat, seconds in BLOCKS]


def remaining(start, budget, now, needed=0):
    if (type(start) is not int or type(budget) is not int or type(needed) is not int
            or needed < 0 or not start <= now < start + budget or now + needed > start + budget):
        raise ValueError("outside the registered comparison budget")
    return start + budget - now


def smoke():
    jobs = [dict(phase="prepare", task="smoke", capacity=D128, engine="qwenstein", client="fixed",
                 id="smoke-qwenstein", budget_s=240)]
    jobs.append(next(j for j in schedule() if j["task"] == "http" and j["capacity"] == D256)
                | dict(phase="prepare", id="smoke-256", budget_s=390))
    jobs.extend(dict(phase="prepare", task="isolated", capacity=D128, engine="qwenstein", client="opencode",
                     case=case, id=f"isolated-opencode-{case}", budget_s=165)
                for case in tapes.CASES)
    return jobs
