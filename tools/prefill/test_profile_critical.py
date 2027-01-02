import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from test_profile_sqlite import fixture
from test_restore_replay import records
from workspace_layout import STRIDES

from profile_critical import extra_calls, replay, scenarios
from profile_sqlite import Event, Window, analyze, banks, retained
from pftrace import Chunk, Layer


def work():
    win = Window("batch", 0, 8192, 0, 14)
    win.calls = [(0, 1, 1, "launch", "mmq_low"), (1, 2, 2, "copy", "restore"),
                 (2, 14, 3, "cudaDeviceSynchronize", "sync")]
    win.events = [Event(2, 12, 1, "kernel", "indexed", 0, 0, "mmq_low"),
                  Event(2, 10, 2, "h2d", "h2d", 40, 1, "restore", key=(0, 1), saved=True)]
    return win


class CriticalTests(unittest.TestCase):
    def test_hidden_copy_and_joint_path(self):
        win = work()
        self.assertEqual(replay(win, {}), 14)
        self.assertEqual(replay(win, {"low": .5}), 12)
        self.assertEqual(replay(win, {"restore": 0}), 14)
        self.assertEqual(replay(win, {"low": .5, "restore": 0}), 9)
        self.assertFalse(scenarios(win)["eligible"])
        win.events[0].start = 1
        self.assertEqual(scenarios(win)["savings_ns"]["63_low_half"], 2)

    def test_cpu_readiness_and_cost(self):
        win = work()
        win.events = [Event(1, 2, 1, "kernel", "k_ring", 0, 0, "graph"),
                      Event(2, 10, 1, "kernel", "k_stage_mapped_reference", 0, 0, "graph"),
                      Event(10, 12, 1, "wait", "k_wait", 0, 0, "graph")]
        self.assertEqual(replay(win, {"wait": 0}), 12)
        self.assertEqual(replay(win, {"wait": 0, "mapped": 2}), 20)
        self.assertEqual(replay(win, {"mapped": .5}), 14)
        win.calls[-1] = (13, 14, 3, "cudaStreamSynchronize", "sync")
        self.assertEqual(replay(win, {"mapped": 2}), 19)

    def test_missing_and_overlapping(self):
        win = work()
        win.missing = 1
        self.assertFalse(scenarios(win)["eligible"])
        win.missing = 0
        win.events[1].stream = 1
        with self.assertRaises(ValueError):
            replay(win, {})

    def test_arrival_dependencies(self):
        win = work()
        batch = Chunk(0, 8192)
        batch.layers = [Layer((), "", "ph" + "d" * 17)]
        banks(win, batch)
        self.assertEqual(retained(Layer((), "2"*80, "")), set(range(48, 80)))
        self.assertEqual(retained(Layer((), "2"*81, "")), set(range(64, 81)))
        self.assertEqual(win.arrivals[0, 0], [1])
        self.assertEqual(win.arrivals[0, 2], [18])
        self.assertNotIn((0, 18), win.reused)  # slot zero was an unused prefetch
        batch.layers.extend([Layer((), "", "-"), Layer((), "", "pp")])
        banks(win, batch)
        self.assertEqual(win.reused[2, 0], (0, 2))
        self.assertEqual(win.reused[2, 1], (0, 0))
        win.events = [Event(1, 9, 2, "h2d", "h2d", 40, 0, "streamed", 0, (0, 1), repeat=True),
                      Event(9, 12, 1, "h2d", "h2d", 40, 1, "arrivals", 0, (0, 1))]
        self.assertEqual(replay(win, {"repeat": 0}), 6)

    def test_keep_registration_boundary(self):
        win = Window("batch", 0, 8192, 0, 40)
        for i in range(4):
            a = 10*i
            win.calls.append((a, a+10, i, "cudaMemcpyAsync", "restore"))
            win.events.append(Event(a, a+1, 2, "h2d", "h2d", 40, i, "restore", key=(0, 1)))
        self.assertEqual(replay(win, {"submit": 0}), 22)
        planes = [Event(0, 1, 2, "h2d", "h2d", size, i, "streamed", 20, (20, 35))
                  for i, size in enumerate([589824, 589824, 720896])]
        self.assertEqual(extra_calls(planes), {2})

    def test_sqlite_with_physical_uploads_and_graph(self):
        db = fixture()
        for table in ("NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_KERNEL",
                      "CUPTI_ACTIVITY_KIND_MEMCPY"):
            db.execute("delete from " + table)
        db.executescript("""
            insert into StringIds values(7,'cudaGraphLaunch'),(8,'k_ring'),(9,'k_wait'),
                (10,'cudaStreamBeginCapture'),(11,'cudaStreamEndCapture');
        """)
        t = 10

        def mark(a, b, label):
            db.execute("insert into NVTX_EVENTS values(?,?,9,?,null)", (a, b, "qw19/"+label))

        def transfer(label, size, calls, kind=1):
            nonlocal t
            mark(t, t+10*calls, label)
            for i in range(calls):
                db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,9,?,2)", (t+1, t+2, t))
                db.execute("insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,0,?,1,?,?)",
                           (t+3, t+7, t, kind, size//calls + (i < size % calls)))
                t += 10

        transfer("reference/0/0", STRIDES[0], 3)
        for layer in range(40):
            begin = t
            transfer("route_reads/0/0", 64, 4, 2)
            for expert in range(1, 8):
                pool = 0 if layer < 8 else 1 if layer < 32 else 2
                transfer(f"streamed/{layer}/{expert}", STRIDES[pool], 3)
            transfer("arrivals/0/7", 1024, 1)
            mark(t, t+8, "project/1/103")
            mark(t+1, t+7, "scatter/0/0")
            db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,9,?,1)", (t+2, t+3, t))
            db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,0,?,1,3)", (t+4, t+6, t))
            t += 8
            mark(begin, t+1, f"layer/{layer}/0")
            t += 2
        transfer("restore/0/0", STRIDES[0], 3)
        transfer("restore/0/1", STRIDES[0], 4)
        transfer("restore/2/170", STRIDES[2], 3)
        mark(0, t, "batch/0/103")
        mark(t+1, t+100, "step/103/1")
        for i, symbol in enumerate((10, 1, 11)):
            db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,9,?,?)",
                       (t+1+i, t+2+i, t+1+i, symbol))
        db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,9,?,7)", (t+4, t+5, t))
        for i in range(6, 86):
            db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,0,?,1,?)",
                       (t+i, t+i+1, t, 8+i%2))
        db.commit()
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "timeline.sqlite"
            dest = sqlite3.connect(path)
            db.backup(dest)
            dest.close()
            db.close()
            raw = b"".join(records(warm=0)).replace(b" 4096 ", b" 0 ").replace(b"4199", b"103")
            (folder/"trace.stderr").write_bytes(raw)
            plan = dict(mode="trace", identity={}, nsys="1")
            run = dict(ok=True, result=dict(rows=103, suffix=0, steps=1), time_ratios={},
                       demand=False, active=False, gpu="test")
            (folder/"plan.json").write_text(json.dumps(plan))
            (folder/"runs.jsonl").write_text(json.dumps(run))
            batch, step = analyze(path, folder, scenarios)["windows"]
            self.assertEqual(batch["upload_calls"]["streamed"], 840)
            self.assertEqual(batch["payloads"]["streamed"], 280)
            self.assertTrue(batch["model"]["eligible"])
            self.assertEqual(batch["restore_variants"]["E"]["saved_bytes"], STRIDES[2])
            self.assertEqual(step["compute"], 40)
            self.assertEqual(step["missing"], 0)
            dest = sqlite3.connect(path)
            dest.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL where start=?", (t+85,))
            dest.commit()
            dest.close()
            with self.assertRaisesRegex(ValueError, "graph nodes"):
                analyze(path, folder, scenarios)

    def test_restore_delays_publication(self):
        win = Window("batch", 0, 8192, 0, 95)
        win.calls = [(0, 1, 1, "copy", "restore"), (2, 3, 2, "launch", "restore_phase"),
                     (4, 95, 3, "cudaStreamSynchronize", "restore_phase")]
        win.events = [Event(1, 90, 2, "h2d", "h2d", 40, 0, "restore", key=(0, 1), saved=True),
                      Event(90, 92, 1, "kernel", "publish_slot_generation", 0, 1, "restore_phase")]
        self.assertEqual(replay(win, {"restore": 0}), 6)
