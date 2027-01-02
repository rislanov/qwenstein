import sqlite3
import unittest

from profile_sqlite import windows, metrics, reconcile
from restore_replay import capture
from test_restore_replay import records


def fixture():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        create table NVTX_EVENTS(start,end,globalTid,text,textId);
        create table StringIds(id integer primary key,value);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,correlationId,streamId,demangledName);
        create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,correlationId,streamId,copyKind,bytes);
        insert into StringIds values(1,'cudaLaunchKernel_v1'),(2,'cudaMemcpyAsync'),(3,'indexed<float>'),
          (4,'k_prefill_wait'),(5,'qw19/mmq_low/12/80'),(6,'cudaStreamSynchronize');
        insert into NVTX_EVENTS values(0,100,9,'qw19/batch/0/8192',null),
          (2,80,9,'qw19/layer/5/-1',null),(3,12,9,null,5),
          (13,24,9,'qw19/streamed/6/7',null);
        insert into CUPTI_ACTIVITY_KIND_RUNTIME values(4,6,9,1,1),(14,18,9,2,2),
          (28,31,9,3,1),(55,90,9,4,6);
        insert into CUPTI_ACTIVITY_KIND_KERNEL values(10,50,0,1,1,3),(50,80,0,3,1,4);
        insert into CUPTI_ACTIVITY_KIND_MEMCPY values(20,60,0,2,2,1,1234);
    """)
    return db


class SqliteTests(unittest.TestCase):
    def test_overlap_and_prefetch(self):
        win, = windows(fixture())
        row = metrics(win)
        self.assertEqual(row["busy"], 70)
        self.assertEqual(row["wait_only"], 20)
        self.assertEqual(row["copy_without_compute"], 10)
        self.assertEqual(row["overlap"], 30)
        self.assertEqual(row["sync_api"], 35)
        self.assertEqual(win.events[0].tag, "mmq_low")
        self.assertEqual(win.events[1].layer, 6)
        self.assertEqual(win.events[1].size, 1234)

    def test_wrong_schema_or_receipt(self):
        with self.assertRaises(ValueError):
            list(windows(sqlite3.connect(":memory:")))
        win, = windows(fixture())
        with self.assertRaises(ValueError):
            reconcile(win, *capture(records())[0])
        for sql in ("delete from NVTX_EVENTS", "update NVTX_EVENTS set end=null",
                    "update CUPTI_ACTIVITY_KIND_KERNEL set globalPid=16777216"):
            db = fixture()
            db.execute(sql)
            with self.assertRaises(ValueError):
                list(windows(db))
