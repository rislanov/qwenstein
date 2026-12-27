"""Controls for post-delivery faults and retry evidence."""
from copy import deepcopy
import unittest

import plain_faults as f


class PlainFaultTests(unittest.TestCase):
    def setUp(self):
        self.control = [dict(text="OK",stop="stop",prompt=n,output=2,cached=c,
                             generated_sha256="a"*64) for n,c in [(1700,0),(1714,1702),(1726,1716)]]
        self.attempts = [deepcopy(self.control[i]) for i in (0,1,1,2)]
        self.receipts = [dict(request_id=str(i),before=a,after=b,ok=i!=1)
                         for i,(a,b) in enumerate([(0,1),(1,1),(1,2),(2,3)])]
        self.timings = [dict(request_id=str(i),completed=True) for i in range(4)]

    def test_late_error_and_retry(self):
        def check():
            f.verify(self.control,self.attempts,self.timings,self.receipts,"checkpoint")
        check()
        for seq,i,k,value in [(self.receipts,1,"after",2),(self.receipts,1,"ok",True),
                              (self.receipts,2,"request_id","wrong"),(self.receipts,3,"before",1),
                              (self.timings,1,"completed",False),(self.attempts,2,"cached",0),
                              (self.attempts,2,"generated_sha256","b"*64)]:
            old = seq[i][k]
            seq[i][k] = value
            with self.assertRaises(ValueError):
                check()
            seq[i][k] = old
        self.timings[1]["completed"] = False
        f.verify(self.control,self.attempts,self.timings,self.receipts,"flush")

    def test_cold_replay_cannot_substitute_for_retry(self):
        for row in self.attempts+self.control:
            row["cached"] = 0
        with self.assertRaises(ValueError):
            f.verify(self.control,self.attempts,self.timings,self.receipts,"checkpoint")

    def test_audit_requires_exact_error_on_the_failed_request(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import http_suite as h
        with TemporaryDirectory() as tmp, patch.object(f,"Runtime"), patch.object(f,"verify_loaded"):
            out = h.Path(tmp)
            folder = out / "flush"
            folder.mkdir()
            h.write(folder/"launch.json",dict(pid=12))
            h.write(folder/"loaded.json",{})
            policy = dict(capacity=4096,fitted=False,hc0=False,geometry=dict(mode="fixed",level="primary"),
                          slots_per_pool=[782,2130,730],cache_ram_active=True,cache_disk_bytes=0,strict_k2=True)
            log = ["qwenstein server policy "+h.wire(policy).decode()]
            messages = [dict(role="user",content="Archive:"+" item"*1700+"\nReply with exactly OK.")]
            for i,name in enumerate(["seed","failed","continuation","follow"]):
                if i in (1,3):
                    messages += [dict(role="assistant",content="OK"),*h.OK["messages"]]
                case = folder/name
                case.mkdir()
                row = self.attempts[i]
                rid = f"chatcmpl-12-{i}"
                usage = dict(prompt_tokens=row["prompt"],completion_tokens=2,total_tokens=row["prompt"]+2,
                             prompt_tokens_details=dict(cached_tokens=row["cached"]))
                reply = h.wire(dict(id=rid,usage=usage,choices=[dict(index=0,finish_reason="stop",
                                 message=dict(role="assistant",content="OK"))]))
                request = h.wire(dict(h.OK,messages=messages))
                (case/"reply").write_bytes(reply)
                (case/"request").write_bytes(request)
                h.write(case/"wire.json",dict(endpoint=h.CHAT,status=200,mime="application/json",
                        fragmented=False,request_sha256=h.digest(case/"request"),reply_sha256=h.digest(case/"reply")))
                h.write(case/"result.json",dict(row,reasoning=None,tool=None))
                log.append(h.TIMING + h.wire(dict(request_id=rid,completed=i!=1,prompt_ids=row["prompt"],
                        generated_ids=2,cached_ids=row["cached"],generated_ids_sha256="a"*64)).decode())
                if i==1:
                    log.append(f"qwenstein {rid}: plain response write failed: injected plain flush failure")
                log.append(f.MARKER+h.wire(dict(self.receipts[i],request_id=rid)).decode())
            control = [dict(row,reasoning=None,tool=None) for row in self.control]
            def replay():
                return f.exercise({},[],out,h.monotonic()+2,"flush",control,True)
            text = "\n".join(log)+"\n"
            (folder/"server.log").write_text(text)
            self.assertEqual(len(replay()),4)
            (folder/"server.log").write_text(text.replace("chatcmpl-12-1: plain","chatcmpl-12-2: plain"))
            with self.assertRaisesRegex(ValueError,"Fault missing"):
                replay()
