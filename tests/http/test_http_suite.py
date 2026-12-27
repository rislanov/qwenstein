"""Negative controls for HTTP wire evidence. No models required."""
import json
import unittest

import http_suite as h


def frame(row, agent=True):
    head = f'event: {row["type"]}\n' if agent else ""
    return (head+"data: "+json.dumps(row,ensure_ascii=False)+"\n\n").encode()


class WireTests(unittest.TestCase):
    def test_chat_terminal_usage_and_id(self):
        def chunk(delta, finish=None):
            return frame(dict(id="one",choices=[dict(index=0,delta=delta,finish_reason=finish)]),False)
        parts = [chunk(dict(role="assistant")),chunk(dict(content="猫")),chunk({},"stop"),
                 frame(dict(id="one",choices=[],usage=dict(total_tokens=3)),False),b"data: [DONE]\n\n"]
        raw = b"".join(parts)
        self.assertEqual(h.stream(h.CHAT,raw)["choices"][0]["message"]["content"],"猫")
        for bad in (raw+parts[-1], raw[:-2], raw.replace(parts[3],b""), raw.replace(b'one',b'two',1)):
            with self.assertRaises(ValueError):
                h.stream(h.CHAT,bad)

    def test_messages_block_order_and_arguments(self):
        events = [dict(type="message_start",message=dict(id="msg_one",content=[])),
                  dict(type="content_block_start", index=0,content_block=dict(type="tool_use",id="call_one_0",name="f",input={})),
                  dict(type="content_block_delta", index=0,delta=dict(type="input_json_delta",partial_json='{"ok":true}')),
                  dict(type="content_block_stop", index=0),
                  dict(type="message_delta",delta=dict(stop_reason="tool_use"),usage={}),
                  dict(type="message_stop")]
        raw = b"".join(map(frame, events))
        self.assertEqual(h.stream(h.MESSAGES,raw)["content"][0]["input"],{"ok":True})
        for bad in (raw.replace(frame(events[3]),b""),raw+frame(events[-1]),raw.replace(b'"index": 0',b'"index": 1',1)):
            with self.assertRaises(ValueError):
                h.stream(h.MESSAGES,bad)

    def test_responses_delta_matches_terminal_item(self):
        item = dict(id="fc_one_0",type="function_call",status="completed",call_id="call_one_0",name="f",arguments="{}")
        events = [("created",dict(response=dict(id="resp_one"))),("in_progress",dict(response=dict(id="resp_one"))),
                  ("output_item.added",dict(item=dict(item,status="in_progress",arguments=""))),
                  ("function_call_arguments.delta",dict(item_id=item["id"],delta="{}")),
                  ("function_call_arguments.done",dict(item_id=item["id"],arguments="{}")),
                  ("output_item.done",dict(item=item)),
                  ("completed",dict(response=dict(id="resp_one",status="completed",output=[item])))]
        raw = b"".join(frame(dict(type="response."+name,sequence_number=i,output_index=0,**e))
                       for i,(name,e) in enumerate(events))
        self.assertEqual(h.stream(h.RESPONSES,raw)["output"],[item])
        for bad in (raw.replace(b'"delta": "{}"',b'"delta": "[]"'),raw.replace(b'number": 1',b'number": 2'),
                    raw.replace(b"call_one_0",b"x",1)):
            with self.assertRaises(ValueError):
                h.stream(h.RESPONSES,bad)

    def test_boolean_types_and_call_identity(self):
        for strict in (True,False):
            args = dict(tray="copper-lane",holes=[4,2,9],dry_run="True" if strict else True)
            call = dict(id="call_chatcmpl-3-2_0",type="function",
                        function=dict(name="reserve_vials",arguments=json.dumps(args)))
            reply = dict(id="chatcmpl-3-2",usage=dict(prompt_tokens=297,completion_tokens=65,
                         total_tokens=362,prompt_tokens_details=dict(cached_tokens=0)),
                         choices=[dict(index=0,finish_reason="tool_calls",
                                       message=dict(role="assistant",content=None,tool_calls=[call]))])
            _, row = h.normalize(h.CHAT,reply)
            h.check_vials(row,strict)
            with self.assertRaises(ValueError):
                h.check_vials(row,not strict)
            call["id"] = "call_chatcmpl-4-3_0"
            with self.assertRaises(ValueError):
                h.normalize(h.CHAT,reply)
            call["id"] = "call_chatcmpl-3-2_0"
            reply["usage"]["total_tokens"] = 361
            with self.assertRaises(ValueError):
                h.normalize(h.CHAT,reply)

    def test_fragmented_utf8_over_socket_pair(self):
        from unittest.mock import patch
        import socket
        request = h.wire(dict(content="猫"))
        fragments = h.fragments(request)
        self.assertEqual(b"".join(fragments),request)
        for piece in fragments:
            with self.assertRaises(UnicodeDecodeError):
                piece.decode()
        client,server = socket.socketpair()
        with client,server:
            server.settimeout(2)
            client.settimeout(2)
            body = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
            server.sendall(body)
            def connect(connection):
                connection.sock = client

            with patch.object(h.http.client.HTTPConnection,"connect",connect):
                self.assertEqual(h.post(1,h.CHAT,request,2,True),(200,"application/json",b"{}"))
            wire = b""
            while piece := server.recv(4096):
                wire += piece
            self.assertEqual(wire.split(b"\r\n\r\n",1)[1],request)

    def test_thinking_visibility_and_terminal_order(self):
        events = [dict(type="message_start", message=dict(id="msg_chatcmpl-2-1",content=[],role="assistant")),
                  dict(type="content_block_start",index=0,content_block=dict(type="thinking",thinking="",signature="")),
                  dict(type="content_block_delta",index=0,delta=dict(type="thinking_delta",thinking="work")),
                  dict(type="content_block_delta",index=0,delta=dict(type="signature_delta",signature="cXdlbnN0ZWluLWxvY2Fs")),
                  dict(type="content_block_stop",index=0),
                  dict(type="message_delta",delta=dict(stop_reason="max_tokens"),
                       usage=dict(input_tokens=30,output_tokens=8,cache_read_input_tokens=3,cache_creation_input_tokens=0)),
                  dict(type="message_stop")]
        def decode():
            return h.normalize(h.MESSAGES,h.stream(h.MESSAGES,b"".join(map(frame,events))))[1]
        self.assertEqual(decode(),dict(prompt=33,output=8,cached=3,text=None,reasoning="work",tool=None,stop="length"))
        events[2],events[3] = events[3],events[2]
        with self.assertRaises(ValueError):
            decode()

    def test_timing_must_belong_to_this_generation(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        rid = "chatcmpl-12-1"
        timing = dict(completed=True,request_id=rid,prompt_ids=4,generated_ids=1,
                      cached_ids=0,generated_ids_sha256="a"*64)
        reply = dict(id=rid,usage=dict(prompt_tokens=4,completion_tokens=1,total_tokens=5,
                         prompt_tokens_details=dict(cached_tokens=0)),
                     choices=[dict(index=0,message=dict(role="assistant",content="OK"),finish_reason="stop")])
        with TemporaryDirectory() as folder, patch.object(h,"post",return_value=(200,"application/json",h.wire(reply))):
            root = h.Path(folder)
            h.write(root/"launch.json",dict(pid=12))

            def check(case,data):
                (root/"server.log").write_text(h.TIMING+json.dumps(data)+"\n",encoding="utf8")
                return h.Session(root,1,h.monotonic()+2).request(case,h.CHAT,h.OK)

            self.assertEqual(check("good",timing)["generated_sha256"],"a"*64)
            def replay():
                return h.Session(root,None,h.monotonic()+2).request("good",h.CHAT,h.OK)
            self.assertEqual(replay()["generated_sha256"], "a"*64)
            (root/"good/reply").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                replay()
            for field,bad in dict(completed=False,request_id="chatcmpl-12-2",prompt_ids=3,
                                  generated_ids=2,cached_ids=1,generated_ids_sha256=None).items():
                with self.assertRaises(ValueError):
                    check(field,timing|{field:bad})

    def test_reject_extra_timing_after_shutdown(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            root = h.Path(folder)
            h.write(root/"launch.json",dict(pid=12))
            session = h.Session(root,None,h.monotonic()+2)
            a, b = dict(request_id="a"), dict(request_id="b")
            session.evidence = [a,b]
            for rows in ([a,b], [a,b,a], [b,a], [a]):
                log = "".join(h.TIMING+json.dumps(row)+"\n" for row in rows)
                (root/"server.log").write_text(log,encoding="utf8")
                if rows == [a,b]:
                    self.assertEqual(session.finish(),rows)
                else:
                    with self.assertRaises(ValueError):
                        session.finish()
