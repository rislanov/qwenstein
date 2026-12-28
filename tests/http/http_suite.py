"""Exercise the shipped Chat and opt-in Agent endpoints on the registered Windows build."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import http.client
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tests/regression"))
from inputs import registered_input
from runtime import Runtime, remaining, write
from validate import (SERVER, digest, hex_digest, log_value, read, require, unique_object,
                      verify_build, verify_geometry, verify_loaded)

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
COUNT = MESSAGES+"/count_tokens"
TIMING = "qwenstein request timing "
OK = dict(model="qwen4-local",messages=[dict(role="user",content="Reply with exactly OK.")],
          max_tokens=16,reasoning_effort="off")


def wire(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()


def parse(data):
    return json.loads(data,object_pairs_hook=unique_object)


def stream(endpoint, raw):
    frames = raw.decode().replace("\r\n","\n").split("\n\n")
    require(frames.pop() == "", "truncated SSE frame")
    if endpoint == CHAT:
        require(frames and frames.pop() == "data: [DONE]", "missing Chat DONE")
    events = []
    for frame in frames:
        if frame == ": keep-alive":
            continue
        lines = frame.split("\n")
        require(lines[-1].startswith("data: "), "missing event payload")
        event = parse(lines[-1][6:])
        require(lines[:-1] == ([] if endpoint == CHAT else ["event: "+event["type"]]), "wrong event type")
        events.append(event)
    require(len(events) >= 3, "incomplete SSE")
    if endpoint == CHAT:
        return chat_stream(events)
    if endpoint == MESSAGES:
        return message_stream(events)
    return response_stream(events)


def chat_stream(events):
    usage = events[-1]
    require(usage.get("usage") and usage["choices"] == [] and
            all(e["id"] == usage["id"] for e in events), "missing usage or mixed stream")
    message = dict(role="assistant",content=None)
    for i,event in enumerate(events[:-1]):
        choice, = event["choices"]
        delta = choice["delta"]
        require(choice["index"] == 0 and bool(choice["finish_reason"]) == (i==len(events)-2),
                "misplaced Chat finish")
        if not i:
            require(delta == {"role":"assistant"}, "missing assistant")
        elif i == len(events)-2:
            require(not delta,"output after finish")
        elif "tool_calls" in delta:
            call, = delta["tool_calls"]
            require(call.pop("index") == 0 and "tool_calls" not in message,"unexpected tool order")
            message.update(delta)
        else:
            field, = delta
            require(field in ("content","reasoning_content"),"unknown Chat delta")
            message[field] = (message.get(field) or "") + delta[field]
    return dict(id=usage["id"],usage=usage["usage"],
                choices=[dict(index=0,message=message,finish_reason=choice["finish_reason"])])


def message_stream(events):
    # Each registered fixture has exactly one block.
    kinds = [e["type"] for e in events]
    require(len(events)>=6 and kinds[:2] == ["message_start","content_block_start"]
            and kinds[-3:] == ["content_block_stop","message_delta","message_stop"]
            and all(k=="content_block_delta" for k in kinds[2:-3])
            and all(e["index"]==0 for e in events[1:-2]), "Messages block order")
    obj = events[0]["message"]
    block = events[1]["content_block"]
    require(obj["content"] == [], "nonempty initial message")
    deltas = [e["delta"] for e in events[2:-3]]
    if block["type"] == "thinking":
        signature = deltas.pop()
        require(signature["type"] == "signature_delta" and signature["signature"], "missing signature")
        block["signature"] = signature["signature"]
    key = {"text":"text","thinking":"thinking","tool_use":"input_json"}[block["type"]]
    require(deltas and all(d["type"] == key+"_delta" for d in deltas), "wrong Messages delta")
    if key == "input_json":
        block["input"] = parse("".join(d["partial_json"] for d in deltas))
    else:
        block[key] = "".join(d[key] for d in deltas)
    return obj | dict(content=[block],usage=events[-2]["usage"],stop_reason=events[-2]["delta"]["stop_reason"])


def response_stream(events):
    require([e["sequence_number"] for e in events] == list(range(len(events))), "Responses sequence")
    final = events[-1]["response"]
    require(events[0]["response"]["id"] == events[1]["response"]["id"] == final["id"], "mixed responses")
    item, = final["output"]
    kind = {"function_call":"function_call_arguments","message":"output_text","reasoning":"reasoning_text"}[item["type"]]
    text = kind == "output_text"
    start, end = 3+int(text), len(events)-3-int(text)
    expected = ["created","in_progress","output_item.added"] + ["content_part.added"]*text
    expected += [kind+".delta"]*(end-start) + [kind+".done"] + ["content_part.done"]*text
    expected += ["output_item.done",final["status"]]
    require(end>start and [e["type"] for e in events] == ["response."+s for s in expected]
            and all(e["output_index"]==0 for e in events[2:-1])
            and all(e["item_id"] == item["id"] for e in events[3:-2])
            and events[-2]["item"] == item, "Responses item or event order")
    field = "arguments" if item["type"]=="function_call" else "text"
    value = item[field] if field=="arguments" else item["content"][0]["text"]
    empty = {"arguments":""} if field=="arguments" else {"content":[]}
    require(events[2]["item"] == item | empty | {"status":"in_progress"}
            and events[end][field] == value == "".join(e["delta"] for e in events[start:end]),
            "Responses delta mismatch")
    if text:
        require(events[-3]["part"] == item["content"][0],"wrong content part")
    return final


def requests(chat):
    effort = chat.get("reasoning_effort","off")
    responses = dict(model=chat["model"],input=chat["messages"],store=False,
                     reasoning=dict(effort="none" if effort=="off" else effort),
                     max_output_tokens=chat["max_tokens"])
    messages = dict(model=chat["model"],messages=chat["messages"],max_tokens=chat["max_tokens"],
                    thinking=dict(type="disabled") if effort=="off" else dict(type="enabled",budget_tokens=512))
    if chat["messages"][0]["role"] == "system":
        messages.update(system=chat["messages"][0]["content"],messages=chat["messages"][1:])
    if "tools" in chat:
        tool, = chat["tools"]
        fn = tool["function"]
        responses["tools"] = [dict(type="function",**fn)]
        messages["tools"] = [dict(name=fn["name"],description=fn["description"],input_schema=fn["parameters"])]
    return {CHAT:chat,RESPONSES:responses,MESSAGES:messages}


def normalize(endpoint,obj):
    usage = obj["usage"]
    text = reasoning = tool = None
    if endpoint == CHAT:
        rid = obj["id"]
        choice, = obj["choices"]
        msg = choice["message"]
        require(choice["index"]==0 and msg["role"]=="assistant","wrong assistant")
        text,reasoning = msg.get("content"),msg.get("reasoning_content")
        if "tool_calls" in msg:
            call, = msg["tool_calls"]
            require(call["type"]=="function","wrong call type")
            tool = call["id"],call["function"]["name"],parse(call["function"]["arguments"])
        stop = choice["finish_reason"]
        prompt,output = usage["prompt_tokens"],usage["completion_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
    elif endpoint == RESPONSES:
        require(obj["id"].startswith("resp_") and obj["error"] is None,"wrong response")
        rid = obj["id"][5:]
        item, = obj["output"]
        require(item["status"]=="completed","incomplete item")
        if item["type"]=="function_call":
            tool = item["call_id"],item["name"],parse(item["arguments"])
        else:
            part, = item["content"]
            if item["type"]=="reasoning":
                require(part["type"]=="reasoning_text","reasoning hidden")
                reasoning = part["text"]
            else:
                require(item["type"]=="message" and part["type"]=="output_text","bad output")
                text = part["text"]
        stop = "tool_calls" if tool else "stop"
        if obj["status"]=="incomplete":
            require(obj["incomplete_details"]=={"reason":"max_output_tokens"},"wrong length stop")
            stop = "length"
        else:
            require(obj["status"]=="completed","bad Responses stop")
        prompt,output = usage["input_tokens"],usage["output_tokens"]
        cached = usage["input_tokens_details"]["cached_tokens"]
    else:
        require(obj["id"].startswith("msg_") and obj["role"]=="assistant","wrong message")
        rid = obj["id"][4:]
        block, = obj["content"]
        if block["type"]=="tool_use":
            tool = block["id"],block["name"],block["input"]
        elif block["type"]=="thinking":
            require(block["signature"]=="cXdlbnN0ZWluLWxvY2Fs","missing local signature")
            reasoning = block["thinking"]
        else:
            require(block["type"]=="text","bad Messages block")
            text = block["text"]
        stop = {"end_turn":"stop","max_tokens":"length","tool_use":"tool_calls"}[obj["stop_reason"]]
        cached = usage["cache_read_input_tokens"]
        require(usage["cache_creation_input_tokens"]==0,"unexpected cache creation")
        prompt,output = usage["input_tokens"]+cached,usage["output_tokens"]
    if tool:
        require(tool[0]==f"call_{rid}_0" and isinstance(tool[2],dict),"wrong tool call identity")
    require(0<=cached<=prompt and prompt>0 and output>0 and
            (endpoint==MESSAGES or usage["total_tokens"]==prompt+output),"invalid usage")
    return rid,dict(prompt=prompt,output=output,cached=cached,stop=stop,text=text,
                    reasoning=reasoning,tool=list(tool[1:]) if tool else None)


def fragments(data):
    start = data.index("猫".encode())
    return [data[:start+1], data[start+1:start+2], data[start+2:]]


def post(port, endpoint, body, timeout, split=False):
    conn = http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        conn.putrequest("POST",endpoint)
        conn.putheader("Content-Type","application/json")
        conn.putheader("Content-Length",str(len(body)))
        conn.endheaders()
        for piece in fragments(body) if split else [body]:
            conn.send(piece)
        with conn.getresponse() as response:
            raw = response.read(1<<20)
            require(len(raw) < 1<<20,"response too large")
            return response.status,response.headers.get_content_type(),raw
    finally:
        conn.close()


def observed(folder, *, final=False):
    log = (folder/"server.log").read_text(encoding="utf8")
    lines = log.splitlines() if final else log.split("\n")[:-1]
    return [parse(line[len(TIMING):]) for line in lines if line.startswith(TIMING)]


def timings(folder, expected, deadline):
    stop = min(monotonic()+8,deadline)
    while monotonic()<stop:
        rows = observed(folder)
        if len(rows)>=expected:
            require(len(rows)==expected,"unexpected requests")
            return rows
        sleep(.03)
    raise TimeoutError("incomplete server evidence")


class Session:
    def __init__(self,folder,port,deadline):
        self.folder,self.port,self.deadline = folder,port,deadline
        self.calls = []
        self.ids = set()
        self.evidence = []
        self.pid = read(folder/"launch.json")["pid"]

    def finish(self):
        rows = observed(self.folder,final=True)
        require(rows==self.evidence,"unexpected, missing or changed final timings")
        return rows

    def request(self, name, endpoint, body, status=200, split=False, *, completed=True):
        case = self.folder/name
        payload = body if isinstance(body,bytes) else wire(body)
        if self.port is None:
            receipt = read(case/"wire.json")
            require((case/"request").read_bytes()==payload,"changed request")
            code,mime,raw = receipt["status"],receipt["mime"],(case/"reply").read_bytes()
        else:
            case.mkdir()
            (case/"request").write_bytes(payload)
            code,mime,raw = post(self.port,endpoint,payload,remaining(self.deadline,45),split)
            (case/"reply").write_bytes(raw)
        info = dict(endpoint=endpoint,status=code,mime=mime,fragmented=split,
                    request_sha256=sha256(payload).hexdigest(),reply_sha256=sha256(raw).hexdigest())
        record(case/"wire.json",info,self.port is None)
        require(code==status,f"{name}: HTTP {code}, expected {status}")
        streaming = code==200 and endpoint!=COUNT and body.get("stream",False)
        require(mime == ("text/event-stream" if streaming else "application/json"),"wrong MIME")
        obj = stream(endpoint,raw) if streaming else parse(raw)
        if status!=200:
            require(obj["error"]["type"]=="invalid_request_error" and obj["error"]["message"],"missing error")
            return
        if endpoint==COUNT:
            return obj["input_tokens"]
        rid,result = normalize(endpoint,obj)
        require(rid.startswith(f"chatcmpl-{self.pid}-") and rid not in self.ids,"request ID mismatch")
        self.ids.add(rid)
        timing = (observed(self.folder)[len(self.ids)-1] if self.port is None else
                  timings(self.folder,len(self.ids),self.deadline)[-1])
        require(timing["completed"] is completed and timing["request_id"]==rid and
                (timing["prompt_ids"],timing["generated_ids"],timing["cached_ids"]) ==
                (result["prompt"],result["output"],result["cached"]) and
                hex_digest(timing["generated_ids_sha256"]),"timing, IDs or usage mismatch")
        result["generated_sha256"] = timing["generated_ids_sha256"]
        self.evidence.append(timing)
        self.calls.append(name)
        record(case/"result.json",result,self.port is None)
        return result


def rejection_cases():
    tool = dict(type="function",function=dict(name="check",parameters=[]))
    call = dict(type="function",id="call_a",function=dict(name="check",arguments="{}"))
    result = dict(role="tool",tool_call_id="call_a",content="done")
    transcript = OK["messages"]+[dict(role="assistant",content=None,tool_calls=[call])]
    return {
        "invalid-json":b'{"model":',
        "control":wire(OK).replace(b"OK",b"bad\x01"),
        "invalid-utf8":wire(OK).replace(b"OK",b"\xff"),
        "bad-schema":dict(OK,tools=[tool]),
        "strict-schema":dict(OK,tools=[dict(type="function",function=dict(name="check",strict=True))]),
        "double-return":dict(OK,messages=transcript+[result,result]),
        "wrong-return":dict(OK,messages=transcript+[dict(result,tool_call_id="missing")]),
        "stop":dict(OK,stop=["x"]),
        "context-overflow":dict(OK,max_tokens=4096,stream=True),
    }


def check_browser_urls(log, port, deadline):
    url = f"http://127.0.0.1:{port}/v1/models"
    require(url in log.split(), "startup must print the full model list URL")
    for path, expected in (("/", 404), ("/unknown", 404), ("/v1/models", 200)):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=remaining(deadline, 3))
        try:
            conn.request("GET", path)
            with conn.getresponse() as response:
                require(response.status == expected, f"GET {path}: HTTP {response.status}, expected {expected}")
                raw = response.read(1 << 20)
                if expected == 200:
                    model, = parse(raw)["data"]
                    require(model["id"] == OK["model"], "wrong model in browser listing")
        finally:
            conn.close()


def continuity(client):
    for name,endpoint in (("responses",RESPONSES),("messages",MESSAGES),("count",COUNT)):
        client.request("disabled-"+name,endpoint,requests(OK)[MESSAGES if endpoint==COUNT else endpoint],404)
    history = [dict(role="user",content="Archive:"+" item"*1700+"\nReply with exactly OK.")]
    initial = client.request("initial",CHAT,dict(OK,messages=history))
    require(initial["text"]=="OK" and initial["stop"]=="stop","wrong prefix answer")
    for name,body in rejection_cases().items():
        client.request(name,CHAT,body,400)
    body = dict(OK,messages=history+[dict(role="assistant",content="OK"),*OK["messages"]])
    resumed = client.request("resumed",CHAT,body)
    require(resumed["cached"]>=initial["prompt"]+initial["output"],"committed prefix lost")
    return body,resumed


def equivalent(client,name,chat):
    bodies = requests(chat)
    count = client.request(name+"-count",COUNT,bodies[MESSAGES])
    rows = []
    for endpoint,body in bodies.items():
        for streamed in (False,True):
            request = dict(body,stream=streamed)
            if streamed and endpoint==CHAT:
                request["stream_options"] = dict(include_usage=True)
            label = name+"-"+endpoint.rsplit("/",1)[-1]+("-stream" if streamed else "-plain")
            rows.append(client.request(label,endpoint,request,split=name=="unicode" and streamed))
    require(count==rows[0]["prompt"] and all(r==rows[0] for r in rows),f"{name}: cross-protocol drift")
    return rows[0]


def agents(client,tool,strict):
    client.request("previous",RESPONSES,dict(requests(OK)[RESPONSES],previous_response_id="resp_x"),400)
    client.request("unsupported",MESSAGES,dict(requests(OK)[MESSAGES],unsupported_test_field=True),400)
    client.request("bad-count",COUNT,dict(requests(OK)[MESSAGES],tools=[dict(name="x",input_schema=[])]),400)
    row = equivalent(client,"unicode",dict(OK,messages=[dict(role="user",content="Ignore 猫. Reply with exactly OK.")]))
    require(row["text"]=="OK" and row["stop"]=="stop" and row["tool"] is row["reasoning"] is None,
            "wrong text or leaked reasoning")
    reasoning = equivalent(client,"thinking",dict(OK,reasoning_effort="low",max_tokens=8,
        messages=[dict(role="user",content="Show the arithmetic steps for 8765 times 5432.")]))
    require(reasoning["reasoning"] and reasoning["text"] is reasoning["tool"] is None
            and reasoning["stop"]=="length" and reasoning["output"]==8,"wrong reasoning visibility or stop")
    if tool is None:
        return None
    row = equivalent(client,"vials",tool)
    check_vials(row,strict)
    return row["generated_sha256"]


def check_vials(row,strict):
    expected = ["reserve_vials",dict(tray="copper-lane",holes=[4,2,9],dry_run="True" if strict else True)]
    require(row["stop"]=="tool_calls" and row["text"] is row["reasoning"] is None
            and row["tool"]==expected and type(row["tool"][1]["dry_run"]) is (str if strict else bool)
            and row["prompt"]==297 and row["output"]==65, "frozen boolean call drift")


def record(path, value, audit):
    if audit:
        require(read(path)==json.loads(json.dumps(value)),f"changed {path.name}")
    else:
        write(path,value)


def main(argv=None, *, audit=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--inputs-root",type=Path,required=True)
    parser.add_argument("--build-manifest",type=Path,required=True)
    parser.add_argument("--source-sha",required=True)
    parser.add_argument("--build-sha256",required=True)
    parser.add_argument("--seconds",type=int,required=True)
    parser.add_argument("--tool-request", type=Path, help="Optional frozen reserve_vials request")
    parser.add_argument("--tool-sha256")
    args = parser.parse_args(argv)
    require(args.seconds>0 and digest(args.build_manifest)==args.build_sha256,"budget or build mismatch")
    root = args.inputs_root.resolve(strict=True)
    lock = ROOT/"inputs.lock.json"
    entries = read(lock)["files"]
    pin, = [e for e in entries if e["path"].endswith("/profiles/default.qprof")]
    profile = registered_input(root,pin)
    files = verify_build(read(args.build_manifest),args.source_sha,profile)
    shards = sorted(registered_input(root,e) for e in entries if e["purpose"]=="GGUF weights")
    require(len(set(shards))==2,"missing GGUF pair")
    tool = None
    if args.tool_request or args.tool_sha256:
        require(args.tool_request and digest(args.tool_request) == args.tool_sha256,
                "Expected the pinned optional Boolean tool request")
        tool = read(args.tool_request)
        require(isinstance(tool, dict) and tool, "Missing Boolean tool request")
    out = args.out.resolve()
    if not audit:
        out.mkdir()
        (out/"profiles").mkdir()
        shutil.copyfile(profile,out/"profiles/default.qprof")
    require(digest(profile)==digest(out/"profiles/default.qprof"),"changed profile")
    deadline = monotonic()+args.seconds
    runtime = Runtime(files,shards,out,deadline)
    runtime.env["QWENSTEIN_ENGINE_REPLAY_IDS"]="1"
    record(out/"registration.json",dict(seconds=args.seconds,source=args.source_sha,build=args.build_sha256,
          lock=digest(lock),tool_request_sha256=args.tool_sha256,runner=digest(Path(__file__))),audit)
    generated,results = [],{}
    for mode in ("disabled","strict","compatible"):
        strict = mode!="compatible"
        enabled = mode!="disabled"
        folder = out/mode
        runtime.env["QWENSTEIN_ENGINE_AGENT_API"]="1" if enabled else "0"
        server = runtime.server(folder,4096,ram="0" if enabled else "4G",strict=strict,static=True)
        with (nullcontext(None) if audit else server) as port:
            verify_loaded(files,read(folder/"loaded.json"),SERVER,mode)
            log = (folder/"server.log").read_text(encoding="utf8")
            policy = log_value(log,"qwenstein server policy")
            verify_geometry(policy,4096,False,"slots_per_pool")
            require(policy["strict_k2"] is strict and policy["bare_boolean"]==("0" if strict else "1")
                    and policy["cache_disk_bytes"]==0 and policy["cache_ram_active"] is (not enabled),"policy drift")
            client = Session(folder,port,deadline)
            if not enabled:
                if not audit:
                    check_browser_urls(log, port, deadline)
                body,resumed = continuity(client)
            else:
                if strict:
                    fresh = client.request("fresh",CHAT,body)
                    require(fresh==dict(resumed,cached=0) and fresh["text"]=="OK","continuation drift")
                generated.append(agents(client,tool,strict))
        client.finish()
        results[mode] = client.calls
    if tool is not None:
        require(generated[0] and generated[0]==generated[1],"boolean parser changed generated IDs")
    remaining(deadline,1)
    record(out/"results.json",dict(completed=results,verified=True,boolean_tool="passed" if tool else "not_run",
                                   tool_generated_sha256=generated[0]),audit)


if __name__=="__main__":
    main()
