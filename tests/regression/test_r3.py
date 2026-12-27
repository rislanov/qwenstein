"""Replay fixture for semantic and completed tool-call timing."""
from hashlib import sha256
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import unittest

from runtime import write


def stream(port, turn, deadline_s, path, incoming):
    body = turn['body']
    if turn.get('endpoint', '/v1/chat/completions') != '/v1/chat/completions' or body.get('stream') is not True:
        raise ValueError('registered replay requires streamed chat completions')
    started = perf_counter()
    deadline = started + deadline_s
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if 'session' in turn:
        headers['X-Qwenstein-Session'] = turn['session']
    wire = {'body': body, 'request_sha256': sha256(json.dumps(body, ensure_ascii=False).encode('utf-8')).hexdigest(),
            'raw_events': [], 'after_tool': body['messages'][-1].get('role') == 'tool'}
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=deadline_s)
    try:
        connection.request('POST', '/v1/chat/completions', json.dumps(body, ensure_ascii=False).encode(), headers)
        with connection.getresponse() as reply:
            wire['status'] = reply.status
            if reply.status != 200 or reply.headers.get_content_type() != 'text/event-stream':
                raise ValueError(f'replay HTTP status or content type: {reply.status}')
            for event, elapsed in incoming(reply, started, wire, deadline):
                if event.get('truncated'):
                    raise ValueError('truncated replay')
                if event.get('id'):
                    wire.setdefault('request_id', event['id'])
                for choice in event.get('choices', ()):
                    delta = choice.get('delta', {})
                    if delta.get('content') or delta.get('tool_calls'):
                        wire.setdefault('semantic_ttft_s', elapsed)
                    if choice.get('finish_reason'):
                        wire['finish_reason'] = choice['finish_reason']
                        if choice['finish_reason'] == 'tool_calls':
                            wire['complete_tool_call_s'] = elapsed
                if event.get('usage'):
                    wire['usage'] = event['usage']
            if not all(k in wire for k in ('semantic_ttft_s', 'finish_reason', 'request_id')):
                raise ValueError('incomplete replay stream witness')
            wire['done'] = True
    finally:
        connection.close()
        wire['elapsed_s'] = perf_counter() - started
        write(path, wire)
    return wire


def timings(rows):
    sample = [x['semantic_ttft_s'] for x in rows if x['after_tool'] and x.get('semantic_ttft_s') is not None]
    times = [x['wire_s'] for x in rows]
    if not sample or not times or any(not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0
                                      for v in (*sample, *times)):
        raise ValueError('missing or invalid R3 timing witnesses')
    return {'request_total_s': sum(times), 'post_tool_samples': sample, 'post_tool_p50_s': median(sample),
            'post_tool_p95_s': sorted(sample)[math.ceil(0.95*len(sample))-1]}


class ClientContracts(unittest.TestCase):
    def test_replay_sse_measures_complete_multi_call(self):
        def fixture_events(reply, started, wire, deadline):
            for line in reply:
                if line.strip() == b'data: [DONE]':
                    return
                if line.startswith(b'data: '):
                    yield json.loads(line[6:]), perf_counter() - started
            self.fail('missing DONE')

        self.check_sse(fixture_events)

    def check_sse(self, incoming):
        class Fixture(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                chunk = {'id': 'fixture', 'choices': [{'delta': {'tool_calls': [{'index': 0}, {'index': 1}]}}]}
                end = {'id': 'fixture', 'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]}
                self.wfile.write((f'data: {json.dumps(chunk)}\n\ndata: {json.dumps(end)}\n\n'
                                  'data: [DONE]\n\n').encode())

        with ThreadingHTTPServer(('127.0.0.1', 0), Fixture) as server, TemporaryDirectory() as tmp:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                current = stream(server.server_port, {'body': {'messages': [{'role': 'tool'}], 'stream': True}},
                                 3, Path(tmp) / 'wire.json', incoming)
                self.assertTrue(current['done'])
                self.assertTrue(current['after_tool'])
                self.assertLessEqual(current['semantic_ttft_s'], current['complete_tool_call_s'])
                item = {'semantic_ttft_s': current['semantic_ttft_s'], 'wire_s': current['elapsed_s'],
                        'after_tool': current['after_tool']}
                self.assertEqual(timings([item])['post_tool_p95_s'], current['semantic_ttft_s'])
                with self.assertRaises(ValueError):
                    timings([item | {'wire_s': float('nan')}])
            finally:
                server.shutdown()
                worker.join()
