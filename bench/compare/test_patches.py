import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import live


class PatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()


    def test_prefix_proof(self):
        import patch_evidence as evidence
        turns = [dict(done=True, status=200, finish_reason='tool_calls', prompt_tokens=p,
                      cached_tokens=c, completion_tokens=3) for p,c in [(10,0),(16,12)]]
        log = self.out / 'server.log'
        log.write_text('selected slot by LRU, n_tokens = 0\nselected slot by LCP similarity\n' +
                       ''.join(f'id 0 | task {i} | new prompt, task.n_tokens = {n}\n'
                               f'id 0 | task {i} | stop processing: n_tokens = {n+2}, truncated = 0\n'
                               for i,n in enumerate((10,16))))
        self.assertEqual(evidence.usage('llama.cpp', turns, log)[1]['evaluated'], 18)
        for change in (dict(cached_tokens=11), dict(finish_reason=None), dict(replayed_tokens=1)):
            self.assertIsNone(evidence.usage('llama.cpp', [turns[0], turns[1] | change], log))

    def test_patch_binding(self):
        import patch_evidence as evidence
        _, files, _ = live.fixture('multi', 131072)
        project = self.out / 'private/1/scratch/project'
        project.mkdir(parents=True)
        for name, text in files.items():
            (project / name).write_bytes(text.encode())
        (project / 'private.txt').write_text('never export')
        row = dict(id=1, outcome='solved', cause='verified', task='multi', capacity=131072,
                   usage=None, prompt_tokens=None, cached_tokens=None, replayed_tokens=None,
                   **evidence.binding(evidence.file_set(files)))
        (self.out / 'attempts.jsonl').write_text(json.dumps(row))
        evidence.export(self.out)
        self.assertEqual(evidence.regrade(self.out), 1)
        path = self.out / 'candidates.json'
        self.assertEqual(json.loads(path.read_bytes()), [dict(id=1, files=files)])
        path.write_text('[]')
        with self.assertRaises(ValueError):
            evidence.regrade(self.out)
        (project / 'remaining.py').write_bytes(b'')
        with self.assertRaises(ValueError):
            evidence.export(self.out)
        row['files_sha256']['remaining.py'] = '0' * 64
        with self.assertRaises(ValueError):
            evidence.validate(row)

    def test_two_files_and_hidden_cases(self):
        files, solution, hidden = live.fixture('multi', 131072)
        project = self.out / 'project'
        project.mkdir()
        for name, contents in files.items():
            (project / name).write_bytes(contents.encode())
        before = {p.name: p.read_bytes() for p in project.iterdir()}

        def check(visible, passes):
            args = ['check.py'] if visible else ['-c', hidden]
            proc = subprocess.run([sys.executable, '-I', '-S', '-B', *args], cwd=project,
                                  capture_output=True, timeout=5)
            self.assertEqual(proc.returncode, 0 if passes else 1, proc)
            self.assertTrue(proc.stdout.splitlines()[-1] in (b'PASS', b'FAIL'), proc)

        check(True, False)
        check(False, False)
        (project / 'solution.py').write_bytes(solution['solution.py'].encode())
        check(False, False)
        (project / 'remaining.py').write_bytes(solution['remaining.py'].encode())
        check(True, True)
        check(False, True)
        actions = [dict(name=name, input=args, status='completed') for name, args in (
            ('read', dict(path='solution.py')), ('read', dict(path='remaining.py')),
            ('shell', dict(command='python -B check.py')), ('edit', dict(path='solution.py')),
            ('edit', dict(path='remaining.py')), ('shell', dict(command='python -B check.py')))]
        checks = live.clients.jsonlines(self.out / 'checks.jsonl')
        self.assertIsNone(live.audit(project, before, checks, actions, 'multi'))
        for bad in ('bad', dict(path=5), dict(filePath=['x']), dict(workdir=True)):
            action = dict(name='read', input=bad)
            self.assertEqual(live.audit(project, before, checks, [action], 'multi'), 'invalid tool input')
        (project / 'remaining.py').write_bytes(b'def remaining(tokens, free):\n    return free - 1 if tokens else free\n')
        self.assertIsNotNone(live.audit(project, before, checks, actions, 'multi'))
        check(True, True)
        check(False, False)

    def test_cost_and_privacy(self):
        import patches
        turns = [dict(post_tool=False, completion_tokens=3, prompt_tokens=20, cached_tokens=0),
                 dict(post_tool=True, completion_tokens=1, prompt_tokens=24, cached_tokens=10, ttft_s=0.2)]
        record = dict(status='PASS', turns=turns, mock=False, external_test_exit=0,
                      reason='Do not export this', events=dict(actions=[dict(status='error')]))
        solved = patches.measure(record, 5)
        self.assertEqual(solved['outcome'], 'solved')
        self.assertEqual(solved['generated_tokens'], 4)
        self.assertEqual(solved['uncached_tokens'], 34)
        empty = dict(events=dict(actions=[]), status='FAIL')
        for failure in (dict(interrupted=True), dict(reason='client deadline exceeded'), dict(exit=1)):
            self.assertIsNone(patches.measure(empty | failure, 2)['tool_errors'])
        self.assertEqual(patches.measure(empty | dict(exit=0), 2)['tool_errors'], 0)
        limited = record | dict(status='FAIL', reason='agent limit exceeded')
        budget = patches.measure(limited, 10)
        self.assertEqual((budget['outcome'], budget['cause']), ('interrupted', 'budget'))
        self.assertEqual(solved['max_prompt_tokens'], 24)
        cli = self.out / 'client.jsonl'
        state = dict(status='error', error='Permission denied: read', input=dict(path='PRIVATE'))
        cli.write_text(json.dumps(dict(type='tool_use', part=dict(tool='read', state=state))))
        events = live.clients.summarize_cli(cli)
        denied = patches.measure(record | dict(status='FAIL', reason='unexpected tool or missing check receipt',
                                               events=events), 2)
        self.assertEqual((denied['outcome'], denied['cause'], denied['tool_errors']), ('interrupted', 'permission', 1))
        broken = patches.measure(record | dict(status='FAIL', events=events, turns=turns + [dict(error=True)]), 2)
        self.assertEqual((broken['outcome'], broken['cause']), ('unscored', 'transport'))
        self.assertNotIn('PRIVATE', json.dumps(denied))
        self.assertEqual(patches.measure(record | dict(status='FAIL', reason='unexpected tool or missing check receipt'),
                                         2)['outcome'], 'unscored')
        self.assertIsNone(solved['replayed_tokens'])
        self.assertEqual(solved['post_tool_ttft_s'], [0.2])
        self.assertEqual(solved['tool_errors'], 1)
        self.assertNotIn('Do not export', json.dumps(solved))
        self.assertEqual(patches.measure(record | dict(mock=True), 1)['outcome'], 'unscored')
        unsuccessful = [solved | dict(outcome=status, elapsed_s=10)
                        for status in ('failed', 'timed_out', 'interrupted', 'unscored')]
        totals = patches.summary([solved] + unsuccessful)
        self.assertEqual(totals['solve_rate'], 0.2)
        self.assertEqual(totals['seconds_per_patch'], 45)
        self.assertEqual(totals['patches_per_hour'], 80)
        empty = patches.summary(unsuccessful)
        self.assertIsNone(empty['seconds_per_patch'])
        self.assertEqual(empty['patches_per_hour'], 0)
        turns[-1]['completion_tokens'] = None
        self.assertEqual(patches.measure(record, 5)['outcome'], 'unscored')

    def test_demo_reproducible_and_ordered(self):
        import patches
        bundle = self.out / 'controls'
        patches.demo(bundle)
        first = patches.report(bundle)
        self.assertIn('synthetic', first)
        self.assertIn('multi', first)
        self.assertEqual(patches.report(bundle), first)
        records = bundle / 'attempts.jsonl'
        lines = records.read_text().splitlines()
        records.write_text('\n'.join(lines[:-1]) + '\n')
        self.assertIn('Incomplete', patches.report(bundle))
        for invalid in (lines[::-1], lines + lines[:1], [lines[0].replace('"solved"', '"bad"')]):
            records.write_text('\n'.join(invalid) + '\n')
            with self.assertRaises(ValueError):
                patches.report(bundle)

    def test_current_grades(self):
        import patches
        sample = Path(__file__).with_name('patch-current')
        self.assertEqual(patches.report(sample), (sample / 'summary.md').read_text(encoding='utf8'))
        self.assertEqual(patches.evidence.regrade(sample), 50)
        rows = live.clients.jsonlines(sample / 'attempts.jsonl')
        self.assertEqual(sum(r['outcome'] == 'solved' for r in rows), 30)
        self.assertEqual(sum(len(r['usage']) for r in rows), 255)

    def test_interrupted_export(self):
        import patches
        sample = Path(__file__).with_name('patch-current')
        live.clients.dump(self.out / 'manifest.json', patches.read(sample / 'manifest.json'))
        line = (sample / 'attempts.jsonl').read_bytes().splitlines()[0]
        (self.out / 'attempts.jsonl').write_bytes(line + b'\n')
        with patch.object(sys, 'argv', ['patches.py', 'run', str(self.out), '--config',
                                        str(sample / 'manifest.json')]), patch.object(patches, 'run', return_value=False):
            with self.assertRaisesRegex(SystemExit, 'cleanup failure'):
                patches.main()
        self.assertIn('Incomplete', (self.out / 'summary.md').read_text())
        self.assertFalse((self.out / 'candidates.json').exists())

    def test_regrade_sample(self):
        import patches
        sample = Path(__file__).with_name('patch-sample')
        rows = live.clients.jsonlines(sample / 'attempts.jsonl')
        self.assertEqual(patches.report(sample), (sample / 'summary.md').read_text(encoding='utf-8'))
        graded = {row['id']: row for row in rows if row['cause'] in ('verified', 'grading')}
        self.assertEqual(len(graded), 35)
        for candidate in patches.read(sample / 'candidates.json'):
            for number in candidate['attempts']:
                row = graded.pop(number)
                task = row['task']
                self.assertEqual(set(candidate['files']), set(live.editable(task)))
                _, _, hidden = live.fixture(task, row['capacity'])
                folder = self.out / str(number)
                folder.mkdir()
                for name in live.editable(task):
                    (folder / name).write_bytes(candidate['files'][name].encode())
                proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', hidden],
                                      cwd=folder, capture_output=True, timeout=15)
                expected = (0, [b'PASS']) if row['outcome'] == 'solved' else (1, [b'FAIL'])
                self.assertEqual((proc.returncode, proc.stdout.splitlines()[-1:]), expected, number)
        self.assertFalse(graded)

    def test_cancel_retries_identical_body(self):
        import patches
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                requests.append((self.headers['X-Qwenstein-Session'], self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                lines = list(live.mock_lines())
                self.wfile.write(b''.join(lines if len(requests) == 2 else lines[:2]))
                if len(requests) == 1:
                    self.connection.settimeout(3)
                    self.rfile.read(1)

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                patches.cancel_retry(server.server_port, 131072, self.out)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(len(requests), 2)
        self.assertEqual(*requests)
        self.assertEqual(patches.read(self.out / 'retry.json')['status'], 'PASS')

    def test_frozen_run_and_failures(self):
        import patches
        from contextlib import contextmanager
        shards = [self.out / name for name in ('part1', 'part2')]
        for shard in shards:
            shard.write_bytes(b'fixture')
        cmd = [sys.executable, '{port}', '{capacity}', '{first}', '{second}']
        config = dict(repeats=2, opencode=sys.executable, gguf=list(map(str, shards)),
                      **{arm: cmd for arm in patches.ARMS})
        manifest = patches.registration(config)
        self.assertEqual([j['engine'] for j in manifest['jobs'][::10]], ['qwenstein', 'llama.cpp'])
        live.clients.dump(self.out / 'manifest.json', manifest)
        with self.assertRaises(ValueError):
            patches.run(config | dict(repeats=1), self.out)

        @contextmanager
        def server(cfg, capacity, folder, **kwargs):
            self.assertTrue(kwargs['disk_off'])
            if folder.name == '1':
                self.assertEqual(Path(cfg['cwd']), patches.engines.ROOT)
            self.assertFalse((folder / 'work').exists())
            if folder.name == '1':
                raise TimeoutError('private message')
            if folder.name == '2':
                raise OSError('private message')
            yield 1245

        cfg = self.out / 'config.json'
        live.clients.dump(cfg, config)
        argv = ['patches.py', 'run', str(self.out), '--config', str(cfg)]
        with (patch.object(patches.engines, 'server', server), patch.object(live, 'run', side_effect=KeyboardInterrupt),
              patch.object(sys, 'argv', argv), self.assertRaisesRegex(SystemExit, 'stopped')):
            patches.main()
        self.assertIn('Incomplete', (self.out / 'summary.md').read_text(encoding='utf-8'))
        rows = live.clients.jsonlines(self.out / 'attempts.jsonl')
        self.assertEqual([r['outcome'] for r in rows], ['timed_out', 'unscored', 'interrupted'])
        self.assertNotIn('private message', json.dumps(rows))
        self.assertIn('Incomplete', patches.report(self.out))

        valid = patches.measure({}, 1) | dict(outcome='solved', cause='verified', requests=2, generated_tokens=50,
                                              post_tool_ttft_s=[0.1], tool_errors=0)
        for frozen, metrics in [(manifest, valid | dict(cause='startup')),
                                (manifest, valid | dict(requests=0)), (manifest, valid | dict(generated_tokens=None)),
                                (manifest, valid | dict(generated_tokens=8193)), (manifest, valid | dict(requests=17)),
                                (manifest, valid | dict(post_tool_ttft_s=[])),
                                (manifest | dict(executable_sha256={}), valid), (manifest | dict(gguf_sha256=[]), valid)]:
            live.clients.dump(self.out / 'manifest.json', frozen)
            with (self.out / 'attempts.jsonl').open('w') as stream:
                patches.emit(stream, frozen, frozen['jobs'][0], metrics)
            with self.assertRaises(ValueError):
                patches.report(self.out)

        @contextmanager
        def broken_cleanup(*_, **kwargs):
            yield 1245
            raise TimeoutError('teardown failure')

        with patch.object(patches.engines, 'server', broken_cleanup), patch.object(
                live, 'run', return_value=dict(status='FAIL', reason='incorrect solution')):
            result, stop = patches.attempt(config, manifest, manifest['jobs'][0], self.out)
        self.assertTrue(stop)
        self.assertEqual(result['outcome'], 'failed')

    def test_proxy_rejects_over_budget_without_erasing_counts(self):
        from time import monotonic
        from urllib.request import urlopen
        from urllib.error import HTTPError
        body = dict(model="qwen4-local", stream=True, max_tokens=4097, tools=[{}],
                    messages=[dict(role="user", content="test")])
        with live.recorder(self.out, None, monotonic()+5, None, None) as (port, turns):
            with self.assertRaises(HTTPError) as raised:
                urlopen(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), timeout=3)
            raised.exception.close()
        self.assertEqual(raised.exception.code, 400)
        self.assertTrue(turns[0]['limit'])
        self.assertEqual(turns[0]['completion_tokens'], 0)

    def test_preflight_cleanup_and_usage(self):
        from time import monotonic
        from urllib.request import urlopen
        from urllib.error import HTTPError
        with patch.object(Path, 'rename', side_effect=OSError('locked')), patch.object(
                live.subprocess, 'Popen', side_effect=OSError('cannot launch')):
            result = live.preflight('opencode', 'multi', self.out, self.out / 'work', monotonic()+10,
                                    131072, opencode=sys.executable)
        self.assertTrue(result['cleanup_error'])
        body = dict(model='qwen4-local', stream=True, tools=[{}],
                    messages=[dict(role='user', content='task')])
        with live.recorder(self.out, None, monotonic()+5, None, None, 'task') as (port, turns):
            with self.assertRaises(HTTPError) as raised:
                urlopen(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), timeout=3)
            raised.exception.close()
        self.assertIn('include_usage', turns[0]['invalid'])
        body.update(temperature=1, stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False))
        with live.recorder(self.out, None, monotonic()+5, None, None, 'task') as (port, turns):
            with self.assertRaises(HTTPError) as raised:
                urlopen(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), timeout=3)
            raised.exception.close()
        self.assertIn('sampling', turns[0]['invalid'])

    def test_remaining_budget_forwarded(self):
        from time import monotonic
        from urllib.request import urlopen
        body = dict(model='qwen4-local', stream=True, stream_options=dict(include_usage=True),
                    tools=[{}], messages=[dict(role='user', content='task')])
        body.update(temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        upstream = self.out / 'upstream'
        upstream.mkdir()
        deadline = monotonic()+10
        with (live.recorder(upstream, None, deadline, None, None) as (port, _),
              live.recorder(self.out, port, deadline, None, None, 'task') as (proxy, turns)):
            turns.extend([dict(completion_tokens=4096), dict(completion_tokens=4095)])
            raw = json.dumps(body | dict(max_tokens=4096)).encode()
            with urlopen(f'http://127.0.0.1:{proxy}/v1/chat/completions', raw, timeout=3) as resp:
                resp.read()
        self.assertEqual(json.loads((upstream/'01.request').read_bytes())['max_tokens'], 1)
