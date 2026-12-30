import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from time import monotonic
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import live


class LiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_oracles(self):
        for task, capacity in [('repair', 131072), ('log', 131072), ('repo', 131072), ('repo', 262144)]:
            files, correct, hidden = live.fixture(task, capacity)
            project = self.out / 'project'
            project.mkdir(exist_ok=True)
            (project / 'check.py').write_text(files['check.py'])
            for candidate, success in [(files['solution.py'], False), (correct, True),
                                       ('print("PASS")', False), ('import sys; sys.exit(0)', False)]:
                (project / 'solution.py').write_text(candidate)
                for args in (['check.py'], ['-c', hidden]):
                    proc = subprocess.run([sys.executable, '-B', *args], cwd=project, capture_output=True)
                    self.assertEqual(proc.returncode == 0, success, proc.stdout)
                    if args[0] == '-c':
                        self.assertEqual(proc.stdout.splitlines()[-1:], [b'PASS' if success else b'FAIL'])
            receipts = live.clients.jsonlines(self.out/'checks.jsonl')
            self.assertEqual([r['passed'] for r in receipts[-4:]], [False, True, False, False])
            if task == 'repo':
                (project / 'solution.py').write_text(correct.replace('free - ', 'free + '))
                self.assertNotEqual(subprocess.run([sys.executable, '-c', hidden], cwd=project,
                                                   capture_output=True).returncode, 0)

    def test_wire_history_and_identity(self):
        history = live.inject_rules('archive\n' * 100, 131072)
        body = {'model': 'qwen4-local', 'stream': True, 'messages': [{'role': 'user', 'content': history}],
                'tools': [{'function': {'name': 'read', 'parameters': {'properties': {'path': {}}}}}]}
        for i, (expected, text, status) in enumerate([(None, history, 200), ('bad', history, 400),
                                                     (None, history[:200], 400)]):
            out = self.out / str(i)
            out.mkdir()
            body['messages'][0]['content'] = text
            raw = json.dumps(body).encode()
            with live.recorder(out, None, monotonic()+5, history, expected) as (port, turns):
                request = Request(f'http://127.0.0.1:{port}/v1/chat/completions', raw)
                try:
                    with urlopen(request, timeout=3) as response:
                        self.assertEqual(response.status, status)
                        self.assertIn(b'[DONE]', response.read())
                except HTTPError as error:
                    error.close()
                    self.assertEqual(error.code, status)
                self.assertEqual((out / '01.request').read_bytes(), raw)
            self.assertEqual(turns[0]['body_sha256'], live.clients.digest(raw))
            if status == 200:
                self.assertIsNotNone(turns[0]['ttft_s'])
                self.assertIsNone(turns[0]['cached_tokens'])

    def test_no_client_before_deadline(self):
        rejected = live.run('unknown', 'repair', 1, self.out, self.out / 'work', monotonic()+1, 131072)
        self.assertEqual(rejected['status'], 'UNSUPPORTED')
        result = live.run('opencode', 'repair', 1, self.out, self.out / 'work', monotonic()-1, 131072)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['turns'], [])

    def test_missing_opencode(self):
        for func, args in ((live.preflight, ()), (live.run, (1,))):
            for options in ({}, {'opencode': self.out / 'missing.exe'}, {'opencode': self.out}):
                with self.subTest(entry=func.__name__, options=options):
                    result = func('opencode', 'repair', *args, self.out, self.out / 'work',
                                  monotonic() + 5, 131072, **options)
                    self.assertEqual(result['status'], 'UNSUPPORTED', result)
                    self.assertEqual(result['reason'], 'OpenCode missing')
                    self.assertEqual(result['turns'], [])
                    self.assertFalse((self.out / 'work').exists())

    def test_client_roundtrip_and_test_integrity(self):
        # A fixture CLI goes through the real recorder, server, tool receipts and external process.
        from unittest.mock import patch
        fake = self.out / 'fixture-cli.py'
        fake.write_text('''import json, sys, subprocess
from pathlib import Path
from urllib.request import Request, urlopen
project = Path.cwd()
history = sys.stdin.buffer.read().decode()
messages = [{"role":"user","content":history+sys.argv[-1]}]
def request():
    data = json.dumps(dict(messages=messages, model='qwen4-local', tools=[dict(type="function",function=dict(name=n)) for n in ("read","shell","edit")],
                          stream=True, stream_options=dict(include_usage=True), temperature=0,
                          chat_template_kwargs=dict(enable_thinking=False), max_tokens=4096)).encode()
    with urlopen(Request(sys.argv[1], data)) as response:
        response.read()
def action(tool, args, is_error=False):
    state = dict(status="error" if is_error else "completed", input=args)
    print(json.dumps(dict(type="tool_use", part=dict(tool=tool, state=state))))
    messages.append({"role":"tool","content":tool})
def test():
    result = subprocess.run([sys.executable, "-B", "check.py"], capture_output=True)
    action("shell", {"command":"python -B check.py"}, result.returncode != 0)
request()
if sys.argv[2] != 'mock':
    action("read", {"filePath":"solution.py"})
    test()
    Path("solution.py").write_text(sys.argv[3])
    action("edit", {"filePath":"solution.py"})
    test()
    request()
    if sys.argv[2] == 'altered':
        Path("check.py").write_text("print('PASS')")
''')
        history = live.inject_rules('archive line\n' * 4000, 131072)
        correct = live.fixture('repo', 131072)[1]
        workspace = self.out / 'work'
        deadline = monotonic() + 15
        configure = live.clients.configure
        def fixture_cli(scratch, project, port, capacity):
            flags, env = configure(scratch, project, port, capacity)
            self.assertEqual(flags[:3], ['--standalone', 'run', '--model'])
            config = json.loads(Path(env["OPENCODE_CONFIG"]).read_text())
            self.assertFalse(config["compaction"]["auto"])
            model = config["providers"]["qwenstein"]["models"]["qwen4-local"]
            self.assertEqual(model["limit"]["context"], capacity)
            self.assertIs(model['body']['stream_options']['include_usage'], True)
            address = f'http://127.0.0.1:{port}/v1/chat/completions'
            return [str(fake), address, mode, correct], env
        with patch.object(live.clients, 'configure', fixture_cli):
            mode = 'mock'
            data = live.preflight('opencode', 'repo', self.out, workspace, deadline, 131072, history,
                                  opencode=sys.executable)
            self.assertEqual(data['status'], 'PASS', data)
            expected = data['turns'][0]['body_sha256']
            for mode in ('ok', 'altered'):
                out = self.out / mode
                upstream = out / 'upstream'
                upstream.mkdir(parents=True)
                calls = [dict(index=i, id=str(i), function=dict(name=name, arguments='{}'))
                         for i, name in enumerate(('read','shell','edit','shell'))]
                choice = dict(delta=dict(tool_calls=calls), finish_reason='tool_calls')
                first = [b'data: ' + json.dumps(dict(choices=[choice], usage=dict(completion_tokens=128))).encode() + b'\n',
                         b'\n', b'data: [DONE]\n', b'\n']
                replies = [first, live.mock_lines()]
                with (patch.object(live, 'mock_lines', side_effect=replies),
                      live.recorder(upstream, None, deadline, history, expected) as (port, turns)):
                    data = live.run('opencode', 'repo', port, out, workspace, deadline, 131072, history, expected,
                                    opencode=sys.executable)
                self.assertEqual(data['status'], 'PASS' if mode == 'ok' else 'FAIL', data)
                self.assertTrue(data['turns'][-1]['post_tool'])
                self.assertEqual(turns[0]['body_sha256'], expected)
                if mode == 'altered':
                    self.assertIn('protected', data['reason'])
                    self.assertFalse((out / 'external.log').exists())
