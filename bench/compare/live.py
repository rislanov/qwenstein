"""Single-client tasks. Only preflight uses a synthetic provider."""
from contextlib import contextmanager
from difflib import unified_diff
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
from threading import Thread
from textwrap import indent
from time import monotonic, perf_counter

import replay

import clients

CHECK = '''import ast, hashlib, json, sys, time
from pathlib import Path
start = time.monotonic()
source = Path("solution.py").read_bytes()
tree = ast.parse(source)
allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Expr,
           ast.If, ast.IfExp, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq,
           ast.NotEq, ast.Name, ast.Load, ast.Store, ast.Assign, ast.Call, ast.Constant,
           ast.BinOp, ast.Add, ast.Sub, ast.FloorDiv, ast.UnaryOp, ast.USub)
if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
    or tree.body[0].name != 'blocks' or tree.body[0].decorator_list
    or len(source) > 4096 or any(
        type(n) not in allowed or isinstance(n, ast.FunctionDef) and n is not tree.body[0]
        or isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in ('min','max'))
        or isinstance(n, ast.Constant) and type(n.value) not in (int, str)
        for n in ast.walk(tree))):
    sys.exit("Use a single function with integer comparisons, +/- , //, min/max.")
local = {}
exec(compile(tree, 'solution.py', 'exec'), {'__builtins__': {'min': min, 'max': max}}, local)
passed = True
for tokens, free, expected in CASES:
    value = local['blocks'](tokens, free)
    print(tokens, free, 'got', value, 'expected', expected)
    passed &= type(value) is int and value == expected
print('PASS' if passed else 'FAIL')
'''
RECEIPT = '''row = dict(passed=passed, log=sys.argv[1:] == ['log'], elapsed_s=time.monotonic()-start,
           sha256=hashlib.sha256(source).hexdigest())
with Path('../checks.jsonl').open('a') as out:
    print(json.dumps(row), file=out)
sys.exit(int(not passed))
'''


def params(capacity):
    return {131072: (16, 2, 3), 262144: (32, 5, 7)}[capacity]


def inject_rules(history, capacity):
    size, reserve, sentinel = params(capacity)
    mid = history.find('\n', len(history)//2)
    if mid < 0:
        mid = len(history)//2
    return (f'allocator/pages.md: blocks must round token demand up to whole {size}-token pages.\n'
            + history[:mid] + f'\nallocator/budget.md: keep {reserve} free pages reserved even under pressure.\n'
            + history[mid:] + f'\nallocator.log: sentinel demand -1 requests {sentinel} pages subject to budget.\n')


def editable(task):
    return ('solution.py', 'remaining.py') if task == 'multi' else ('solution.py',)


def multi_check(cases, *, visible):
    # Use the same restricted checker for both entry points. Hash both files in
    # receipt order, with a separator forbidden in Python source.
    setup, test = CHECK.split('tree = ', 1)
    setup += 'other = Path("remaining.py").read_bytes()\n'
    test = 'tree = ' + test
    remaining = [(n, f, f - allocated) for n, f, allocated in cases]
    checks = (test.replace('CASES', repr(cases)) + 'first = passed\nsource = other\n'
              + test.replace('CASES', repr(remaining)).replace("'blocks'", "'remaining'")
              + 'passed &= first\n')
    setup += 'both = source + bytes(1) + other\npassed = False\ntry:\n'
    checks = indent(checks, '    ') + 'except (Exception, SystemExit):\n    passed = False\n'
    checks += 'print("PASS" if passed else "FAIL")\n'
    return setup + checks + ('source = both\n' + RECEIPT if visible else 'sys.exit(int(not passed))')


def fixture(task, capacity):
    size, reserve, sentinel = params(capacity) if task == 'repo' else (16, 0, 0)
    docs = ('Return allocated page count for integer token demand and nonnegative free pages. '
            'Never allocate negative pages. Nonpositive demand defaults to zero. '
            + ('Apply the allocator rules from the supplied archive. The archive is inline. Its labels are not files.' if task == 'repo'
               else 'Round demand up to whole 16-token pages and cap at available free pages.'))
    signature = 'def blocks(tokens, free):\n'
    buggy = 'tokens // 16' if task != 'log' else '(tokens + 16) // 16'
    initial = signature + f'    return min(free, {buggy})\n'
    correct = signature + (f'    demand = {sentinel} if tokens == -1 else (tokens + {size-1}) // {size}\n'
                           f'    return max(0, min(demand, free - {reserve}))\n')
    # No solution constants or reserve/sentinel examples in the public test for repo.
    public = [(16, 10, 1), (17, 10, 2)] if task == 'log' else [(1, 100, 1), (0, 100, 0)]
    hidden = [(n, f, min(max(0, f-reserve), sentinel if n == -1 else
                         max(0, -(-n // size)))) for n in (-50, -1, 0, 1, 16, 17, 32, 33, 201, 1024)
              for f in (0, reserve, reserve+1, 10, 100)]
    if task == 'multi':
        docs += (' Also fix remaining(tokens, free) in remaining.py to independently return the '
                 'number of free pages left after allocation. Do not import either file.')
        return ({'solution.py': initial, 'README.txt': docs, 'check.py': multi_check(public, visible=True),
                 'remaining.py': 'def remaining(tokens, free):\n    return free\n'},
                {'solution.py': correct, 'remaining.py': 'def remaining(tokens, free):\n'
                 '    return free - min(free, max(0, (tokens + 15) // 16))\n'},
                multi_check(hidden, visible=False))
    log = ('import sys\nif sys.argv[1:] == ["log"]:\n    for i in range(400): print("build", i, "page allocator OK")\n'
           '    print("FINAL FAIL: exact-page token batches overallocated")\n') if task == 'log' else ''
    setup, test = CHECK.split('tree = ', 1)
    checked = setup + 'passed = False\ntry:\n' + indent('tree = '+test.replace('CASES', repr(public)), '    ')
    checked += 'except (Exception, SystemExit) as exc:\n    print(exc)\n    passed = False\n'
    return ({'solution.py': initial, 'README.txt': docs,
             'check.py': log + checked + RECEIPT},
            correct, setup + 'passed = False\ntry:\n' + indent('tree = '+test.replace('CASES', repr(hidden)), '    ')
            + 'except (Exception, SystemExit):\n    print("FAIL")\n    passed = False\nsys.exit(int(not passed))')


def mock_lines():
    identity = dict(id='mock', object='chat.completion.chunk', created=1, model=clients.MODEL)
    for delta, finish in [({'role': 'assistant', 'content': 'OK'}, None), ({}, 'stop')]:
        choice = dict(index=0, delta=delta, finish_reason=finish)
        yield b'data: ' + json.dumps(dict(identity, choices=[choice])).encode() + b'\n'
        yield b'\n'
    yield b'data: [DONE]\n'
    yield b'\n'


@contextmanager
def recorder(out, upstream, deadline, history, expected, task_marker=None, *, mock_reply=None):
    turns = []

    class Capture(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path != '/v1/models':
                return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'object':'list','data':[{'id':clients.MODEL,'object':'model'}]}).encode())

        def do_POST(self):
            started = monotonic()
            start = perf_counter()
            connection = None
            row = dict(ttft_s=None, elapsed_s=None, prompt_tokens=None, cached_tokens=None,
                       completion_tokens=None, post_tool=False, input_sha256=None, body_sha256=None,
                       started_monotonic_s=started, finish_reason=None, reasoning_ttft_s=None, reasoning_last_s=None)
            turns.append(row)
            index = len(turns)
            try:
                raw = self.rfile.read(int(self.headers['Content-Length']))
                (out / f'{index:02}.request').write_bytes(raw)
                row['body_sha256'] = clients.digest(raw)
                body = json.loads(raw)
                messages = body['messages']
                row['input_sha256'] = clients.digest(replay._encode({k:v for k,v in body.items() if k != 'model'}))
                row['post_tool'] = messages[-1]['role'] == 'tool'
                if index == 1 and (messages[-1]['role'] != 'user' or task_marker and not any(
                        task_marker in piece for m in messages if m['role'] == 'user'
                        for piece in text_parts(m['content']))):
                    row['invalid'] = 'first request missing user task'
                if history and not any(history.strip() in content for m in messages if m['role'] == 'user'
                                       for content in text_parts(m['content'])):
                    row['unsupported'] = 'client did not retain full history'
                if index == 1 and expected and expected != row['body_sha256']:
                    row['invalid'] = 'first request differs from registration'
                if task_marker and (body.get('stream_options') or {}).get('include_usage') is not True:
                    row['invalid'] = 'expected stream_options.include_usage'
                elif task_marker and (type(body.get('temperature')) not in (int, float)
                                      or body['temperature'] != 0
                                      or (body.get('chat_template_kwargs') or {}).get('enable_thinking') is not False
                                      or body.get('reasoning_effort') not in (None, 'off', 'none')):
                    row['invalid'] = 'unexpected sampling or thinking settings'
                limits = [k for k in ('max_tokens', 'max_completion_tokens') if k in body]
                if task_marker and any(type(body[k]) is not int or body[k] < 1 for k in limits):
                    row['invalid'] = 'invalid generation limit'
                    return self.send_error(400, 'input rejected')
                prior = turns[:index-1]
                if task_marker and any(t['completion_tokens'] is None for t in prior):
                    row['unsupported'] = 'cannot bound generation without prior usage'
                remaining = 8192 - sum(t['completion_tokens'] or 0 for t in prior)
                if (sum(len(m.get('tool_calls') or []) for m in messages) > 24 or index > 16
                    or max(body.get(k, 0) for k in ('max_tokens', 'max_completion_tokens')) > 4096
                    or remaining <= 0):
                    row.update(limit=True, completion_tokens=0, prompt_tokens=0, cached_tokens=0)
                    return self.send_error(400, 'agent limit exceeded')
                if (row.get('unsupported') or row.get('invalid') or self.path != '/v1/chat/completions'
                    or body['model'] != clients.MODEL or not body.get('stream') or not body.get('tools')
                    or monotonic() >= deadline):
                    return self.send_error(400, 'input rejected')
                if upstream is None:
                    lines = mock_lines() if mock_reply is None else mock_reply(index)
                    status = 200
                else:
                    connection = http.client.HTTPConnection('127.0.0.1', upstream, timeout=deadline-monotonic())
                    headers = {k: self.headers[k] for k in ('Content-Type', 'X-Qwenstein-Session') if k in self.headers}
                    if task_marker and (not limits or any(body[k] > remaining for k in limits)):
                        for key in limits or ['max_tokens']:
                            body[key] = min(4096, remaining, body.get(key, 4096))
                        raw = replay._encode(body)
                        (out / f'{index:02}.forwarded').write_bytes(raw)
                    connection.request('POST', self.path, raw, headers)
                    lines = connection.getresponse()
                    status = lines.status
                row['status'] = status
                self.send_response(status)
                self.send_header('Content-Type', 'text/event-stream' if status == 200 else 'application/json')
                self.end_headers()

                def forward():
                    for line in lines:
                        self.wfile.write(line)
                        yield line

                with (out / f'{index:02}.response').open('wb') as wire:
                    replay._consume(replay._events(forward(), wire, deadline), row, body, [], start)
                    row['done'] = True
            except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                row['error'] = str(exc)
            finally:
                if connection:
                    connection.close()
                if row['elapsed_s'] is None:
                    row['elapsed_s'] = perf_counter()-start

    with ThreadingHTTPServer(('127.0.0.1', 0), Capture) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server.server_port, turns
        finally:
            server.shutdown()
            thread.join()


def text_parts(content):
    return [content] if isinstance(content, str) else [part.get('text', '') for part in content]


def audit(project, snapshot, checks, actions, task, original=None):
    names = editable(task)
    if ({f.name for f in project.iterdir()} != set(snapshot)
        or any(f.is_symlink() or not f.is_file() or
               (f.name not in names and f.read_bytes() != snapshot[f.name]) for f in project.iterdir())):
        return 'protected test or project changed'
    if len(actions) > 24:
        return 'tool limit exceeded'
    initial = clients.digest(bytes(1).join(snapshot[name] for name in names))
    final = clients.digest(bytes(1).join((project / name).read_bytes() for name in names))
    project = original or project
    read, modified = set(), set()
    failed = passed = False
    receipts = list(checks)
    for action in actions:
        name, args = action['name'], action['input'] or {}
        if not isinstance(args, dict) or any(
            args.get(k) is not None and not isinstance(args[k], str) for k in ('path', 'filePath', 'workdir', 'command')
        ):
            return 'invalid tool input'
        path = (project / (args.get('path') or args.get('filePath') or '')).resolve()
        success = action['status'] == 'completed'
        if name == 'read' and path.parent == project and path.name in (*names, 'README.txt', 'check.py'):
            if success:
                read.add(path.name)
        elif name in ('edit', 'write') and path.parent == project and path.name in names:
            if not success:
                continue
            if not (path.name in read and failed):
                return 'missing source read or failing test before edit'
            modified.add(path.name)
            passed = False
        elif name == 'shell' and receipts:
            row = receipts.pop(0)
            command = 'python -B check.py' + (' log' if row['log'] else '')
            if (args.get('command') != command or row['log'] and task != 'log'
                or args.get('workdir') and (project / args['workdir']).resolve() != project):
                return 'unexpected command'
            duration = None
            timing = action.get('timing') or {}
            if 'start' in timing and 'end' in timing:
                duration = timing['end'] - timing['start']
            if row['elapsed_s'] > 15 or duration is not None and duration > 15000:
                return 'command timeout'
            failed |= not row['passed'] and row['sha256'] == initial and row['log'] == (task == 'log')
            passed = success and modified == set(names) and row['passed'] and row['sha256'] == final and not row['log']
        else:
            return 'unexpected tool or missing check receipt'
    if not passed or receipts or initial == final:
        return 'missing verified edit and passing test'


def preflight(client, task, out, workspace, deadline, capacity, history=None, *, opencode=None):
    return _episode(client, task, None, out, workspace, deadline, capacity, history, None, opencode)


def run(client, task, port, out, workspace, deadline, capacity, history=None, expected_sha256=None, *, opencode=None):
    if not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError('a real loopback port is required')
    return _episode(client, task, port, out, workspace, deadline, capacity, history, expected_sha256, opencode)


def _episode(client, task, port, out, workspace, deadline, capacity, history, expected, opencode):
    result = dict(mock=port is None, turns=[])

    def finish(status, reason):
        result.update(status=status, reason=reason)
        return result

    if monotonic() >= deadline:
        return finish('FAIL', 'deadline exceeded')
    if client != 'opencode' or task not in ('repair', 'repo', 'log', 'multi'):
        return finish('UNSUPPORTED', 'unknown client or task')
    if (task == 'repo') != bool(history):
        return finish('INVALID', 'only repo requires history')
    if not opencode or not Path(opencode).is_file():
        return finish('UNSUPPORTED', 'OpenCode missing')
    executable = Path(opencode).absolute()
    out = out.resolve()
    if (out / 'client.jsonl').exists() or (out / '01.request').exists():
        return finish('INVALID', 'attempt already exists')
    scratch = workspace.resolve() / client
    if out.is_relative_to(scratch) or (out / 'scratch').exists() or scratch.exists():
        return finish('INVALID', 'scratch path unavailable')
    scratch.mkdir(parents=True)
    project = scratch / 'project'
    try:
        project.mkdir()
        files, _, hidden = fixture(task, capacity)
        for name, contents in files.items():
            (project / name).write_bytes(contents.encode())
        marker = 'Fix blocks in solution.py.'
        with recorder(out, port, deadline, history, expected, marker) as (proxy, turns):
            result['turns'] = turns
            flags, env = clients.configure(scratch, project, proxy, capacity)
            snapshot = {path.name: path.read_bytes() for path in project.iterdir()}
            result['fixture_sha256'] = {name: clients.digest(data) for name, data in snapshot.items()}
            targets = ' and '.join(editable(task))
            prompt = (marker + f' Read {targets} and README.txt with file tools, run exactly '
                      + ('`python -B check.py log` and inspect the final failure' if task == 'log'
                         else '`python -B check.py` to reproduce')
                      + f' BEFORE editing. Edit only {targets} then run exactly `python -B check.py` until it passes. '
                      'Commands run in the project directory. No prefixes or other commands. '
                      'Keep a single Python function with comparisons, +/- , // and min/max only.')
            if task == 'multi':
                prompt = prompt.replace('single Python function', 'single Python function per file')
            if task == 'repo':
                prompt += (' The archive above is inline. Its labels are not files. '
                           'Only read solution.py and README.txt. Do not search for other files.')
            if executable.resolve() == Path(__file__).resolve().parent / 'wsl/bridge.py':
                command = [sys.executable, '-I', '-B', str(executable), *flags, '--', prompt]
            else:
                command = [str(executable), *flags, '--', prompt]
            result['command'] = command
            started = monotonic()
            # A redirected file avoids a synchronous Windows pipe write blocking past deadline.
            stdin = scratch / 'stdin.txt'
            stdin.write_bytes((history or '').encode())
            with (stdin.open('rb') as source, (out / 'client.jsonl').open('xb') as stdout,
                  (out / 'client.stderr').open('xb') as stderr):
                child = subprocess.Popen(command, cwd=project, env=env, stdin=source,
                                         stdout=stdout, stderr=stderr, start_new_session=os.name != 'nt')
                try:
                    child.wait(timeout=max(0, deadline-monotonic()-(3 if port else 0)))
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    try:
                        if os.name == 'nt':
                            subprocess.run(['taskkill', '/pid', str(child.pid), '/T', '/F'],
                                           capture_output=True, timeout=5, check=True)
                        else:
                            os.killpg(child.pid, signal.SIGKILL)
                    except (OSError, subprocess.SubprocessError):
                        result['cleanup_error'] = True
                    try:
                        if child.poll() is None:
                            child.kill()
                        child.wait(timeout=5)
                    except (OSError, subprocess.SubprocessError):
                        result['cleanup_error'] = True
                    if isinstance(error, KeyboardInterrupt):
                        raise
                    return finish('FAIL', 'client deadline exceeded')
                finally:
                    result.update(exit=child.returncode, client_elapsed_s=monotonic()-started)
                    try:
                        result['events'] = clients.summarize_cli(out / 'client.jsonl')
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        # A killed client may have left an incomplete JSON line.
                        result['invalid_events'] = True
        for row in turns:
            if row.get('unsupported'):
                return finish('UNSUPPORTED', row['unsupported'])
            if row.get('invalid'):
                return finish('INVALID', row['invalid'])
            if row.get('limit') or row['finish_reason'] == 'length':
                return finish('FAIL', 'agent limit exceeded')
        if not turns or child.returncode:
            return finish('FAIL', 'client error or no request')
        if any(t.get('status') != 200 or t.get('error') or not t.get('done')
               or t.get('finish_reason') not in ('stop', 'tool_calls') for t in turns):
            return finish('FAIL', 'incomplete or rejected response')
        if port is None:
            if len(turns) != 1:
                return finish('INVALID', 'unexpected preflight request count')
            return finish('PASS', 'mock transport only')
        if not any(t['post_tool'] for t in turns):
            return finish('FAIL', 'no tool result returned to model')
        if (any((t['completion_tokens'] or 0) > 4096 for t in turns)
            or sum(t['completion_tokens'] or 0 for t in turns) > 8192):
            return finish('FAIL', 'completion limit exceeded')
        if result.get('invalid_events'):
            return finish('INVALID', 'invalid client events')
        events = result['events']
        calls = [call['function']['name'] for t in turns for call in t['tool_calls']]
        if sorted(calls) != sorted(a['name'] for a in events['actions']):
            return finish('FAIL', 'model calls and client actions differ')
        if events['compaction_events']:
            return finish('INVALID', 'client compacted history')
        checks = clients.jsonlines(scratch / 'checks.jsonl')
        result['agent_checks'] = checks
        issue = audit(project, snapshot, checks, events['actions'], task)
        if issue:
            return finish('FAIL', issue)
        for name in editable(task):
            source = (project / name).read_text(encoding='utf-8')
            diff = unified_diff(files[name].splitlines(True), source.splitlines(True), 'before', 'after')
            (out / Path(name).with_suffix('.diff')).write_text(''.join(diff), encoding='utf-8')
        result['files_sha256'] = {name: clients.digest((project / name).read_bytes()) for name in editable(task)}
        start = monotonic()
        with (out / 'external.log').open('xb') as log:
            proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', hidden], cwd=project,
                                  env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=max(0, min(15, deadline-start)))
        result.update(external_test_exit=proc.returncode, external_elapsed_s=monotonic()-start)
        if monotonic() > deadline:
            return finish('FAIL', 'deadline exceeded')
        marker = (out / 'external.log').read_bytes().splitlines()[-1:]
        if proc.returncode == 1 and marker == [b'FAIL']:
            return finish('FAIL', 'incorrect solution')
        if proc.returncode or marker != [b'PASS']:
            return finish('FAIL', 'external test failed or timed out')
        return finish('PASS', 'verified repair')
    except KeyboardInterrupt:
        result['interrupted'] = True
        return finish('FAIL', 'interrupted')
    except subprocess.TimeoutExpired:
        result['timeout'] = True
        return finish('FAIL', 'deadline exceeded')
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        return finish('FAIL', str(exc))
    finally:
        try:
            scratch.rename(out / 'scratch')
        except OSError:
            result['cleanup_error'] = True
