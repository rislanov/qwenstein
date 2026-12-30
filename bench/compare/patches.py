"""OpenCode patch trials. Review manifest.json, attempts.jsonl and summary.md before sharing."""
import argparse
import http.client
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Timer
from time import monotonic, perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clients
import patch_evidence as evidence
import engines
import live
import replay

ARMS = ('qwenstein', 'llama.cpp')
SOURCES = ('patches.py', 'clients.py', 'live.py', 'engines.py', 'replay.py')
LIMITS = dict(thinking=False, temperature=0, requests=16, tools=24, max_output=4096, total_output=8192)
CASES = (('repair', 131072, 180), ('log', 131072, 180), ('multi', 131072, 240),
         ('repo', 131072, 480), ('repo', 262144, 720))
OUTCOMES = ('solved', 'failed', 'timed_out', 'interrupted', 'unscored')


def history(capacity):
    archive = ''.join(f'change {n:05}: build completed, package queue drained.\n'
                      for n in range(capacity // 24))
    return live.inject_rules(archive, capacity)


def schedule(repeats, arms):
    jobs = []
    for rep in range(repeats):
        for task, capacity, budget in CASES:
            for arm in (arms[::-1] if rep % 2 else arms):
                jobs.append(dict(id=len(jobs)+1, engine=arm, task=task, capacity=capacity, timeout_s=budget))
    return jobs


def fingerprint(data):
    return clients.digest(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def registration(config):
    repeats = config['repeats']
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError('expected 1 to 100 repetitions')
    shards = [Path(p) for p in config['gguf']]
    if len(shards) != 2 or any(not p.is_absolute() for p in shards):
        raise ValueError('provide absolute paths to both GGUF shards')
    hashes, libraries = {}, {}
    for arm in ARMS:
        argv = config[arm]
        if (not isinstance(argv, list) or not all(isinstance(a, str) for a in argv) or
                not {'{port}', '{capacity}', '{first}'} <= set(argv) or not Path(argv[0]).is_absolute()):
            raise ValueError('expected absolute binary and port, capacity and first shard placeholders')
        exe = Path(argv[0])
        hashes[arm] = engines.digest(exe)
        libraries[arm] = sorted(engines.digest(p) for p in exe.parent.glob('*.dll'))
    binary = Path(config['opencode'])
    if not binary.is_absolute():
        raise ValueError('provide an absolute OpenCode path')
    source = {f: engines.digest(Path(__file__).with_name(f)) for f in SOURCES}
    source['profile'] = engines.digest(engines.ROOT / 'profiles/default.qprof')
    isolated = binary.resolve() == evidence.LAUNCHER
    extra = dict(isolation=evidence.isolation()) if isolated else {}
    return dict(schema=2 if isolated else 1, **extra, mode='live', source=source, repeats=repeats, config_sha256=fingerprint(config),
                opencode_sha256=engines.digest(binary), executable_sha256=hashes, dll_sha256=libraries,
                gguf_sha256=[engines.digest(p) for p in shards], **LIMITS,
                jobs=schedule(repeats, ARMS))


CAUSES = {'solved': ('verified',), 'failed': ('grading', 'workflow'), 'timed_out': ('timeout',),
          'interrupted': ('interrupt', 'permission', 'budget'),
          'unscored': ('client', 'transport', 'startup', 'usage', 'unknown')}


def measure(result, elapsed):
    # Keep reasons, CLI output, request bodies and the agent's files private.
    turns = result.get('turns', [])

    def total(key):
        counts = [t.get(key) for t in turns]
        return sum(counts) if counts and None not in counts else None

    generated = total('completion_tokens')
    actions = result.get('events', {}).get('actions')
    reason = result.get('reason', '')
    # The WSL relay returns the event stream only after the client exits.
    if not actions and (result.get('exit') or result.get('interrupted')
                        or reason == 'client deadline exceeded' or result.get('timeout')):
        actions = None
    outcome, cause = 'unscored', 'unknown'
    if result.get('mock'):
        cause = 'synthetic'
    elif result.get('timeout') or reason in ('deadline exceeded', 'client deadline exceeded', 'command timeout'):
        outcome, cause = 'timed_out', 'timeout'
    elif result.get('interrupted'):
        outcome, cause = 'interrupted', 'interrupt'
    elif reason in ('agent limit exceeded', 'tool limit exceeded', 'completion limit exceeded'):
        outcome, cause = 'interrupted', 'budget'
    elif any(t.get('error') or t.get('invalid') or t.get('unsupported') for t in turns):
        cause = 'transport'
    elif result.get('status') == 'PASS' and result.get('external_test_exit') == 0:
        if (generated and all(t['completion_tokens'] > 0 for t in turns)
                and any(t.get('post_tool') for t in turns[1:])):
            outcome, cause = 'solved', 'verified'
        else:
            cause = 'usage'
    elif reason == 'incorrect solution':
        outcome, cause = 'failed', 'grading'
    elif any(a.get('denied') for a in actions or []):
        outcome, cause = 'interrupted', 'permission'
    elif reason in ('missing verified edit and passing test', 'missing source read or failing test before edit',
                    'protected test or project changed', 'no tool result returned to model', 'unexpected command'):
        outcome, cause = 'failed', 'workflow'
    elif result.get('startup'):
        cause = 'startup'
    elif reason:
        cause = 'client'
    peak = max((t['prompt_tokens'] for t in turns), default=None) if total('prompt_tokens') is not None else None
    prompt, cached = total('prompt_tokens'), total('cached_tokens')
    uncached = prompt - cached if None not in (prompt, cached) and cached <= prompt else None
    return dict(outcome=outcome, cause=cause, max_prompt_tokens=peak, elapsed_s=elapsed, requests=len(turns), generated_tokens=generated,
                replayed_tokens=total('replayed_tokens'), prompt_tokens=prompt, cached_tokens=cached,
                uncached_tokens=uncached,
                tool_errors=None if actions is None else sum(a['status'] == 'error' for a in actions),
                post_tool_ttft_s=[t.get('ttft_s') for t in turns if t.get('post_tool')])


def summary(rows):
    counts = {state: sum(r['outcome'] == state for r in rows) for state in OUTCOMES}
    elapsed = sum(r['elapsed_s'] for r in rows)
    solved = counts['solved']
    return dict(**counts, attempts=len(rows), elapsed_s=elapsed, solve_rate=solved / len(rows) if rows else None,
                patches_per_hour=3600 * solved / elapsed if elapsed else None,
                seconds_per_patch=elapsed / solved if solved else None)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def emit(stream, manifest, job, metrics):
    row = dict(manifest_sha256=fingerprint(manifest), **job, **metrics)
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def validate_live(manifest):
    def digest(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)

    def digest_map(key, names):
        values = manifest.get(key)
        return isinstance(values, dict) and set(values) == set(names) and all(map(digest, values.values()))

    shards = manifest.get('gguf_sha256')
    libs = manifest.get('dll_sha256')
    if (not digest(manifest.get('config_sha256')) or not digest(manifest.get('opencode_sha256'))
            or not digest_map('source', (*SOURCES, 'profile')) or not digest_map('executable_sha256', ARMS)
            or not isinstance(shards, list) or len(shards) != 2 or not all(map(digest, shards))
            or not isinstance(libs, dict) or set(libs) != set(ARMS)
            or not all(isinstance(h, list) and all(map(digest, h)) for h in libs.values())
            or not LIMITS.items() <= manifest.items()):
        raise ValueError('invalid live registration')


def report(out):
    manifest = read(out / 'manifest.json')
    arms = ARMS if manifest['mode'] == 'live' else ('synthetic',)
    if manifest['mode'] == 'live':
        validate_live(manifest)
    jobs = manifest['jobs']
    if (manifest['mode'] not in ('synthetic', 'live') or manifest['schema'] not in (1, 2) or
            type(manifest['repeats']) is not int or not 1 <= manifest['repeats'] <= 100 or
            jobs != schedule(manifest['repeats'], arms)):
        raise ValueError('invalid registration')
    rows = [json.loads(line) for line in (out / 'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    digest = fingerprint(manifest)
    fields = set(measure({}, 0)) | set(jobs[0]) | {'manifest_sha256'}
    if manifest['schema'] == 2:
        if (manifest['mode'] != 'live' or manifest.get('isolation') != evidence.isolation()
                or manifest['opencode_sha256'] != manifest['isolation']['sources']['wsl/bridge.py']):
            raise ValueError('unknown isolation setup')
        fields.update(('files_sha256', 'patch_sha256', 'usage'))
    for i, row in enumerate(rows):
        if (i >= len(jobs) or set(row) != fields or row['manifest_sha256'] != digest or
                not jobs[i].items() <= row.items() or row['outcome'] not in OUTCOMES or
                row['cause'] not in (CAUSES[row['outcome']] if manifest['mode'] == 'live' else ('synthetic',)) or
                type(row['elapsed_s']) not in (int, float) or
                not math.isfinite(row['elapsed_s']) or row['elapsed_s'] <= 0):
            raise ValueError('invalid attempt or out of order')
        for key in ('requests', 'max_prompt_tokens', 'tool_errors', 'generated_tokens', 'replayed_tokens',
                    'prompt_tokens', 'cached_tokens', 'uncached_tokens'):
            val = row[key]
            if val is not None and (type(val) is not int or val < 0):
                raise ValueError('invalid counter')
        if manifest['schema'] == 2:
            evidence.validate(row)
        times = row['post_tool_ttft_s']
        if not isinstance(times, list) or any(t is not None and (
                type(t) not in (int, float) or not math.isfinite(t) or t < 0) for t in times):
            raise ValueError('invalid timing')
        if manifest['mode'] == 'live' and row['outcome'] == 'solved':
            count, generated = row['requests'], row['generated_tokens']
            if (not count or not 2 <= count <= manifest['requests'] or not generated
                    or not count <= generated <= min(manifest['total_output'], count * manifest['max_output'])
                    or not 0 < len(times) < count or None in times
                    or row['tool_errors'] is None or row['tool_errors'] > manifest['tools']):
                raise ValueError('invalid solved attempt')
    lines = [f"# OpenCode patch trials ({manifest['mode']})", '', f'Attempts recorded: {len(rows)}/{len(jobs)}', '']
    if len(rows) != len(jobs):
        lines.append('Incomplete series. No aggregate rates.\n')
    else:
        for arm in arms:
            lines.extend([f'## {arm}', '', '| Metric | Value |', '|---|---:|'])
            selected = [r for r in rows if r['engine'] == arm]
            metrics = summary(selected)
            if manifest['schema'] == 2:
                metrics.update(evidence.totals(selected))
            for key, value in metrics.items():
                lines.append(f"| {key} | {value if value is not None else 'undefined'} |")
            lines.append('')
    columns = ['id', 'engine', 'task', 'capacity', 'outcome', 'cause', 'max_prompt_tokens', 'elapsed_s', 'generated_tokens',
               'prompt_tokens', 'cached_tokens', 'uncached_tokens', 'replayed_tokens', 'tool_errors', 'post_tool_ttft_s']
    lines.extend(['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)])
    for row in rows:
        lines.append('| ' + ' | '.join('n/a' if row[k] is None else str(row[k]) for k in columns) + ' |')
    return '\n'.join(lines) + '\n'


def demo(out):
    """Exercise both oracles without an agent. All timings are synthetic."""
    out.mkdir(parents=True)
    manifest = dict(schema=1, mode='synthetic', repeats=2, jobs=schedule(2, ('synthetic',)))
    clients.dump(out / 'manifest.json', manifest)
    with (out / 'attempts.jsonl').open('x', encoding='utf-8') as stream:
        for job in manifest['jobs']:
            files, solution, hidden = live.fixture(job['task'], job['capacity'])
            passing = job['id'] <= len(CASES)
            if passing:
                files.update(solution if isinstance(solution, dict) else {'solution.py': solution})
            with tempfile.TemporaryDirectory() as root:
                folder = Path(root) / 'project'
                folder.mkdir()
                for name, contents in files.items():
                    (folder / name).write_bytes(contents.encode())
                for args in (['check.py'], ['-c', hidden]):
                    proc = subprocess.run([sys.executable, '-I', '-S', '-B', *args], cwd=folder,
                                          capture_output=True, timeout=15)
                    if (proc.returncode != int(not passing) or
                            proc.stdout.splitlines()[-1:] != ([b'PASS'] if passing else [b'FAIL'])):
                        raise ValueError('oracle control failed')
            emit(stream, manifest, job, measure(dict(mock=True), 1) | dict(outcome='solved' if passing else 'failed'))


def attempt(config, manifest, job, folder):
    arm = job['engine']
    capacity = job['capacity']
    first, second = config['gguf']
    argv = engines.expand(config[arm], first=first, second=second)
    server = dict(argv=argv, sha256=manifest['executable_sha256'][arm])
    if arm == 'qwenstein':
        server['cwd'] = str(engines.ROOT)
    archive = history(capacity) if job['task'] == 'repo' else None
    start = perf_counter()
    result = None
    stop = False
    try:
        with engines.server(server, capacity, folder, timeout_s=300, disk_off=True) as port:
            result = live.run('opencode', job['task'], port, folder, folder / 'work',
                              monotonic() + job['timeout_s'], capacity, archive, opencode=config['opencode'])
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        (folder / 'error.txt').write_text(str(exc), encoding='utf-8')
        if result is not None:
            stop = True  # Teardown failed. Preserve grading and do not launch another engine.
        else:
            result = dict(startup=True, timeout=isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)))
    except KeyboardInterrupt:
        result = result or dict(interrupted=True)
        stop = True
    elapsed = perf_counter() - start
    clients.dump(folder / 'result.json', result)
    metrics = measure(result, elapsed)
    if manifest['schema'] == 2:
        proof = evidence.usage(arm, result.get('turns'), folder / 'server.log')
        metrics.update(usage=proof, replayed_tokens=None, **evidence.binding(result.get('files_sha256')))
        if proof is not None:
            metrics['replayed_tokens'] = 0
    return metrics, stop or result.get('interrupted') or result.get('cleanup_error')


def run(config, out):
    manifest = read(out / 'manifest.json')
    if registration(config) != manifest:
        raise ValueError('registration changed')
    private = out / 'private'
    private.mkdir()
    with (out / 'attempts.jsonl').open('x', encoding='utf-8') as stream:
        for job in manifest['jobs']:
            folder = private / str(job['id'])
            folder.mkdir()
            metrics, stop = attempt(config, manifest, job, folder)
            emit(stream, manifest, job, metrics)
            if stop:
                return False
    return True


def cancel_retry(port, capacity, out):
    # Separate transport diagnostic. Never a scored OpenCode attempt.
    deadline = monotonic() + 900
    content = history(capacity) + 'List the last 100 change IDs in descending order, one per line.'
    body = dict(messages=[dict(role='user', content=content)], stream=True, max_tokens=512,
                temperature=0, chat_template_kwargs=dict(enable_thinking=False),
                stream_options=dict(include_usage=True), model=clients.MODEL)
    raw = replay._encode(body)
    session = 'cancel-retry'
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=replay._remaining(deadline))
    try:
        conn.connect()
        timer = Timer(replay._remaining(deadline), replay._abort, (conn.sock,))
        timer.start()
        try:
            conn.request('POST', replay.CHAT, raw, {'Content-Type': 'application/json',
                         'Accept': 'text/event-stream', 'X-Qwenstein-Session': session})
            with conn.getresponse() as reply:
                if reply.status != 200 or reply.headers.get_content_type() != 'text/event-stream':
                    raise ValueError('missing SSE response')
                for event in replay._events(reply, None, deadline):
                    choice = (event.get('choices') or [{}])[0]
                    if event.get('error') or choice.get('finish_reason'):
                        raise ValueError('response ended before cancellation')
                    if choice.get('delta', {}).get('content'):
                        break
                else:
                    raise ValueError('no visible token before cancellation')
        finally:
            timer.cancel()
    finally:
        conn.close()
    result = replay.run(port, [dict(body=body, session=session)], out, deadline)
    clients.dump(out / 'retry.json', result)
    if result['status'] != 'PASS' or result['turns'][0]['body_sha256'] != clients.digest(raw):
        raise ValueError('retry failed or request changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run', 'report', 'demo', 'cancel', 'preflight', 'export', 'regrade'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--port', type=int)
    parser.add_argument('--capacity', type=int, choices=(131072, 262144), default=131072)
    args = parser.parse_args()
    if args.mode not in ('report', 'regrade') and args.out.resolve().is_relative_to(engines.ROOT):
        parser.error('choose a fresh output directory outside the checkout')
    if args.mode in ('export', 'regrade'):
        report(args.out)
        if read(args.out / 'manifest.json')['schema'] != 2:
            parser.error('requires an isolated series with file digests')
        if args.mode == 'export':
            evidence.export(args.out)
        print('Grades reproduced:', evidence.regrade(args.out))
        return
    if args.mode == 'cancel':
        if not args.port or not 0 < args.port <= 65535:
            parser.error('provide the local server --port')
        args.out.mkdir(parents=True)
        cancel_retry(args.port, args.capacity, args.out)
        return
    if args.mode in ('register', 'run', 'preflight') and args.config is None:
        parser.error('--config required')
    if args.mode == 'preflight':
        args.out.mkdir(parents=True)
        result = live.preflight('opencode', 'multi', args.out, args.out / 'work', monotonic()+60,
                                131072, opencode=read(args.config)['opencode'])
        clients.dump(args.out / 'result.json', result)
        if result['status'] != 'PASS' or result.get('cleanup_error'):
            parser.error('OpenCode preflight failed. Inspect the private output directory.')
        return
    if args.mode == 'register':
        manifest = registration(read(args.config))
        args.out.mkdir(parents=True)
        clients.dump(args.out / 'manifest.json', manifest)
        return
    completed = True
    if args.mode == 'demo':
        demo(args.out)
    elif args.mode == 'run':
        completed = run(read(args.config), args.out)
    (args.out / 'summary.md').write_text(report(args.out), encoding='utf-8', newline='\n')
    if completed and args.mode == 'run' and read(args.out / 'manifest.json')['schema'] == 2:
        evidence.export(args.out)
    if not completed:
        raise SystemExit('Run stopped after interruption or cleanup failure. Inspect the private output directory.')


if __name__ == '__main__':
    main()
