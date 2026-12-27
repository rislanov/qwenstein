import { render } from './terminal.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'
import { snapshot } from './mock.mjs'
import { spawn } from 'node:child_process'
import { once } from 'node:events'

test('prefill appends 4096 tokens before the first committed token', () => {
  const start = snapshot(0), last = snapshot(29), first = snapshot(30)
  assert.equal(start.done, 0)
  assert.equal(last.phase, 'prefill')
  assert.equal(last.output, 0)
  assert.equal(last.move, null)
  assert.ok(last.done < first.prompt)
  assert.equal(first.done, 4096)
  assert.equal(first.output, 1)
  assert.equal(first.ttft, 6)
  assert.ok(start.kv < first.kv)
  assert.deepEqual(snapshot(0), start)
})

test('promotions publish at completion and keep the same slot budget', () => {
  for (let tick = 30; tick < 30 + 576 * 20; tick += 20) {
    const before = snapshot(tick), after = snapshot(tick + 16)
    const { index } = before.move
    assert.equal(before.cells[index] & 1, 0)
    assert.equal(snapshot(tick + 15).cells[index] & 1, 0)
    assert.equal(after.cells[index] & 1, 1)
    assert.equal(after.cells.filter(c => c & 1).length, 230)
    assert.equal(after.cells.length, 576)
  }
})

test('all views fit, reset colors and expose the simulation state', () => {
  for (const width of [40, 76, 80, 110, 180]) {
    for (const tick of [0, 29, 30, 90, 500000]) {
      for (const mode of [1, 2, 3, 4]) {
        const screen = render({ tick, mode, paused: true, detail: true }, width, 24)
        const colors = screen.match(/\x1b\[[\d;]*m/g) ?? []
        if (width >= 76) {
          assert.equal(colors.at(-1), '\x1b[0m')
          assert.match(screen, />_/)
        }
        const lines = screen.replace(/\x1b\[[\d;]*m/g, '').split('\n')
        if (width >= 76 && tick < 30) assert.match(screen, /Decode - t\/s.*Expert hit -/)
        assert.ok(lines.length <= 24)
        assert.match(lines[0], /SIM/)
        for (const line of lines) assert.ok(line.length < width, line)
      }
    }
  }
})

async function startWeb(t, ...args) {
  const child = spawn(process.execPath, ['dashboard.mjs', 'web', '0', ...args], {
    cwd: new URL('.', import.meta.url),
    env: { ...process.env, QWENSTEIN_LIVE_HZ: undefined,
      QWENSTEIN_ENGINE_TELEMETRY_PORT: undefined },
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  t.after(() => child.kill())
  const [line] = await once(child.stdout, 'data', { signal: AbortSignal.timeout(5000) })
  const base = line.toString().trim().split(' ').at(-1)
  assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/)
  return base
}

test('live dashboard defaults to one refresh per second', async t => {
  const base = await startWeb(t, '--live')
  const html = await (await fetch(base)).text()
  assert.match(html, /<body data-source="live" data-hz="1">/)
})

test('web entrypoint serves only dashboard assets on loopback', async (t) => {
  const base = await startWeb(t)
  for (const path of ['/', '/?demo=1', '/mock.mjs?v=1', '/mock.mjs', '/web.mjs', '/style.css']) {
    const res = await fetch(base + path)
    assert.equal(res.status, 200)
    assert.ok((await res.text()).length > 0)
  }
  const html = await (await fetch(base)).text()
  assert.match(html, /rel="icon" href="favicon.png" type="image\/png"/)
  assert.match(html, /<img src="favicon.png"/)
  const icon = await fetch(base + '/favicon.png')
  assert.equal(icon.status, 200)
  assert.match(icon.headers.get('content-type'), /^image\/png\b/)
  assert.deepEqual([...new Uint8Array(await icon.arrayBuffer(), 0, 8)], [137, 80, 78, 71, 13, 10, 26, 10])
  assert.equal((await fetch(base + '/README.md')).status, 404)
  const busy = spawn(process.execPath, ['dashboard.mjs', 'web', new URL(base).port], {
    cwd: new URL('.', import.meta.url),
    timeout: 5000,
  })
  let message = ''
  busy.stderr.on('data', chunk => { message += chunk })
  const [code] = await once(busy, 'close')
  assert.equal(code, 1)
  assert.match(message, /Cannot start Qwenstein Live: .*EADDRINUSE/)
})

test('live dashboard rejects invalid refresh rates and telemetry ports before polling', async () => {
  for (const [key, value, mode = 'cli'] of [
    ['QWENSTEIN_LIVE_HZ', '0'], ['QWENSTEIN_LIVE_HZ', '3'],
    ['QWENSTEIN_ENGINE_TELEMETRY_PORT', '0'], ['QWENSTEIN_ENGINE_TELEMETRY_PORT', '65536'],
    ['QWENSTEIN_ENGINE_TELEMETRY_PORT', '8788/private'], ['QWENSTEIN_ENGINE_TELEMETRY_PORT', '', 'web'],
  ]) {
    const child = spawn(process.execPath, ['dashboard.mjs', mode, '--live'], {
      cwd: new URL('.', import.meta.url), timeout: 5000,
      env: { ...process.env, QWENSTEIN_LIVE_HZ: '1', QWENSTEIN_ENGINE_TELEMETRY_PORT: '8788', [key]: value },
    })
    let message = ''
    child.stderr.on('data', chunk => { message += chunk })
    const [code] = await once(child, 'close')
    assert.equal(code, 1)
    assert.match(message, new RegExp('Error: .*' + key))
  }
})
