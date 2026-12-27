import { readTerminalFrame } from '../../tests/live/terminal_frame.mjs'
import { render } from './terminal.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'
import { isThroughputSample, normalize, poll, migrationPlayer } from './source.mjs'

const sample = {
  version: 1, phase: 'decode', request: 7, capacity: 131072,
  prefix: 512, prompt: 256, done: 256, output: 21,
  prefill_s: 0.5, first_token_s: 0.55, steps: 20, decode_s: 1,
  hit: 87.5, recent: null, swaps: 8, rows: [2 ** 47 + 1, ...Array(11).fill(0)],
  arena: 2 ** 33, kv: 2 ** 30, experts: 0, free: 0, ramCache: 0, diskCache: 0, gguf: 0,
}

test('receipt converts bytes, rates and all 48 bits of a row', () => {
  const s = normalize(sample, 1)
  assert.equal(s.tps, 20)
  assert.equal(s.prefill, 512)
  assert.equal(s.ttft, .55)
  assert.equal(s.arena, 8)
  assert.equal(s.cells.length, 576)
  assert.deepEqual([...s.cells.keys()].filter(i => s.cells[i]), [0, 47])
  assert.equal(s.hit, 87.5)
})

test('missing data stays unavailable, invalid responses do not become demo data', () => {
  const s = normalize({ ...sample, phase: 'prefill', done: 0, steps: 0, prefill_s: 0,
    decode_s: 0, first_token_s: null, hit: null, output: 0 }, 1)
  for (const key of ['tps', 'prefill', 'ttft', 'hit']) assert.equal(s[key], null)
  for (const change of [{ content: 'unexpected' }, { phase: 'fake' }, { rows: [] }, { version: 2 }, { output: -1 }])
    assert.throws(() => normalize({ ...sample, ...change }, 0))
})

test('every live mode stays separate from simulation and clears when offline', () => {
  for (const mode of [1, 2, 3, 4]) {
    const state = { live: true, mode, detail: true, history: [], sample: normalize(sample, 1) }
    const text = render(state, 76, 24).replace(/\x1b\[[\d;]*m/g, '')
    assert.match(text, /LIVE/)
    assert.match(text, /20.0/)
    assert.doesNotMatch(text, /SIM|683|4096|PCIe|replay/)
    assert.ok(text.split('\n').every(line => line.length <= 75))
    const offline = render({ ...state, sample: null }, 76, 24)
    assert.match(offline, /Offline/)
    assert.doesNotMatch(offline, /20\.0|SIM/)
  }
})

test('adaptive demand and residency are independent bits', () => {
  const s = normalize({ ...sample, recent: [3, ...Array(11).fill(0)] }, 0)
  assert.deepEqual([...s.cells.slice(0, 3)], [3, 2, 0])
})

test('a completed short turn contributes one point to throughput history', () => {
  const idle = { ...sample, request: 0, phase: 'idle' }
  const complete = { ...sample, phase: 'complete' }
  assert.equal(isThroughputSample(complete, idle), true)
  assert.equal(isThroughputSample(complete, complete), false)
  assert.equal(isThroughputSample({ ...complete, request: 8 }, complete), true)
  assert.equal(isThroughputSample({ ...complete, phase: 'failed' }, sample), false)
})

test('poll connects, clears on error and recovers with fixture responses only', async t => {
  const frames = []
  t.mock.method(globalThis, 'fetch', async () => {
    if (frames.length === 1) throw Error('offline')
    return Response.json(sample)
  })
  await new Promise(resolve => {
    const stop = poll('fixture:', s => {
      frames.push(s?.tps ?? null)
      if (frames.length === 3) {
        stop()
        resolve()
      }
    })
  })
  assert.deepEqual(frames, [20, null, 20])
})

test('system readings preserve zero, directions and independent gaps', () => {
  const host = { cpu: 0, gpu: 99, rx: 3 * 2 ** 20, tx: 2 ** 20, read: 2 ** 21,
    write: null, drive: 'D', short: false }
  const s = normalize({ ...sample, host }, 0)
  assert.deepEqual(s.host, { ...host, rx: 3, tx: 1, read: 2 })
  assert.equal(normalize({ ...sample, host: { ...host, cpu: 101 } }, 0).host.cpu, null)
  assert.equal(normalize(sample, 1).host, null)
  assert.equal(normalize({ ...sample, host: null }, 1).host, null)
  assert.throws(() => normalize({ ...sample, host: { ...host, drive: 'D:/secret' } }, 1))
  assert.throws(() => normalize({ ...sample, host: { ...host, extra: true } }, 1))
  for (const mode of [1, 2, 3, 4]) {
    const state = { live: true, mode, detail: true, history: [s], sample: s }
    const text = render(state, 76, 24).replace(/\x1b\[[\d;]*m/g, '')
    assert.match(text, /CPU 0%.*GPU 99%/)
    assert.match(text, /PCIe.*3\.0.*1\.0/)
    assert.match(text, /D:.*2\.0.*-/)
    assert.ok(text.split('\n').length <= 24)
    assert.ok(text.split('\n').every(line => line.length <= 75))
  }
})

test('compact CPU labels keep Ryzen and Xeon model numbers at 76 columns', () => {
  for (const [cpuModel, id] of [
    ['AMD Ryzen 7 5700G with Radeon Graphics', '5700G'],
    ['AMD Ryzen 5 5600G with Radeon Graphics', '5600G'],
    ['Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz', 'E5-2680 v4'],
    ['Intel Xeon E5-2680 v4 @ 2.40GHz', 'E5-2680 v4'],
  ]) {
    const host = { cpuModel, cpu: 100, gpu: 100, rx: 0, tx: 0, read: 0, write: 0, drive: null, short: true }
    const s = normalize({ ...sample, host }, 0)
    for (const mode of [1, 2, 3, 4]) {
      const text = render({ live: true, mode, sample: s, history: [] }, 76, 24).replace(/\x1b\[[\d;]*m/g, '')
      assert.ok(text.includes(id), text)
      assert.match(text, /PCIe.*20 ms/)
      assert.ok(text.split('\n').every(line => line.length <= 75))
    }
  }
})

test('live device labels follow the current sample and clear on disconnect', async t => {
  const { dashboard } = await import('../../tests/live/web.mjs')
  const { field, advance } = await dashboard(t, 1)
  const host = { cpu: 0, gpu: 78, rx: 0, tx: null, read: null, write: null, drive: null, short: false }
  const show = models => advance({ ...sample, host: { ...host, ...models } }, true)
  const label = id => field(id + 'Label').textContent
  const apu = 'AMD Ryzen 7 5700G with Radeon Graphics'
  await show({ cpuModel: apu, short: true })
  assert.equal(label('cpu'), 'CPU · AMD Ryzen 7 5700G')
  assert.equal(field('cpuLabel').title, apu)
  assert.match(label('link'), /20 ms/)
  await show({ cpuModel: 'Example CPU', gpuModel: 'Selected GPU' })
  assert.equal(label('link'), 'PCIe')
  assert.equal(label('cpu'), 'CPU · Example CPU')
  assert.equal(label('gpu'), 'GPU · Selected GPU')
  assert.equal(field('gpuLive').textContent, '78')
  await advance(null, false)
  assert.equal(field('system').hidden, true)
  assert.equal(label('gpu'), 'GPU · device')
  assert.equal(field('cpuLabel').title, '')
  await show({ gpuModel: 'Another GPU' })
  assert.equal(label('cpu'), 'CPU · host')
  assert.equal(label('gpu'), 'GPU · Another GPU')
  await show({ cpuModel: 'New CPU' })
  assert.equal(label('gpu'), 'GPU · device')
  await show({})
  assert.equal(label('cpu'), 'CPU · host')
  const gpuModel = 'Model ' + 'X'.repeat(68) + ' RTX 4070 Ti SUPER'
  await show({ gpuModel })
  assert.equal(field('gpuLabel').title, gpuModel)
  const s = normalize({ ...sample, host: { ...host, cpuModel: 'CPU A', gpuModel } }, 0)
  for (const mode of [1, 2, 3, 4]) {
    const text = render({ live: true, mode, sample: s, history: [] }, 76, 24).replace(/\x1b\[[\d;]*m/g, '')
    assert.match(text, /CPU A/)
    assert.match(text, /Model X….*4070 Ti SUPER/)
    assert.ok(text.split('\n').length <= 24 && text.split('\n').every(l => l.length <= 75))
  }
  const devices = { cpuModel: 'AMD Ryzen 7 7800X3D 8-Core Processor', gpuModel: 'NVIDIA RTX 6000 Ada Generation' }
  await show(devices)
  assert.match(label('gpu'), /6000 Ada/)
  assert.equal(field('cpuLabel').title, devices.cpuModel)
  const state = normalize({ ...sample, host: { ...host, ...devices, cpu: 100, gpu: 100 } }, 0)
  const screen = render({ live: true, sample: state, mode: 1, history: [] }, 76, 24)
  assert.match(screen, /7800X3D.*6000 Ada/)
  for (const bad of [12, '', '\x1b[2J', 'line\nbreak', 'X'.repeat(97), 'D:/path']) {
    assert.throws(() => normalize({ ...sample, host: { ...host, gpuModel: bad } }, 0))
  }
})

test('migration replay follows publication, coalesces bursts and clears on rollback', () => {
  const play = migrationPlayer()
  const at = (tick, change = {}) => play(normalize({ ...sample, ...change }, tick))
  const queued = [12, 1, 0]
  const commit = { swaps: 9, promotion: queued, rows: [2, ...Array(11).fill(0)] }
  assert.equal(at(0).move, null)
  assert.equal(at(1, { queued }).move.status, 'QUEUED')
  assert.equal(at(2, commit).move.status, 'REPLAY')
  const next = { ...commit, swaps: 10, promotion: [39, 255, 2] }
  assert.equal(at(3, next).move.index, 1)
  assert.equal(at(6, next).move.status, 'RESIDENT')
  assert.equal(at(8, next).move.index, null)
  assert.equal(at(9).move, null)
  assert.equal(at(10, { ...commit, request: 8 }).move.status, 'REPLAY')
  assert.equal(play(null), null)
  assert.equal(at(11, commit).move, null)
  assert.throws(() => at(12, { queued: [40, 1, 2] }))
  assert.throws(() => at(13, { promotion: [0, 2, 2] }))
})

test('live transfers fit every compact view and never invent a percentage', () => {
  const s = normalize({ ...sample, queued: [39, 255, 254],
    host: { cpu: 100, gpu: 100, rx: 0, tx: 0, read: 0, write: 0, drive: 'C', short: false } }, 0)
  migrationPlayer()(s)
  for (const mode of [1, 2, 3, 4]) {
    const screen = render({ live: true, sample: s, mode, history: [], detail: true }, 76, 24)
      .replace(/\x1b\[[\d;]*m/g, '')
    assert.match(screen, /L39 E255.*QUEUED.*RAM.*VRAM/)
    assert.ok(screen.split('\n').length <= 24)
    assert.ok(screen.split('\n').every(line => line.length <= 75))
    assert.doesNotMatch(screen.split('\n').find(l => l.includes('QUEUED')), /%/)
  }
})

test('an off-map replay cannot assert residency after another swap', () => {
  const play = migrationPlayer()
  play(normalize(sample, 0))
  play(normalize({ ...sample, swaps: 9, promotion: [39, 255, 2] }, 1))
  const reversed = { ...sample, swaps: 10, promotion: [39, 2, 255] }
  assert.equal(play(normalize(reversed, 5)).move.status, 'PUBLISHED')
  assert.equal(play(normalize(reversed, 7)).move.expert, 2)
  assert.equal(play(normalize({ ...reversed, phase: 'failed' }, 8)).move, null)
})

test('a slow live view still lands a replay and shows the next round', () => {
  for (const hz of [1, 2]) {
    const play = migrationPlayer(hz)
    play(normalize(sample, 0))
    const first = { ...sample, swaps: 9, promotion: [39, 255, 2] }
    assert.equal(play(normalize(first, 1)).move.status, 'REPLAY')
    assert.equal(play(normalize(first, 1 + hz)).move.status, 'RESIDENT')
    const next = { ...sample, swaps: 10, promotion: [39, 3, 2] }
    assert.equal(play(normalize(next, 2 + hz)).move.expert, 3)
  }
})

test('live polling budgets one interval per refresh, including fetch time', async t => {
  let now = 0
  t.mock.method(performance, 'now', () => now)
  t.mock.method(globalThis, 'fetch', async () => {
    now += 10
    return Response.json(sample)
  })
  const timer = t.mock.method(globalThis, 'setTimeout', () => {})
  for (const hz of [1, 2, 5]) {
    let stop
    const frame = await new Promise(resolve => {
      stop = poll('fixture:', resolve, hz)
    })
    stop()
    assert.equal(frame.phase, 'decode')
    assert.equal(timer.mock.calls.at(-1).arguments[1], 1000 / hz - 10)
  }
})

test('web demo replays locally without reading telemetry', async t => {
  const { dashboard } = await import('../../tests/live/web.mjs')
  const { field, fetches } = await dashboard(t)
  assert.match(document.title, /Simulation/)
  assert.match(field('phase').textContent, /Decode/)
  field('hold').onclick()
  assert.match(field('hold').textContent, /Resume/)
  field('again').onclick()
  assert.match(field('phase').textContent, /Prefill/)
  assert.equal(fetches.length, 0)
})

test('both dashboards clear migrations after failure and reconnect without simulation', async t => {
  const { dashboard } = await import('../../tests/live/web.mjs')
  const { field, advance } = await dashboard(t, 2)
  const play = migrationPlayer(2)
  const queued = [12, 0, 1]
  const adaptive = { ...sample, recent: sample.rows, queued }
  const frames = [
    [adaptive, 'decode', 'QUEUED'],
    [{ ...adaptive, swaps: 9, promotion: queued }, 'decode', 'REPLAY'],
    [{ ...adaptive, phase: 'failed', swaps: 9, promotion: queued }, 'failed'],
    [{ ...sample, token_ids: [42] }, 'Offline'],
    [null, 'Offline'],
    [{ ...sample, request: 1, phase: 'prefill', done: 0, output: 0 }, 'Prefill'],
    [{ ...sample, request: 1, phase: 'complete' }, 'complete'],
  ]
  for (const [tick, [raw, phase, move]] of frames.entries()) {
    await advance(raw, phase !== 'Offline')
    const s = play(phase === 'Offline' ? null : normalize(raw, tick))
    const text = render({ live: true, mode: 2, history: [], sample: s }, 100, 30)
    assert.match(text, new RegExp(phase, 'i'))
    assert.doesNotMatch(text, /SIM/)
    assert.match(field('status').textContent, /^LIVE/)
    assert.match(field(s ? 'phase' : 'status').textContent, new RegExp(phase, 'i'))
    const label = field('copy').textContent
    for (const view of [label, text]) {
      if (move) assert.match(view, new RegExp(move))
      else assert.doesNotMatch(view, /QUEUED|REPLAY|RESIDENT/)
    }
    assert.equal(field('recent').hidden, !raw?.recent)
    if (!s) assert.equal(field('tps').textContent, '—')
  }
})

test('poll rejects private metadata and stops before a late response can draw', async t => {
  const host = { cpu: 0, gpu: null, rx: null, tx: null, read: null, write: null, drive: null, short: false }
  for (const key of ['text', 'token_ids', 'path', 'authorization']) {
    const secret = { [key]: key === 'token_ids' ? [42] : 'fixture' }
    assert.throws(() => normalize({ ...sample, ...secret }, 0), /Invalid telemetry/)
    assert.throws(() => normalize({ ...sample, host: { ...host, ...secret } }, 0), /Invalid system readings/)
  }
  let reply
  const request = t.mock.method(globalThis, 'fetch', () => new Promise(resolve => { reply = resolve }))
  const draw = t.mock.fn()
  const stop = poll('/telemetry', draw)
  const [, options] = request.mock.calls[0].arguments
  assert.equal(options.headers['X-Qwenstein-Models'], '1')
  assert.equal(options.credentials, 'omit')
  assert.equal(options.redirect, 'error')
  assert.equal(options.cache, 'no-store')
  stop()
  reply(Response.json(sample))
  await new Promise(setImmediate)
  assert.equal(draw.mock.callCount(), 0)
})

test('runtime observer requires explicit cancellation reset and matching request identity', async t => {
  const { checkSnapshot, observe } = await import('../../tests/live/observe.mjs')
  const failed = { ...sample, phase: 'failed', queued: null, promotion: null }
  const verify = raw => checkSnapshot(raw, 'failed', sample.request, true)
  verify(failed)
  const web = { ...failed }
  t.mock.method(globalThis, 'fetch', async url => Response.json(url === 'http://127.0.0.1:8788/telemetry' ? failed : web))
  const read = () => observe('8788', '8787', 'failed', '7', true)
  assert.equal((await read()).request, sample.request)
  web.output++
  await assert.rejects(read(), /counts differ/)
  await assert.rejects(observe('8788', '8788', 'failed', '7', true), /distinct/)
  for (const change of [{ queued: [12, 1, 2] }, { promotion: [13, 1, 2] }, { queued: undefined },
    { request: sample.request - 1 }, { phase: 'complete' }, { text: 'private' },
    { host: { cpu: null, gpu: null, rx: null, tx: null, read: null, write: null, drive: null, short: false } }]) {
    assert.throws(() => verify({ ...failed, ...change }))
  }
})

test('runtime watcher reads live terminal frames from ANSI output', () => {
  const state = { live: true, mode: 3, detail: true, history: [], tick: 0 }
  const frame = (change, width = 110) => {
    const screen = render({ ...state, ...change }, width, 32)
    return Buffer.from('\x1b[H' + screen.replaceAll('\n', '\x1b[K\r\n') + '\x1b[J')
  }
  for (const phase of ['idle', 'prefill', 'decode', 'failed', 'complete']) {
    const request = phase === 'idle' ? 0 : 7
    const s = normalize({ ...sample, phase, request }, 0)
    assert.deepEqual(readTerminalFrame(frame({ sample: s })),
      { phase, attempt: String(request), transfer: false })
  }

  const moving = normalize({ ...sample, queued: [39, 255, 254] }, 0)
  migrationPlayer()(moving)
  assert.deepEqual(readTerminalFrame(frame({ sample: moving })),
    { phase: 'decode', attempt: '7', transfer: true })

  assert.deepEqual(readTerminalFrame(frame({ sample: null })),
    { phase: 'offline', attempt: undefined, transfer: false })
  assert.equal(readTerminalFrame(frame({})), undefined)
  assert.equal(readTerminalFrame(frame({ live: false })), undefined)
  assert.equal(readTerminalFrame(frame({ sample: normalize(sample, 0) }, 75)), undefined)
  assert.equal(readTerminalFrame(Buffer.from('\x1b[?1049h\x1b[?25l')), undefined)
})
