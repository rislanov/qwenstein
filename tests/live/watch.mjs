// node tests/live/watch.mjs ENGINE_PORT WEB_PORT HZ SECONDS idle:0 failed:1 complete:2 offline idle:0
// PLAYWRIGHT_CORE points to the verified playwright-core index.mjs. Only run on test-owned ports.
import { normalize } from '../../tools/live/source.mjs'
import assert from 'node:assert/strict'
import { PassThrough } from 'node:stream'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { runTerminal } from '../../tools/live/terminal.mjs'
import { readTerminalFrame } from './terminal_frame.mjs'

const [engine, web, rate, seconds, ...expected] = process.argv.slice(2)
assert([engine, web].every(p => /^\d+$/.test(p) && +p > 0 && +p <= 65535) && +engine !== +web)
assert(['1', '2', '5'].includes(rate) && +seconds > 0 && +seconds <= 86400)
assert(expected.length && expected.every(s => /^(offline|(idle|prefill|decode|failed|complete):\d+)$/.test(s)))

const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE))
const base = 'http://127.0.0.1:' + Number(web)
const browser = await chromium.launch({
  executablePath: join(process.env['ProgramFiles(x86)'], 'Microsoft/Edge/Application/msedge.exe'),
  headless: true, chromiumSandbox: true,
})
let stop, timer
try {
  const page = await browser.newPage()
  const start = performance.now()
  const position = { terminal: 0, web: 0 }
  let resolve, reject
  const promise = new Promise((done, fail) => { resolve = done; reject = fail })
  // Navigation can still be pending when the page reports its first error.
  promise.catch(() => {})
  timer = setTimeout(() => reject(Error('Missing rendered states ' + JSON.stringify(position))), +seconds * 1000)
  const recording = process.env.LIVE_RECORD_POLLS === '1'
  const latest = {}
  function finish() {
    if (Object.entries(position).every(([client, n]) => n === expected.length
        && (!recording || expected.at(-1) === 'offline' || latest[client] === expected.at(-1)))) resolve()
  }
  function record(client, phase, attempt, transfer, status) {
    if (typeof transfer !== 'boolean' || !/^(offline|idle|prefill|decode|failed|complete)$/.test(phase)
        || (phase !== 'offline' && !/^\d+$/.test(attempt))
        || (['idle', 'failed', 'offline'].includes(phase) && transfer)) {
      reject(Error('Invalid rendered state or stale transfer ' + JSON.stringify({ client, phase, attempt, transfer, status })))
      return
    }
    const state = phase === 'offline' ? phase : phase + ':' + attempt
    console.log(JSON.stringify({ elapsedMs: Math.round(performance.now() - start), client, state, transfer }))
    if (state === expected[position[client]]) position[client]++
    finish()
  }
  // Count actual successful polls without adding a sampler to the measured workload.
  if (recording) {
    async function poll(client, response) {
      const elapsedMs = Math.round(performance.now() - start)
      try {
        const raw = await response.json()
        const { phase, request, prefix, prompt, output, host } = normalize(raw, 0)
        if (['idle', 'failed'].includes(phase) && (raw.queued !== null || raw.promotion !== null))
          throw Error('Stale migration')
        console.log(JSON.stringify({ client, poll: true, elapsedMs, phase, request, prefix, prompt, output, host }))
        latest[client] = phase + ':' + request
        finish()
      } catch {
        reject(Error('Invalid telemetry from ' + client))
      }
    }
    page.on('response', response => {
      if (response.url() === base + '/telemetry' && response.ok()) poll('web', response)
    })
    const fetch = globalThis.fetch
    globalThis.fetch = async (...args) => {
      const response = await fetch(...args)
      if (response.ok) poll('terminal', response.clone())
      return response
    }
  }
  page.on('pageerror', () => reject(Error('Web dashboard script failed')))
  await page.route('**/*', route => new URL(route.request().url()).origin === base
    ? route.continue() : route.abort())
  await page.exposeFunction('reportFrame', (...args) => record('web', ...args))
  await page.goto(base)
  // The page can finish navigation while the live module is awaiting its import.
  await page.waitForFunction(() => {
    const field = id => document.getElementById(id)
    const transfer = field('move').parentElement.classList.contains('transfer')
      || /QUEUED|REPLAY|RESIDENT|PUBLISHED/.test(field('copy').innerText)
      || !!field('cells').querySelector('.moving')
    return !(field('hw').classList.contains('demo') && field('hw').querySelector('b')?.innerText === 'GPU'
      && field('status').innerText === '' && field('phase').innerText === '' && !transfer)
  }, undefined, { timeout: Math.max(1, +seconds * 1000 - (performance.now() - start)) })
  await page.evaluate(hz => {
    if (document.body.dataset.source !== 'live' || document.body.dataset.hz !== hz)
      throw Error('Incorrect web dashboard mode or rate')
    const field = id => document.getElementById(id)
    function inspect() {
      const status = field('status').innerText
      if (status === 'LIVE · Connecting') return
      const phase = status === 'LIVE · Offline' ? 'offline'
        : status === 'LIVE' ? field('phase').innerText.split(' ')[0].toLowerCase() : ''
      const attempt = field('hw').querySelector('b')?.innerText.replaceAll(',', '') ?? ''
      const transfer = field('move').parentElement.classList.contains('transfer')
        || /QUEUED|REPLAY|RESIDENT|PUBLISHED/.test(field('copy').innerText)
        || !!field('cells').querySelector('.moving')
      window.reportFrame(phase, attempt, transfer, status)
    }
    new MutationObserver(inspect).observe(field('phase'), { childList: true })
    inspect()
  }, rate)
  // Exercise the terminal's own poller, key handling and ANSI output with test-owned streams.
  const input = Object.assign(new PassThrough(), { isTTY: true, setRawMode() {} })
  const output = Object.assign(new PassThrough(), { isTTY: true, columns: 110, rows: 32 })
  output.on('data', chunk => {
    const frame = readTerminalFrame(chunk)
    if (frame) record('terminal', frame.phase, frame.attempt, frame.transfer)
  })
  stop = runTerminal(input, output, 'http://127.0.0.1:' + Number(engine) + '/telemetry', Number(rate))
  input.write('\t')
  await promise
} finally {
  clearTimeout(timer)
  stop?.()
  await browser.close()
}
