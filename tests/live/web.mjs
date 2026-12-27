import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

// Run the dashboard module against its HTML IDs, without a browser or network.
export async function dashboard(t, hz) {
  const noop = () => {}
  const ctx = {
    scale: noop, beginPath: noop, fillText: noop, moveTo: noop, lineTo: noop, stroke: noop,
    fill: noop, fillRect: noop, createLinearGradient: () => ({ addColorStop: noop }),
  }
  const element = () => ({
    style: {}, dataset: {}, classList: { add: noop, remove: noop, toggle: noop },
    append: noop, parentElement: { classList: { remove: noop, toggle: noop } },
    firstElementChild: { style: {} }, getContext: () => ctx, clientWidth: 640, clientHeight: 240,
  })
  const html = readFileSync(new URL('../../tools/live/index.html', import.meta.url), 'utf8')
  const ids = new Map([...html.matchAll(/id="([^"]+)"/g)].map(([, id]) => [id, element()]))
  // The demo creates this span inside its SSD memory bar.
  Object.defineProperty(ids.get('tiers'), 'innerHTML', {
    set(value) { if (value.includes('id="read"')) ids.set('read', element()) },
  })
  const field = id => ids.get(id)
  const dataset = hz ? { source: 'live', hz: String(hz) } : {}
  const document = { body: { dataset }, getElementById: field, createElement: element,
    addEventListener: noop, querySelectorAll: () => [] }
  for (const [name, value] of Object.entries({
    document, window: { addEventListener: noop }, matchMedia: () => ({ matches: false }),
  })) {
    assert.equal(name in globalThis, false)
    globalThis[name] = value
    t.after(() => { delete globalThis[name] })
  }
  const fetches = []
  let next, reply, delay, now = 0
  t.mock.method(globalThis, 'fetch', url => {
    fetches.push(url)
    return new Promise(resolve => { reply = resolve })
  })
  t.mock.method(performance, 'now', () => now)
  t.mock.method(globalThis, 'setTimeout', (fn, ms) => { next = fn; delay = ms })
  t.mock.method(globalThis, 'setInterval', noop)
  await import('../../tools/live/web.mjs?mode=' + (hz || 'demo'))
  async function advance(raw, available) {
    now += delay || 0
    next?.()
    assert.equal(fetches.at(-1), '/telemetry')
    reply(raw ? Response.json(raw) : new Response(null, { status: 503 }))
    await new Promise(setImmediate)
    assert.equal(delay, available ? 1000 / hz : 1000)
  }
  return { field, advance, fetches }
}
