// Shared wire adapter. Never interpret a missing endpoint as simulation.
const memory = ['arena', 'kv', 'experts', 'free', 'ramCache', 'diskCache', 'gguf']
const fields = new Set([...memory, 'queued', 'promotion', 'host', 'version', 'phase', 'request', 'capacity', 'prefix', 'prompt',
  'done', 'output', 'swaps', 'rows', 'recent', 'hit', 'prefill_s', 'first_token_s', 'steps', 'decode_s'])
const integer = n => Number.isSafeInteger(n) && n >= 0
const duration = n => Number.isFinite(n) && n >= 0

export function isThroughputSample(sample, previous) {
  // A short turn can finish before the next poll. Keep its result once.
  return sample.phase === 'prefill' || sample.phase === 'decode'
    || (sample.phase === 'complete' && (previous?.request !== sample.request || previous?.phase !== 'complete'))
}

const systemFields = new Set(['cpu', 'gpu', 'rx', 'tx', 'read', 'write', 'short', 'drive', 'cpuModel', 'gpuModel'])
const modelName = s => typeof s === 'string' && /^[a-zA-Z0-9 ._()+@-]{1,96}$/.test(s) && s.trim() === s

export function compactModel(name) {
  // Keep distinguishing model numbers visible in narrow panels.
  return name.replace(/^(?:NVIDIA (?:GeForce )?|(?:\d+th Gen )?Intel\(R\) )/, '')
    .replace(/\((?:R|TM)\)/g, '')
    .replace(/ (?:with Radeon(?: .*)? Graphics|(?:CPU )?@ *[\d.]+ *GHz|\d+-Core Processor|Generation)$/i, '')
    .replace(/^Xeon CPU +/, 'Xeon ')
    .replace(/ +/g, ' ').trim() || name
}

function systemMetrics(host) {
  if (host == null) return null
  const { cpu, gpu, rx, tx, read, write, short, drive } = host
  const models = {}
  for (const key of ['cpuModel', 'gpuModel']) {
    if (!Object.hasOwn(host, key)) continue
    if (!modelName(host[key])) throw Error('Invalid device model')
    models[key] = host[key]
  }
  if (Object.keys(host).some(key => !systemFields.has(key))
    || ![cpu, gpu].every(n => n === null || integer(n))
    || ![rx, tx, read, write].every(n => n === null || integer(n))
    || !(drive === null || (typeof drive === 'string' && /^[A-Z]$/.test(drive)))
    || typeof short !== 'boolean') throw Error('Invalid system readings')
  const mib = bytes => bytes === null ? null : bytes / 2 ** 20
  return { ...models, cpu: cpu > 100 ? null : cpu, gpu: gpu > 100 ? null : gpu, rx: mib(rx), tx: mib(tx), read: mib(read), write: mib(write), short, drive }
}

function migration(value) {
  if (value == null) return null
  if (!Array.isArray(value) || value.length !== 3 || !value.every(integer)
    || value[0] >= 40 || value[1] >= 256 || value[2] >= 256 || value[1] === value[2])
    throw Error('Invalid expert migration')
  const [layer, expert, victim] = value
  const index = layer >= 12 && layer < 24 && expert < 48 ? (layer - 12) * 48 + expert : null
  return { layer, expert, victim, index, label: 'L' + layer + ' E' + expert }
}

// Playback time is local. The engine reports submission and placement, not
// DMA progress. Collapse bursts to the newest publication without a backlog.
export function migrationPlayer(hz = 5) {
  const travel = Math.round(0.8 * hz)
  const lifetime = travel + Math.ceil(0.4 * hz)
  let request, seen, previous, active, start
  return s => {
    if (!s || s.request !== request || s.phase === 'failed' || s.swaps < previous) {
      active = null
      // begin() drops the previous promotion. A warm turn may reach decode
      // between polls. Only baseline an initial connection or a regression.
      seen = s && s.request > request ? 0 : s?.swaps
      request = s?.request
    }
    if (!s) return null
    previous = s.swaps
    s.move = null
    if (s.phase !== 'decode' && s.phase !== 'complete') return s
    const resident = m => m.index === null || (s.cells[m.index] & 1)
    if (!s.promotion || (active && (!resident(active) || s.tick - start >= lifetime))) active = null
    if (!active && s.swaps > seen && s.promotion && resident(s.promotion)) {
      seen = s.swaps
      start = s.tick
      active = s.promotion
    }
    if (active) {
      const progress = Math.min(1, (s.tick - start) / travel)
      // Outside the sample we cannot prove continued residency after a later swap.
      const status = active.index === null && seen !== s.swaps ? 'PUBLISHED' : 'RESIDENT'
      s.move = { ...active, progress, status: progress === 1 ? status : 'REPLAY' }
    } else if (s.queued && s.phase === 'decode') {
      s.move = { ...s.queued, progress: 0, status: 'QUEUED' }
    }
    return s
  }
}

export function normalize(raw, tick) {
  const { version, phase, request, capacity, prefix, prompt, done, output, swaps,
    rows, hit, prefill_s, first_token_s, steps, decode_s } = raw
  const masks = values => Array.isArray(values) && values.length === 12
    && values.every(n => integer(n) && n < 2 ** 48)
  if (version !== 1 || Object.keys(raw).some(key => !fields.has(key))
    || !['idle', 'prefill', 'decode', 'complete', 'failed'].includes(phase)
    || ![request, capacity, prefix, prompt, done, output, swaps, steps].every(integer)
    || !capacity || done > prompt || prefix + prompt > capacity
    || !memory.every(key => integer(raw[key]))
    || !masks(rows) || !(raw.recent === null || masks(raw.recent))
    || !duration(prefill_s) || !duration(decode_s)
    || !(first_token_s === null || duration(first_token_s))
    || !(hit === null || (duration(hit) && hit <= 100))) throw Error('Invalid telemetry')
  const bit = (mask, i) => Math.floor(mask[Math.floor(i / 48)] / 2 ** (i % 48)) % 2
  const cells = Uint8Array.from({ length: 576 }, (_, i) =>
    bit(rows, i) + (raw.recent ? 2 * bit(raw.recent, i) : 0))
  return {
    phase, request, capacity, prefix, prompt, done, output, swaps, cells, tick, hit,
    queued: migration(raw.queued), promotion: migration(raw.promotion),
    host: systemMetrics(raw.host),
    recent: raw.recent !== null,
    ttft: first_token_s,
    tps: steps && decode_s ? steps / decode_s : null,
    prefill: done && prefill_s ? done / prefill_s : null,
    ...Object.fromEntries(memory.map(key => [key, raw[key] / 2 ** 30])),
  }
}

export async function receipt(url, models = true) {
  const response = await fetch(url, {
    // Older v1 clients reject additional fields.
    headers: models ? { 'X-Qwenstein-Models': '1' } : {},
    signal: AbortSignal.timeout(1200), redirect: 'error', cache: 'no-store', credentials: 'omit',
  })
  if (!response.ok || !response.headers.get('content-type')?.startsWith('application/json')) {
    await response.body?.cancel()
    throw Error('Telemetry unavailable')
  }
  let text = ''
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  while (true) {
    const { value, done } = await reader.read()
    if (done) return JSON.parse(text + decoder.decode())
    text += decoder.decode(value, { stream: true })
    if (text.length > 8192) {
      await reader.cancel()
      throw Error('Oversized telemetry')
    }
  }
}

export function poll(url, callback, hz = 5) {
  const play = migrationPlayer(hz)
  let tick = 0, stopped = false, timer
  async function read() {
    const start = performance.now()
    let sample = null
    try {
      sample = normalize(await receipt(url), tick++)
    } catch {
      // A restart, incompatible schema or timeout clears the displayed data.
    }
    if (stopped) return
    callback(play(sample))
    timer = setTimeout(read, sample ? Math.max(0, 1000 / hz - (performance.now() - start)) : 1000)
  }
  read()
  return () => { stopped = true; clearTimeout(timer) }
}
