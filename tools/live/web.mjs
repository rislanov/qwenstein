const live = document.body.dataset.source === 'live'
const { rates, snapshot, poll, isThroughputSample, compactModel } = await import(live ? './source.mjs' : './mock.mjs')

const byId = (id) => document.getElementById(id)
const chart = byId('chart')
const tip = byId('tip')
const mint = '#70ffce'
const hz = Number(document.body.dataset.hz ?? 5)
let tick = 342
let seconds = 60
let paused = !live && matchMedia('(prefers-reduced-motion: reduce)').matches
let state, history, pointer
const samples = Array(60 * hz + 1).fill(null)
let lastSlot

function readings(element, fields) {
  element.classList.add('readings')
  const rows = Object.entries(fields).map(([key, label]) => {
    const row = document.createElement('div')
    row.className = 'row'
    row.textContent = label
    const value = document.createElement('b')
    row.append(value)
    element.append(row)
    return [key, value]
  })
  return (s, format) => {
    for (const [key, value] of rows) value.textContent = s?.[key] == null ? '—' : format(s[key])
  }
}

let drawMemory, drawRequest
if (live) {
  document.title = 'Qwenstein · Live'
  byId('ttft').parentElement.title = 'Engine time to first sampled ID'
  drawMemory = readings(byId('tiers'), {
    arena: 'GPU arena at startup', free: 'Free VRAM at startup',
    kv: 'KV allocation', experts: 'GPU expert slots', ramCache: 'RAM prompt cache',
    diskCache: 'Disk cache budget', gguf: 'GGUF file',
  })
  const panel = byId('hw')
  panel.classList.remove('demo')
  panel.innerHTML = '<h2>Request</h2><p>Token counts and session activity</p>'
  drawRequest = readings(panel, {
    request: 'Generation attempt', capacity: 'Context capacity', prefix: 'Prefix reused',
    prompt: 'New prompt tokens', done: 'Prefilled', output: 'Generated IDs', swaps: 'Adaptive swaps',
  })
} else {
  document.title = 'Qwenstein · Simulation'
}

const grid = Array.from({ length: 576 }, (_, index) => {
  if (index % 48 === 0) {
    const label = document.createElement('span')
    label.textContent = 'L' + (12 + index / 48)
    byId('cells').append(label)
  }
  const cell = document.createElement('div')
  cell.dataset.index = index
  byId('cells').append(cell)
  return cell
})

function expert(i) {
  return 'L' + (12 + Math.floor(i / 48)) + ' E' + (i % 48)
}

function drawExperts({ cells, move, done, prompt }) {
  cells.forEach((flags, i) => {
    const color = flags & 2 ? 'y' : flags & 1 ? 'v' : 'b'
    const name = color + (move?.index === i ? ' moving' : '')
    if (grid[i].className !== name) grid[i].className = name
  })
  if (live) {
    byId('recent').hidden = !state.recent
    const track = byId('move')
    track.parentElement.classList.toggle('transfer', !!move)
    track.classList.toggle('landed', move?.progress === 1)
    track.classList.toggle('playing', move?.status === 'REPLAY' && move.progress > 0)
    if (move) {
      byId('copy').textContent = move.label + ' · ' + move.status
      track.firstElementChild.style.width = move.progress * 100 + '%'
      byId('pct').textContent = 'out E' + move.victim
      return
    }
    const resident = cells.filter(flags => flags & 1).length
    byId('copy').textContent = `${resident} / ${cells.length} sampled experts in VRAM`
    byId('pct').textContent = byId('move').firstElementChild.style.width =
      Math.round(100 * resident / cells.length) + '%'
    return
  }
  byId('copy').textContent = move ? expert(move.index) + '　 RAM → VRAM' : 'KV cache · prefill'
  const percent = Math.round(100 * (move?.progress ?? done / prompt)) + '%'
  byId('move').firstElementChild.style.width = percent
  byId('pct').textContent = percent
}

function memory(name, total, weights, kv, other) {
  const used = weights + kv + other
  const bars = [weights, kv, other]
    .map((amount, i) => `<i class="${['', 'v', 'b'][i]}" style="width:${(100 * amount) / total}%"></i>`)
    .join('')
  return `<div class="mem">
    <div class="row"><b>${name}</b>${used.toFixed(1)} / ${total} GiB <b>${Math.round((100 * used) / total)}%</b></div>
    <div class="bar">${bars}</div>
    <div class="row">
      <span><i></i>${kv ? 'Weights' : 'GGUF'} ${weights}</span>
      ${kv ? `<span><i class="v"></i>KV ${kv.toFixed(1)}</span>` : '<span id="read"></span>'}
      <span><i class="b"></i>Other ${other}</span>
    </div>
  </div>`
}

function drawHardware(s) {
  if (!state || state.kv !== s.kv || state.ramKv !== s.ramKv) {
    byId('tiers').innerHTML =
      memory('VRAM', 12, 7.2, s.kv, 0.8) +
      memory('RAM', 64, 14, s.ramKv, 8) +
      memory('SSD', 512, 21.2, 0, 189.2)
  }
  for (const [id, value] of [
    ['CPU', s.cpu],
    ['GPU', s.gpu],
  ]) {
    byId(id).textContent = value + '%'
    byId(id + 'Bar').style.width = value + '%'
  }
  byId('PCIe').textContent = s.h2d.toFixed(1) + ' GiB/s'
  byId('read').textContent = s.read + ' MiB/s read'
}

const left = 32,
  right = 14
function plot(canvas, values, max, color, min = 0) {
  const axes = canvas === chart
  const w = canvas.clientWidth,
    h = canvas.clientHeight
  const x = axes ? left : 0,
    y = axes ? 12 : 0
  const width = axes ? w - left - right : w,
    height = axes ? h - 38 : h
  const scale = window.devicePixelRatio || 1
  canvas.width = w * scale
  canvas.height = h * scale
  const ctx = canvas.getContext('2d')
  ctx.scale(scale, scale)
  if (axes) {
    ctx.font = '12px Arial'
    ctx.fillStyle = '#bbc9d9'
    ctx.strokeStyle = '#2a384b'
    ctx.textAlign = 'right'
    ctx.beginPath()
    for (let i = 0; i <= 4; i++) {
      const row = y + (height * i) / 4
      ctx.fillText(max * (1 - i / 4), x - 9, row + 4)
      ctx.moveTo(x, row)
      ctx.lineTo(x + width, row)
    }
    ctx.textAlign = 'center'
    for (let i = 0; i <= 6; i++) {
      const column = x + (width * i) / 6
      ctx.fillText(i === 6 ? 'now' : '−' + ((6 - i) * seconds) / 6 + 's', column, h - 5)
      ctx.moveTo(column, y)
      ctx.lineTo(column, y + height)
    }
    ctx.stroke()
  }
  const step = width / (values.length - 1)
  const fill = ctx.createLinearGradient(0, y, 0, h)
  fill.addColorStop(0, color + '99')
  fill.addColorStop(1, color + '05')
  ctx.fillStyle = fill
  ctx.strokeStyle = color
  ctx.lineWidth = 2.3
  ctx.lineCap = 'round'
  // Close each run separately so missing readings leave a gap.
  let start
  values.forEach((value, i) => {
    if (value == null) return
    const px = x + i * step
    const py = y + (height * (max - value)) / (max - min)
    if (values[i - 1] == null && values[i + 1] == null) {
      ctx.beginPath()
      ctx.moveTo(px - 1, py)
      ctx.lineTo(px + 1, py)
      ctx.stroke()
      return
    }
    if (values[i - 1] == null) {
      start = px
      ctx.beginPath()
      ctx.moveTo(px, py)
    }
    ctx.lineTo(px, py)
    if (values[i + 1] == null) {
      ctx.stroke()
      ctx.lineTo(px, y + height)
      ctx.lineTo(start, y + height)
      ctx.fill()
    }
  })
}

const count = (n) => n.toLocaleString('en-US')
function drawSystem(host, recent) {
  for (const [key, fallback] of [['cpu', 'host'], ['gpu', 'device']]) {
    const label = byId(key + 'Label')
    const model = host?.[key + 'Model']
    label.textContent = key.toUpperCase() + ' · ' + (model ? compactModel(model) : fallback)
    label.title = model || ''
  }
  byId('system').hidden = !host
  if (!host) return
  for (const name of ['cpu', 'gpu', 'rx', 'tx', 'read', 'write']) {
    const n = host?.[name]
    byId(name + 'Live').textContent = n == null ? '—' : n.toFixed(name === 'cpu' || name === 'gpu' ? 0 : 1)
  }
  byId('diskLabel').textContent = host?.drive ? 'Disk ' + host.drive + ':' : 'Disk'
  byId('linkLabel').textContent = host?.short ? 'PCIe · 20 ms' : 'PCIe'
  plot(byId('cpuTrend'), recent.map(r => r?.host?.cpu), 100, '#77baff')
  plot(byId('gpuTrend'), recent.map(r => r?.host?.gpu), 100, mint)
  for (const [id, a, b, color] of [
    ['linkTrend', 'rx', 'tx', '#d39aff'], ['diskTrend', 'read', 'write', '#ffca58'],
  ]) {
    const totals = recent.map(r => {
      const h = r?.host
      return h?.[a] == null || h[b] == null ? null : h[a] + h[b]
    })
    plot(byId(id), totals, Math.max(1, ...totals), color)
  }
}

function draw() {
  const s = live ? state : snapshot(tick)
  const pre = s?.phase === 'prefill'
  byId('hold').textContent = paused ? '▶　Resume' : 'Ⅱ　Pause'
  if (live) {
    byId('status').textContent = s ? (paused ? 'LIVE · Paused' : 'LIVE') : s === null ? 'LIVE · Offline' : 'LIVE · Connecting'
    byId('status').classList.toggle('offline', !s)
    byId('phase').textContent = !s ? (s === null ? 'Disconnected · retrying' : 'Waiting for engine')
      : pre ? `Prefill · ${count(s.done)} / ${count(s.prompt)} tokens`
      : s.phase === 'idle' ? 'Idle' : `${s.phase} · ${count(s.output)} generated IDs`
    history = samples.slice(-seconds * hz - 1)
    drawMemory(s, n => n.toFixed(2) + ' GiB')
    drawRequest(s, count)
    if (!s) {
      byId('recent').hidden = true
      for (const cell of grid) cell.className = ''
      byId('move').parentElement.classList.remove('transfer')
      byId('move').classList.remove('landed', 'playing')
      byId('copy').textContent = 'Residency unavailable'
      byId('pct').textContent = ''
      byId('move').firstElementChild.style.width = '0%'
    }
  } else {
    byId('phase').textContent = pre
      ? `Prefill · ${count(s.done)} / ${count(s.prompt)} tokens`
      : `Decode · tok/s　 /　 ${count(s.prefix)} prefix tokens reused`
    history = Array.from({ length: seconds * hz + 1 }, (_, i) => {
      const at = tick - seconds * hz + i
      return at < 0 ? null : rates(at)
    })
    drawHardware(s)
  }
  byId('tps').textContent = pre ? '—' : s?.tps?.toFixed(1) ?? '—'
  byId('prefill').textContent = s?.prefill?.toFixed(0) ?? '—'
  byId('ttft').textContent = s?.ttft?.toFixed(live ? 2 : 1) ?? '—'
  byId('hit').textContent = (!live && pre) || s?.hit == null ? '—' : s.hit.toFixed(live ? 1 : 0) + '%'
  const peak = live ? 4 * Math.ceil(Math.max(4, ...history.map(r => r?.tps ?? 0)) / 4) : 40
  plot(
    chart,
    history.map((r) => r?.tps),
    peak,
    mint,
  )
  if (pre && s.prompt) {
    const ctx = chart.getContext('2d')
    const w = chart.clientWidth - left - right
    const y = chart.clientHeight / 2
    ctx.textAlign = 'center'
    ctx.font = 'bold 16px Arial'
    ctx.fillStyle = '#d39aff'
    ctx.fillText('Prefill · ' + Math.floor(100 * s.done / s.prompt) + '%', left + w / 2, y - 16)
    ctx.fillStyle = '#253247'
    ctx.fillRect(left + w / 6, y, w * 2 / 3, 8)
    ctx.fillStyle = '#d39aff'
    ctx.fillRect(left + w / 6, y, w * 2 / 3 * s.done / s.prompt, 8)
  }
  const recent = history.slice(-10 * hz)
  if (live) drawSystem(s?.host, recent)
  plot(
    byId('tpsPlot'),
    recent.map((r) => r?.tps),
    live ? peak : 36,
    mint,
  )
  plot(
    byId('hitPlot'),
    recent.map((r) => live ? r?.hit : r?.hit || null),
    100,
    mint,
    live ? 0 : 80,
  )
  if (live) {
    for (const [key, color] of [['prefill', '#d39aff'], ['ttft', '#ffca58']]) {
      const values = recent.map(r => r?.[key] ?? null)
      plot(byId(key + 'Plot'), values, Math.max(0.001, ...values) * 1.1, color)
    }
  } else {
    plot(byId('prefillPlot'), [s.prefill, s.prefill], 735, '#d39aff', 630)
    plot(byId('ttftPlot'), [s.ttft, s.ttft], 6.6, '#ffca58', 5.4)
  }
  if (s) drawExperts(s)
  state = s
  showTip()
}

function showTip() {
  tip.hidden = true
  if (!pointer || !state) return
  const { target, clientX, clientY, offsetX } = pointer
  if (target === chart) {
    const fraction = (offsetX - left) / (chart.clientWidth - left - right)
    const lag = Math.round((1 - Math.min(1, Math.max(0, fraction))) * seconds * hz)
    const point = history.at(-1 - lag)
    if (point?.tps == null) return
    tip.textContent = `${-lag / hz} s · ${point.tps.toFixed(1)} tok/s`
  } else {
    const i = Number(target.dataset.index)
    if (!Number.isInteger(i)) return
    const flags = state.cells[i]
    tip.textContent =
      expert(i) +
      (flags & 1 ? ' · VRAM' : ' · RAM') +
      (flags & 2 ? (live ? ' · recent demand' : ' · routed') : '') +
      (state.move?.index === i ? ' · ' + (state.move.status ?? byId('pct').textContent) : '')
  }
  tip.hidden = false
  tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, clientX + 10) + 'px'
  tip.style.top = Math.max(8, clientY - tip.offsetHeight - 8) + 'px'
}

for (const surface of [chart, byId('cells')]) {
  surface.onclick = surface.onpointermove = (event) => {
    pointer = { target: event.target, clientX: event.clientX, clientY: event.clientY, offsetX: event.offsetX }
    showTip()
  }
  surface.onpointerleave = clearTip
}
function clearTip() {
  pointer = null
  tip.hidden = true
}
document.addEventListener('pointerdown', clearTip)
window.addEventListener('scroll', clearTip)
byId('hold').onclick = () => {
  paused = !paused
  draw()
}
byId('again').onclick = () => {
  tick = 0
  paused = false
  draw()
}
const spans = document.querySelectorAll('button[value]')
for (const button of spans) {
  button.onclick = () => {
    seconds = Number(button.value)
    for (const item of spans) item.setAttribute('aria-pressed', item === button)
    draw()
  }
}
window.onresize = () => { clearTip(); draw() }
draw()
if (live) {
  poll('/telemetry', s => {
    if (s && paused && state) return
    const slot = Math.round(performance.now() * hz / 1000)
    if (!s) samples.fill(null)
    else {
      // Shift by elapsed time, leaving skipped or paused intervals blank.
      const elapsed = Math.min(samples.length, slot - (lastSlot ?? slot))
      if (elapsed) samples.copyWithin(0, elapsed).fill(null, -elapsed)
      const { tps, hit, prefill, ttft, host } = s
      // Two replies can arrive in the same slot. Keep its last request numbers.
      samples[samples.length - 1] = isThroughputSample(s, state)
        ? { tps, hit, prefill, ttft, host } : { ...samples.at(-1), host }
    }
    lastSlot = slot
    state = s
    draw()
  }, hz)
} else {
  setInterval(() => {
    if (!paused && !document.hidden) {
      tick++
      draw()
    }
  }, 1000 / hz)
}
