import { emitKeypressEvents } from 'node:readline'
import { compactModel, isThroughputSample, poll } from './source.mjs'
import { snapshot, rates } from './mock.mjs'

const reset = '\x1b[0m'
const paint = (color, text) => `\x1b[38;5;${color}m${text}${reset}`
const mint = 85, blue = 111, gold = 221, purple = 183, dim = 245
// Pixelstein shares the title and divider rows, even at 76×24.
const hair = ' ' + paint(93, '▄█████▄') + ' '
const face = paint(250, '▐') + '\x1b[48;5;85;38;5;16m >_  ▀ ' + reset + paint(250, '▌')
const names = ['Pulse', 'Expert map', 'Transfers', 'Dock']
const bar = (fraction, n, color) => {
  const full = Math.round(fraction * n)
  return paint(color, '█'.repeat(full)) + paint(238, '░'.repeat(n - full))
}

function mapRows(cells, index) {
  const content = []
  for (let i = 0; i < 12; i++) {
    let line = 'L' + (12 + i) + '   '
    for (let j = 0; j < 48; j++) {
      const id = i * 48 + j, cell = cells[id]
      if (j % 8 === 0) line += ' '
      line += id === index ? paint(mint, '◆')
        : paint(cell & 2 ? gold : cell & 1 ? purple : blue, '■')
    }
    content.push(line)
  }
  return content
}

function migrationLine(move, w) {
  const { label, status, progress, victim } = move
  const color = progress === 1 ? mint : 117
  const title = (label + ' ' + status).padEnd(19)
  const track = w - 41
  const pos = Math.round(progress * (track - 2))
  return paint(color, title) + paint(blue, 'RAM ') + paint(blue, '─'.repeat(pos))
    + paint(color, '██') + paint(239, '─'.repeat(track - pos - 2))
    + paint(purple, ' VRAM') + '  out E' + victim
}

function liveRows(s, mode, history, w) {
  const number = v => v == null ? '-' : v.toFixed(1)
  const stats = `Decode ${number(s.tps)} t/s  Prefill ${s.prefill?.toFixed(0) ?? '-'} t/s`
    + `   TTFT ${s.ttft?.toFixed(2) ?? '-'} s   Hit ${number(s.hit)}%`
  const context = `Prefix ${s.prefix}  Input ${s.done}/${s.prompt}  Output ${s.output}  Cap ${s.capacity}`
  const h = s.host
  const percent = value => value == null ? '-' : value + '%'
  const gauge = (value, color) => value == null ? '' : bar(value / 100, 16, color)
  function device(key, color) {
    const value = h[key], full = h[key + 'Model']
    const label = key.toUpperCase() + ' ' + percent(value) + ' '
    const room = Math.floor((w - 11) / 2) - label.length
    const name = full?.length > room ? compactModel(full) : full
    const model = name?.length > room ? name.slice(0, 7) + '…' + name.slice(8 - room) : name
    return label + (model ? paint(color, model) : gauge(value, color))
  }
  const hardware = h ? [
    `Host   ${device('cpu', blue)}    ${device('gpu', mint)}`,
    `PCIe   RX ${number(h.rx)}    TX ${number(h.tx)} MiB/s${h.short ? '   (20 ms sample)' : ''}`,
    `Disk ${h.drive ? h.drive + ':' : '-'}  Read ${number(h.read)}    Write ${number(h.write)} MiB/s`,
  ] : ['Host counters unavailable']
  const allocation = [
    paint(mint, `VRAM   Startup arena ${s.arena.toFixed(2)} GiB   Free ${s.free.toFixed(2)} GiB at startup`),
    `       KV ${s.kv.toFixed(2)} GiB   Experts ${s.experts.toFixed(2)} GiB`,
    paint(blue, `RAM    Prompt cache ${s.ramCache.toFixed(2)} GiB`),
    paint(gold, `Disk   GGUF ${s.gguf.toFixed(2)} GiB   Cache limit ${s.diskCache.toFixed(2)} GiB`),
  ]
  const resident = s.cells.filter(flags => flags & 1).length
  const swaps = `VRAM sample ${resident}/576    Adaptive swaps ${s.swaps}`
  const progress = s.phase === 'prefill' && s.prompt
    ? bar(s.done / s.prompt, w - 7, mint) + ' ' + Math.floor(s.done / s.prompt * 100) + '%'
    : s.move ? migrationLine(s.move, w) : swaps
  if (mode === 2) return [stats, paint(purple, '■ VRAM  ') + paint(blue, '■ RAM   E00–47') + (s.recent ? paint(gold, '   ■ Recent demand') : ''),
    ...mapRows(s.cells, s.move?.index), progress, ...hardware]
  if (mode === 3) return [stats, '', ...allocation, '', ...hardware, '', swaps, '',
    s.move ? 'Expert migration' : 'Sampled residency', s.move ? progress : bar(resident / 576, w, purple), '', context]
  if (mode === 4) return [context, stats, progress, ...hardware, ...allocation]
  const trend = (key, color) => {
    const series = history.slice(22 - w).map(point => point?.[key])
    const max = Math.max(1, ...series.map(v => v ?? 0))
    return paint(color, series.map(v => v == null ? ' ' : '▁▂▃▄▅▆▇█'[Math.round(v / max * 7)])
      .join('').padStart(w - 22))
  }
  return [stats, '', 'Decode                ' + trend('tps', mint),
    'Prefill               ' + trend('prefill', purple),
    'Expert hit            ' + trend('hit', gold), '', context, progress, '', ...hardware, ...allocation]
}

export function render({ tick, mode, paused, detail, live, sample, history }, columns, rows) {
  if (columns < 76 || rows < 24) return ((live ? 'LIVE' : 'SIM') + ' · resize to 76x24 · q exits').slice(0, Math.max(0, columns - 1))
  if (live && !sample) return hair + ' QWENSTEIN   LIVE   ' +
    (sample === null ? 'Offline · retrying' : 'Connecting') + '   q quit\n' + face
  const s = live ? sample : snapshot(tick), w = Math.min(110, columns - 1)
  const accent = [mint, purple, gold, mint][mode - 1]
  const rule = paint(239, '─'.repeat(w))
  const divider = face + paint(239, '─'.repeat(w - 9))
  const title = hair + paint(accent, ' QWENSTEIN ') + (live ? '  LIVE  /  ' : '  Qwen4-35B-A3B   KV Q8   SIM  /  ')
    + paint(gold, s.phase.toUpperCase()) + (paused ? '   PAUSED' : '')
  const tabs = names.map((name, i) =>
    paint(i + 1 === mode ? accent : dim, `${i + 1} ${name}`)).join('   ')
  if (live) {
    const extra = detail ? `Attempt #${s.request}   Generated IDs ${s.output}   Swaps ${s.swaps}` : ''
    return [title, divider, ...liveRows(s, mode, history, w), extra, rule, tabs,
      'Space pause/resume    Tab details    q quit'].join('\n')
  }
  const decode = s.phase === 'decode'
  const stats = `Decode ${decode ? s.tps.toFixed(1) : '-'} t/s   Prefill ${s.prefill} t/s`
    + `   TTFT ${s.ttft?.toFixed(1) ?? '-'} s   Expert hit ${decode ? s.hit + '%' : '-'}`
  const usage = `GPU ${s.gpu}%    CPU ${s.cpu}%    PCIe H2D ${s.h2d.toFixed(1)} GiB/s    SSD ${s.read} MiB/s`
  const progress = s.move?.progress ?? s.done / s.prompt
  const index = s.move?.index
  const action = s.move
    ? `L${12 + Math.floor(index / 48)} E${index % 48}   RAM → VRAM`
    : `KV append ${s.done}/4096`
  const transfer = action.padEnd(23) + bar(progress, w - 32, accent)
    + `  ${Math.round(progress * 100)}%`
  const memory = [
    ['VRAM', 7.2, s.kv, .8, 12, mint],
    ['RAM', 14, s.ramKv, 8, 64, blue],
    ['SSD', 21.2, 0, 189.2, 512, gold],
  ].map(([name, weights, kv, other, cap, color]) => {
    const used = weights + kv + other
    const desc = kv ? `${weights} weights   ${kv.toFixed(1)} KV   ${other} other` : '21.2 GGUF   189.2 other'
    return paint(color, name.padEnd(6)) + `${used.toFixed(1)}/${cap} GiB`.padEnd(16)
      + bar(used / cap, w - 59, color) + '   ' + desc
  })
  const spark = (key, max, color) => paint(color, Array.from({ length: w - 22 }, (_, i) => {
    const t = tick - (w - 23 - i)
    if (t < 0) return ' '
    return '▁▂▃▄▅▆▇█'[Math.min(7, Math.floor(rates(t)[key] / max * 8))]
  }).join(''))
  const content = []
  if (mode === 1) {
    content.push('', ' COMMITTED DECODE     ' + spark('tps', 36, mint),
      '', ' GPU UTILIZATION      ' + spark('gpu', 100, blue),
      '', ' CPU UTILIZATION      ' + spark('cpu', 100, gold),
      '', usage, rule, '', ...memory, '', transfer)
  } else if (mode === 2) {
    content.push(paint(purple, '■ VRAM  ') + paint(blue, '■ RAM  ') + paint(gold, '■ Routed  ')
      + paint(mint, '◆ Copy target') + '     E00–47')
    content.push(...mapRows(s.cells, progress < 1 ? index : null))
    content.push('', transfer)
  } else if (mode === 3) {
    content.push('', ' SSD / GGUF             RAM / HOST             VRAM / DEVICE', '',
      ...memory, '', usage, '', transfer, '', ' PCIe host → device   ' + spark('h2d', 3, mint))
    if (s.tps) {
      const ms = 1000 / s.tps
      content.push('', ` Token ${ms.toFixed(1)} ms   GPU 18.0   CPU ${(ms - 21).toFixed(1)}   Move 1.6   Other 1.4`)
    }
  } else {
    content.push(' $ qwenstein serve   [simulated log]', '',
      ' POST /v1/chat/completions    stream=true',
      ` cache    ${s.prefix} tokens reused`, ` input    ${s.done} new tokens`,
      s.output ? ` stream   ${s.output} committed tokens` : ' waiting for first token',
      '', rule, stats, usage, ...memory, transfer)
  }
  const extra = detail ? `Prefix ${s.prefix}   Added ${s.done}   Output ${s.output}   Time ${(tick / 5).toFixed(1)} s` : ''
  return [title, divider, ...(mode === 4 ? [] : [stats]), ...content, extra, rule,
    tabs, 'Space pause/resume    Tab details    r replay    q quit'].join('\n')
}

export function runTerminal(input = process.stdin, output = process.stdout, endpoint = null, hz = 5) {
  if (!input.isTTY || !output.isTTY) throw new Error('Use an interactive terminal for the CLI.')
  const state = { live: !!endpoint, history: [], tick: 0, mode: 1, paused: false, detail: false }
  const draw = () => output.write('\x1b[H' +
    render(state, output.columns, output.rows).replaceAll('\n', '\x1b[K\r\n') + '\x1b[J')
  function restore() {
    input.setRawMode(false)
    output.write(reset + '\x1b[?25h\x1b[?1049l')
  }
  process.once('exit', restore)
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(signal, () => process.exit())
  emitKeypressEvents(input)
  input.setRawMode(true)
  output.write('\x1b[?1049h\x1b[?25l')
  input.on('keypress', (key, event) => {
    if (key === 'q' || key === '\x03' || event.name === 'escape') process.exit()
    if (/^[1-4]$/.test(key)) state.mode = Number(key)
    if (key === ' ') state.paused = !state.paused
    if (key === '\t') state.detail = !state.detail
    if (!endpoint && key === 'r') Object.assign(state, { tick: 0, paused: false })
    draw()
  })
  output.on('resize', draw)
  draw()
  if (endpoint) return poll(endpoint, sample => {
    if (state.paused && state.sample && sample) return
    const previous = state.sample
    state.sample = sample
    if (!sample) state.history.length = 0
    else {
      state.history.push(isThroughputSample(sample, previous) ? sample : null)
      if (state.history.length > 100) state.history.shift()
    }
    if (!output.writableNeedDrain) draw()
  }, hz)
  setInterval(() => {
    if (state.paused || output.writableNeedDrain) return
    state.tick++
    draw()
  }, 200)
}
