// One tick = 200 ms. The periodic trace makes seeking and replay stateless.
const speed = Array.from({ length: 100 }, (_, i) =>
  Math.round(270 + 33 * Math.sin(i * .19) + 18 * Math.sin(i * 2.7) + 12 * Math.cos(i * 1.1)) / 10)
const cumulative = [0]
for (const value of speed) cumulative.push(cumulative.at(-1) + value / 5)

export function rates(tick) {
  const decoding = tick >= 30
  return {
    tps: decoding ? speed[(tick - 30) % speed.length] : 0,
    gpu: Math.round(86 + 8 * Math.sin(tick * .42) + 4 * Math.cos(tick)),
    cpu: Math.round(42 + 11 * Math.sin(tick * .23)),
    hit: decoding ? Math.round(89 + 4 * Math.sin(tick * .17)) : 0,
    read: Math.round(145 + 52 * Math.cos(tick * .13)),
    h2d: Math.round(23 + 6 * Math.sin(tick * .53)) / 10,
  }
}

export function snapshot(tick) {
  const elapsed = Math.max(0, tick - 30)
  const pre = tick < 30
  const done = Math.floor(4096 * Math.min(tick, 30) / 30)
  const generated = Math.floor(elapsed / speed.length) * cumulative.at(-1)
    + cumulative[elapsed % speed.length]
  // Walk all 576 slots in a permuted order. Keep the last 230 copies resident.
  const slot = n => (n * 71 + 576 * 30 + 161) % 576
  const sequence = Math.floor(elapsed / 20)
  const progress = Math.min(1, elapsed % 20 / 16)
  const cells = new Uint8Array(576)
  for (let i = 1; i <= 230; i++) cells[slot(sequence - i + Number(progress === 1))] = 1
  if (!pre) {
    for (let i = 0; i < cells.length; i++) {
      if ((i * 13 + Math.floor(i / 48) * 7 + tick * 5) % 48 < 3) cells[i] |= 2
    }
  }
  return {
    tick, phase: pre ? 'prefill' : 'decode', prompt: 4096, done, prefix: 159744,
    output: pre ? 0 : 1 + Math.floor(generated), prefill: 683, ttft: pre ? null : 6,
    kv: 2.7 + done / 40960, ramKv: 8.8 + done / 20480,
    ...rates(tick), cells, move: pre ? null : { index: slot(sequence), progress },
  }
}
