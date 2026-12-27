// Run between turns: node tests/live/observe.mjs ENGINE_PORT WEB_PORT failed REQUEST
// Set QWENSTEIN_LIVE_HARDWARE=0 here as well as on the engine to require absent counters.
import { pathToFileURL } from 'node:url'
import { normalize, receipt } from '../../tools/live/source.mjs'

export function checkSnapshot(raw, phase, request, hardwareOff) {
  const s = normalize(raw, 0)
  if (s.phase !== phase || s.request !== request) throw Error('Unexpected phase or request')
  if (raw.queued !== null || (phase !== 'complete' && raw.promotion !== null))
    throw Error('Stale or missing migration state')
  if (hardwareOff && s.host) throw Error('Host counters still present')
  return { phase, request, prefix: s.prefix, prompt: s.prompt, output: s.output, swaps: s.swaps }
}

export async function observe(engine, web, phase, request, hardwareOff) {
  const ports = [engine, web]
  if (!ports.every(p => /^\d+$/.test(p) && +p > 0 && +p <= 65535) || +engine === +web
    || !['idle', 'complete', 'failed'].includes(phase) || !/^\d+$/.test(request))
    throw Error('Expected distinct engine and web ports, terminal phase and request number')
  const snapshots = await Promise.all(ports.map(async port => {
    const raw = await receipt('http://127.0.0.1:' + Number(port) + '/telemetry')
      .catch(() => { throw Error('Telemetry unavailable or malformed') })
    return checkSnapshot(raw, phase, Number(request), hardwareOff)
  }))
  if (JSON.stringify(snapshots[0]) !== JSON.stringify(snapshots[1]))
    throw Error('Engine and dashboard request counts differ')
  return snapshots[0]
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , engine, web, phase, request] = process.argv
  console.log(JSON.stringify(await observe(engine, web, phase, request, process.env.QWENSTEIN_LIVE_HARDWARE === '0')))
}
