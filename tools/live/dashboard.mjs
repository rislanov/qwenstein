import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { runTerminal } from './terminal.mjs'
import { normalize, receipt } from './source.mjs'

const args = process.argv.slice(2)
const live = args.includes('--live')
const hz = live ? process.env.QWENSTEIN_LIVE_HZ ?? '1' : '5'
if (!['1', '2', '5'].includes(hz)) throw Error('QWENSTEIN_LIVE_HZ must be 1, 2 or 5')
const [mode = 'cli', port = '8787', extra] = args.filter(arg => arg !== '--live')
const telemetryPort = process.env.QWENSTEIN_ENGINE_TELEMETRY_PORT ?? '8788'
if (live && (!/^\d+$/.test(telemetryPort) || +telemetryPort < 1 || +telemetryPort > 65535)) {
  throw Error('Invalid QWENSTEIN_ENGINE_TELEMETRY_PORT')
}
const endpoint = live ? 'http://127.0.0.1:' + Number(telemetryPort) + '/telemetry' : null
if (extra || (mode === 'cli' && args.filter(arg => arg !== '--live').length > 1)) {
  throw Error('Unexpected dashboard arguments')
}
if (mode === 'cli') {
  runTerminal(process.stdin, process.stdout, endpoint, Number(hz))
} else if (mode === 'web' && /^\d+$/.test(port) && Number(port) <= 65535) {
  const files = new Map()
  for (const [name, type] of [['index.html', 'text/html'], ['style.css', 'text/css'],
    ['web.mjs', 'text/javascript'], ['favicon.png', 'image/png'],
    [live ? 'source.mjs' : 'mock.mjs', 'text/javascript']]) {
    files.set('/' + name, { type, body: readFileSync(new URL(name, import.meta.url)) })
  }
  if (live) {
    const page = files.get('/index.html')
    page.body = page.body.toString().replace('<body>', `<body data-source="live" data-hz="${hz}">`)
  }
  const server = createServer(async (req, res) => {
    const path = req.url.split('?', 1)[0]
    if (live && path === '/telemetry') {
      const local = server.address().port
      if (req.method !== 'GET' || !['127.0.0.1:' + local, 'localhost:' + local].includes(req.headers.host)) {
        return res.writeHead(403).end()
      }
      res.setHeader('Cache-Control', 'no-store')
      try {
        const raw = await receipt(endpoint, req.headers['x-qwenstein-models'] === '1')
        normalize(raw, 0)
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(raw))
      } catch {
        res.writeHead(503).end()
      }
      return
    }
    const file = files.get(path === '/' ? '/index.html' : path)
    if (!file) return res.writeHead(404).end()
    res.writeHead(200, {
      'Content-Type': file.type === 'image/png' ? file.type : file.type + '; charset=utf-8',
      'Cache-Control': 'no-store',
      'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
    })
    res.end(file.body)
  })
  server.on('error', error => {
    console.error('Cannot start Qwenstein Live:', error.message)
    process.exitCode = 1
  })
  server.listen(Number(port), '127.0.0.1', () => {
    if (live && server.address().port === Number(telemetryPort)) {
      console.error('Web and telemetry ports must differ')
      process.exitCode = 1
      server.close()
      return
    }
    console.log('Qwenstein ' + (live ? 'live' : 'simulation') + ' at http://127.0.0.1:' + server.address().port)
  })
} else {
  console.error('Usage: node tools/live/dashboard.mjs [cli | web [port]] [--live]')
  process.exitCode = 1
}
