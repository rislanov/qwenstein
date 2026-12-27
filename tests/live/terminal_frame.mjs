export function readTerminalFrame(chunk) {
  const text = chunk.toString().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '')
  const [header] = text.split('\n', 1)
  const status = header.match(/\bLIVE\s+(?:\/\s*([A-Z]+)|(Offline))\b/i)
  if (!status) return
  return {
    phase: (status[1] ?? status[2]).toLowerCase(),
    attempt: text.match(/^Attempt #(\d+)\b/m)?.[1],
    transfer: /\b(?:QUEUED|REPLAY|RESIDENT|PUBLISHED)\b/.test(text),
  }
}
