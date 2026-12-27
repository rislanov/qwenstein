# Qwenstein Live

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Run from the repository root with Node.js 20+ and no extra packages. The default is an offline demo. Live mode is read-only and requires a build containing the telemetry endpoint.

## Live mode on the target Windows host

Follow the [build instructions](../../README.md#quick-start). Use a separate disk cache directory for Live. Changing the telemetry port can cause the server to delete incompatible entries at startup. [Cache settings](../../docs/running.md)

In the server shell, set both variables before starting the engine.

```powershell
$env:QWENSTEIN_ENGINE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'Qwenstein\prompt-cache-live'
$env:QWENSTEIN_ENGINE_TELEMETRY_PORT = '8788'
.\target\dist\bin\qwenstein.exe serve SHARD1.gguf SHARD2.gguf 8080 131072
```

Run either or both clients in separate shells on that host.

```powershell
node tools/live/dashboard.mjs cli --live
node tools/live/dashboard.mjs web --live
```

Open [the dashboard](http://127.0.0.1:8787). Clients default to telemetry port 8788. If changed, set the same environment variable in every shell. Keep chat, dashboard and telemetry ports distinct. Invalid or occupied telemetry ports fail startup. To disable telemetry, remove the variable with `Remove-Item Env:QWENSTEIN_ENGINE_TELEMETRY_PORT` and restart the engine.

### Live refresh rate

Both live clients default to 1 Hz. To change the rate, set `QWENSTEIN_LIVE_HZ` to 1, 2 or 5 in the client shell before launch. Each client polls and redraws at its own rate. To change the browser rate, restart the web client and reload the page. The engine can keep running.

```powershell
$env:QWENSTEIN_LIVE_HZ = '5'
node tools/live/dashboard.mjs web --live
```

For the terminal, set the same variable before `node tools/live/dashboard.mjs cli --live`. At 1 Hz allow about one second for a change to appear. Short requests can finish between samples, and bursts of migrations show less detail. The charts in the browser still cover 30 or 60 seconds. Each column of the terminal trend represents one poll.

### Telemetry

The engine serves `GET /telemetry` on IPv4 loopback in a separate thread. The web server proxies that path for the browser. Any local process can read the snapshot. Keep both listeners private. It contains aggregate counts, timings, sampled expert state and allocation sizes. No prompt, generated text, token IDs, paths or credentials are included. Clients sample at up to 5 Hz, clear the display on disconnect and retry. They never switch to demo data on failure. Pause affects only the display. In the browser, reduced motion pauses the simulation on load. Live readings keep updating, with transfer transitions disabled.

### Interpreting live readings

- Request numbers count generation attempts on this server. Idle precedes the first request. Complete and failed retain the last result. Validation and cache admission failures before generation do not start a trace.
- Prefix is the restored frontier. Input progress advances after successful chunks. Prefill speed divides new IDs by elapsed prefill time. TTFT measures request handling through the first sampled ID (`first_token_s`), which can precede a visible SSE event (`ttft_s`).
- Decode speed averages successful greedy steps since the first ID through the last sampled step. It excludes the first ID and any final checkpoint-only ingest. Output during generation counts sampled IDs. The final count comes from the response parser. Failed attempts are not committed context.
- Hit is the percentage of decode routes served without a miss. The map samples L12–23, E00–47. The adaptive policy highlights demand from its latest four-token observation window. Static placement has no demand overlay. Adaptive swaps can decrease on rollback or reset. The map shows published placement, not in-flight copies.
- GPU arena, free VRAM, KV and expert slot allocations are startup values. RAM refers to prompt cache accounting at request boundaries. Disk shows GGUF file sizes and the cache limit. The separate host readings below measure activity across the machine. They cannot identify individual expert transfers.

### Expert migrations

Use matching engine and dashboard builds. In adaptive mode both clients read the existing placement snapshot. Optional `queued` and `promotion` triples identify the layer, incoming expert and displaced expert. The monitor samples one swap per observed round, preferring a target on the map. Other targets appear by ID only. Static placement has no migration events.

- **QUEUED** means the engine submitted the copy and has yet to publish the new placement. The marker waits at RAM. The outgoing expert loses a GPU slot on publication. No return transfer is implied.
- **REPLAY** shows a published RAM → VRAM promotion over about 0.8 s at 5 Hz and one second at 1 or 2 Hz. Marker position represents playback time. The map and counters continue showing the latest snapshot.
- **RESIDENT** marks the destination. **PUBLISHED** records a historical promotion when newer swaps prevent confirming off-map residency. The animation never measures DMA progress, duration or bandwidth.

At 5 Hz a client can miss queued states and intermediate rounds. Bursts coalesce to the latest observed promotion. Connection and reconnection establish a baseline. New requests, failed turns and observed counter regressions clear prior playback. Use the swap count for totals.

### Windows host counters

The build places `qwenstein-host.exe` next to `qwenstein.exe`. Keep them together. With telemetry enabled, the first local dashboard request starts one below-normal-priority helper. The terminal and browser share the same cached sample. The helper reads Windows PDH and NVIDIA NVML without creating a CUDA context. No sampling requests are made while no client polls. A paused display still polls. Close the clients to stop sampling.

Live clients request CPU and GPU model names with `X-Qwenstein-Models: 1`. The optional `host.cpuModel` and `host.gpuModel` fields contain display names only. The PCI address stays local to the engine and helper. Missing names leave generic labels. The simulation uses example hardware.

- **CPU** shows total processor busy time across Windows (`\\Processor(_Total)\\% Processor Time`). This can differ from frequency-adjusted utility in Task Manager. **GPU** and **PCIe** report the device used for inference. The helper matches its PCI address to an NVML device once at startup. If the match fails, those readings stay blank.
- **PCIe RX / TX** means bytes received / sent by the GPU, displayed in MiB/s. Rates use [NVML byte counters](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlFieldValueEnums.html) and their timestamps. For 32-bit counters the helper reads twice about 20 ms apart and uses the actual elapsed time. It leaves a gap if the link could transfer 4 GiB during that interval or the rate exceeds the link limit. The `20 ms` label marks both the short counter pair and the fallback [short throughput sample](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) that can miss bursts.
- **Disk** reports logical volume reads and writes in MiB/s for the drive letter of the first model shard. This includes other processes on that volume. It does not identify the physical media, follow mount points or combine shards on different volumes. Paths without a local drive letter have no disk readings. The web traffic charts sum both directions. The numbers show each direction separately.

The sampler requests at most one reading per second, independent of the number of clients. [Windows rate counters](https://learn.microsoft.com/en-us/windows/win32/perfctrs/collecting-performance-data) need two samples. Missing values show dashes. The browser hides the host panel if no sample is available or the sample is three seconds old. If the helper cannot start or exits, the engine feed continues. Restart the server after fixing the helper. To disable host collection alone, set `$env:QWENSTEIN_LIVE_HARDWARE = '0'` before starting the server. Unset it to restore host data.

### Target verification

For [Windows checks](../../tests/live/README.md), try both clients after a server restart. Disconnect and retry a streaming request, then check that the displayed request and cache counters follow the new session.

On a multi-GPU host, select a supported non-default card with `CUDA_VISIBLE_DEVICES` before starting the server. Check the model against `qwenstein info` in the same shell. During inference compare utilization and PCIe activity with NVIDIA tools for the selected card, especially if two cards share a model name.

Release qualification still includes populated long contexts, matching pending rounds, publications, evictions and rollbacks against the placement journal, and comparing host readings with Windows Performance Monitor and NVIDIA tools.

## Simulation

```sh
node tools/live/dashboard.mjs cli
node tools/live/dashboard.mjs web
```

Use separate terminals to run both. Open [the local dashboard](http://127.0.0.1:8787) or pass a different port after `web`. Ctrl+C stops the server. It serves the bundled dashboard files from memory on loopback. Restart after editing them.

## Terminal controls (demo descriptions)

Use a UTF-8 terminal with 256 colors and at least 76 columns × 24 rows. Set ambiguous-width characters to narrow so the blocks and arrows occupy one column each.

| Key | View or action |
| --- | --- |
| 1 | Pulse shows recent throughput, GPU and CPU load, memory and progress |
| 2 | Expert map shows sampled layers L12–23 and experts E0–47 |
| 3 | Transfers shows storage tiers, PCIe traffic and a simulated latency breakdown |
| 4 | Dock shows sample log lines with compact metrics |
| Space | Pause or continue |
| Tab | Toggle prefix, input, output and elapsed time |
| r | Restart from prefill in the current view |
| q or Esc | Exit |

## Web

Use Pause to inspect a frame, hover over or tap the throughput chart or a map cell for details and switch between 30 and 60 seconds. In simulation only, Replay starts a new prefill and the initial view opens during decode. In live mode the terminal also disables replay and replaces synthetic hardware and log panels with request and allocation readings.

## Reading the demo

The two clients use the same deterministic 5 Hz trace with independent playback clocks. A request reuses 159,744 tokens and appends 4,096 over six seconds. The first output token ends prefill. During decode a promotion takes 16 ticks, followed by four ticks showing completion. This timing is deliberately slowed for visibility. Only a completed transfer changes residency, evicting one old entry. The 576 cells illustrate a sample, not the model geometry. Hit rate and loads are synthetic signals independent of those sampled routes. SSD usage includes the model file and other files. It is not an extra copy to add to resident memory.

Run `node --test tools/live/source.test.mjs` for offline protocol and rendering fixtures. Run `node --test tools/live/live.test.mjs` to check the phase transition, promotions and layout. For manual verification replay both clients, pause mid-copy, inspect a cell, then resume and check the destination. Resize the terminal and browser while paused. These checks do not qualify inference performance or correctness.
