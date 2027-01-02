# <img src="assets/pixelstein.png" width="80" height="80" align="absmiddle" alt="" /> Qwenstein 0.1.0

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md) · [Guides](docs/README.md)

**Run Qwen4-35B-A3B locally with a 256K context window on a 12 GB GeForce RTX 40 GPU.**

**Experimental · Windows x64 · ZIP or source** · [MIT](LICENSE)

Qwenstein is a local inference server with an OpenAI-compatible API for one coding agent. Qwen4-35B-A3B uses a mixture of experts (MoE). For each token, the model selects a few specialized networks called experts. Qwenstein keeps the most frequently used experts in VRAM and splits the work between the CPU and GPU.

Qwenstein is also an open R&D project. We test ideas from papers and other inference engines on an RTX 4070 Ti with 12 GB of VRAM and publish the results, including the failures. [Experiment log](docs/experiments/README.md)

| RTX 4070 Ti 12 GB | 128K context | 256K context |
|---|---:|---:|
| Prompt processing, tokens/s | **2,022** | **1,968** |
| Generation, tokens/s | **71.5** | **60.4** |

Medians of six cold runs on synthetic prompts that nearly filled each window. We built Qwenstein from source at [`13a31a0`](bench/aa/current/schedule.json) and used a Core i5-14600KF with 64 GB DDR5. [Raw numbers](bench/aa/current/noise.csv) · [Method](bench/README.md)

- **Prefix reuse.** In a synthetic test with a nearly full 256K window, the active cache supplied 261,743 tokens and the server processed 52 new tokens. With thinking off, the median time to the first visible text was **0.49 s**.
- **Fast retry after a disconnect.** When a reply was cut off during streaming, an immediate, identical retry at 256K showed its first text in **0.05 s instead of 92 s**. These are medians of [six paired runs](https://github.com/rislanov/qwenstein/pull/62) with a 174,843-token prompt. Without a reusable cached prefix, the server still processes the entire prompt. Fast retry works in builds from current source and is absent from the 0.1.0 ZIPs.
- **Streaming and tool calls.** Use OpenCode or another client that supports OpenAI Chat Completions.
- **Live monitoring.** Track generation speed, memory use and GPU load in the [browser or terminal](#qwenstein-live).

[Benchmarks](#benchmarks) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Connect OpenCode](#opencode) · [Limitations](#limitations)

## Benchmarks

We used the same RTX 4070 Ti 12 GB and model files throughout. The timing comparisons used post-0.1.0 source builds of Qwenstein, [`cb66a18`](bench/compare/README.md#isolated-windows-trials-schema-2) for OpenCode and [`09325df`](bench/compare/README.md#three-depth-crossover) for synthetic prompts. Lower times are better.

### Coding tasks in OpenCode against llama.cpp

| Task | Context limit | Qwenstein | llama.cpp | Successful attempts per engine |
|---|---:|---:|---:|---:|
| Fix a failing unit test | 128K | 29.3 s | **28.2 s** | 5/5 |
| Fix a bug from a build log | 128K | **31.7 s** | 41.1 s | 5/5 |
| Fix a bug across two files | 128K | **32.3 s** | 34.8 s | 5/5 |
| Repair a repository, 89K-token prompt | 128K | **75.5 s** | 222.3 s | 0/5 |
| Repair a repository, 177K-token prompt | 256K | **123.5 s** | 429.4 s | 0/5 |

Medians of five attempts, including server startup and grading. Qwenstein finished the long-prompt tasks about three times sooner, but neither engine solved them. On the three short tasks its total time was 10% lower. llama.cpp used Q8 KV and [the documented arguments](bench/compare/README.md#verified-patches-per-hour), which set no batch size or expert placement. The two servers rendered slightly different prompts. [Every attempt](bench/compare/patch-current/summary.md)

### Synthetic prompts against RustingStrata and Strata

| Request | Context | Qwenstein | [RustingStrata](https://github.com/RustingStudio/RustingStrata) | [Strata](https://github.com/Niko1221/Strata) ¹ |
|---|---:|---:|---:|---:|
| First, nothing cached | 128K | 65.5 s | **57.7 s** | 30.6 s |
| First, nothing cached | 256K | 133.9 s | **128.4 s** | 66.6 s |
| Follow-up ² | 128K | 0.50 s | 0.75 s | 0.31 s |
| Follow-up ² | 256K | 0.56 s | 1.05 s | 0.36 s |

Median time to the end of the response over six runs. **Qwenstein is slower on the first request.** RustingStrata needed 12% less time at 128K and 4% less at 256K. At 4K the difference was within noise. The cause is still open, and [profiling](https://github.com/rislanov/qwenstein/issues/19) is the next step.

¹ Strata ran with a different KV layout and rounded some weights during conversion, so this is not a like-for-like comparison.

² RustingStrata counted one more cached token and produced one fewer, so these rows are not a like-for-like comparison either.

[Full results](bench/compare/strata-pairs/summary.md) · [Protocol](bench/compare/README.md#three-depth-crossover) · [Older pre-release comparison](bench/README.md#historical-measurements)

### Numerical accuracy

We compare output distributions with a llama.cpp CPU reference over 43,776 positions. Qwenstein had a mean KL divergence of 0.066 and picked the same top token in 94.1% of positions. llama.cpp with CUDA scored 0.070 and 93.8%. [Details](tests/quality/kld/README.md)

## Will it run on my PC?

| Component | Required |
|---|---|
| OS | Windows x64 |
| GPU | **Released ZIPs** · RTX 40 (Ada) or experimental RTX 30 (Ampere), 12 GB or more. About 10 GiB must be free after CUDA initialization. RTX 50 is unsupported. |
| CPU | x86-64 with AVX2, FMA, F16C, BMI1 and BMI2. At least two logical processors must be available in the primary Windows processor group. |
| RAM | Tested with 64 GB only. The prompt cache can use up to 16 GiB of RAM. |
| Disk | 35.2 GB for the model, plus build space. The disk cache limit is the smaller of 32 GiB and 10% of free space at startup. |

**Experimental 8 GB support for RTX 30 and 40.** Build from source using the instructions below. Set both server and client to `131072` tokens (128K, including output). The server selects Primary or Fallback automatically. Tests used a 12 GB card with a limited memory budget. [Setup and limitations](docs/running.md#settings-and-rollback)

The default cache directory is `%LOCALAPPDATA%\Qwenstein\prompt-cache`. [Change the limits or disable caching](docs/running.md#settings-and-rollback)

## Quick start

### 1. Get Qwenstein

For the **Windows ZIP**, install the [Visual C++ x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe) and an NVIDIA driver with CUDA 13.1 support and NVML. You do not need the CUDA Toolkit.

Use **PowerShell 7.4 or later** for these steps. Check the current shell with `$PSVersionTable.PSVersion`. If it shows an older version such as 5.1, run `winget install --id Microsoft.PowerShell --source winget` or use [Microsoft’s installer](https://learn.microsoft.com/powershell/scripting/install/install-powershell-on-windows). Open a new terminal, start `pwsh` and check the version again.

**Testing RTX 30?** Use the [experimental ZIP](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0-sm86.1) and its own `SHA256SUMS` instead of v0.1.0. The filenames are the same. Physical RTX 30 validation is pending. Please report results in [#11](https://github.com/rislanov/qwenstein/issues/11).

**RTX 40** users can use [v0.1.0](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0) or test the experimental ZIP.

Save `qwenstein-0.1.0-windows-x64-cuda13.zip` and `SHA256SUMS` from the same release in an empty folder. Keep both original filenames. If your browser adds `(1)`, remove that suffix. Run these commands in that folder.

```powershell
$ErrorActionPreference = 'Stop'
$zip = 'qwenstein-0.1.0-windows-x64-cuda13.zip'
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ((Get-Content .\SHA256SUMS -Raw).Trim() -ne "$hash  $zip") { throw 'ZIP checksum mismatch' }
if (Test-Path .\qwenstein-0.1.0) { throw 'Choose an empty directory' }
Expand-Archive -LiteralPath $zip -DestinationPath .\qwenstein-0.1.0
Set-Location .\qwenstein-0.1.0
$exe = '.\qwenstein.exe'
```

<details>
<summary>Build from source instead</summary>

Install Git, CMake 3.22+, Ninja, Python 3.12, Rust stable (MSVC), CUDA Toolkit 13.1 or later in the 13.x series and Visual Studio with the C++ build tools. Start PowerShell 7.4+ (`pwsh`) from the **x64 Native Tools Command Prompt for Visual Studio**, check that `CUDA_PATH` is set and go to an empty directory. The build uses a specific llama.cpp revision for GGML. [Build details](docs/development.md)

```powershell
git clone https://github.com/rislanov/qwenstein.git
cd qwenstein
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout --detach aa16847d7c49c1094d076dc8e1cdd2413b485a98
.\scripts\build.ps1 -LlamaSource ..\llama.cpp
$exe = '.\target\dist\bin\qwenstein.exe'
```

</details>

Check the GPU and available VRAM.

```powershell
& $exe info
```

Look for `sm_89` (RTX 40) or `sm_86` (experimental RTX 30) and a `CPU placement` line. On a 12 GB card, aim for about 10 GiB (10,240 MiB) free. By default the server uses one worker per available fast physical core and reserves a separate logical processor for the host thread. Append `--cpu-workers 4` to `serve` to cap the pool at four workers. [Startup troubleshooting](docs/running.md#startup-troubleshooting)

### 2. Choose the model folder and start the server

In the same PowerShell window, **choose one** of the following options for the two Unsloth UD-Q4_K_M files.

**Already have both files?** Replace the example path with their folder. Keep the filenames shown in the server command below. This skips the downloader. The server verifies the files on first use.

```powershell
$modelDir = 'D:\Models\Qwen4'
```

**Built from current sources?** Use `& $exe download-model` from the repository root or extracted ZIP folder to download missing files to `..\qwenstein-artifacts\252c8a4e`. The EXE uses Windows system `curl.exe` and needs no PowerShell script. Wait for a successful exit, then set `$modelDir` to the printed directory. [Custom paths and resume](docs/model.md)

**Downloading with the 0.1.0 ZIP or the optional PowerShell script?** Run the downloader from the extracted folder or repository root. It uses `curl.exe` to download 35.2 GB and checks both SHA-256 hashes against [inputs.lock.json](inputs.lock.json). Run it again to resume.

```powershell
$modelDir = .\scripts\download-model.ps1
```

To check an existing folder and **download missing files**, use `$modelDir = .\scripts\download-model.ps1 -ModelDir 'D:\Models\Qwen4'` instead. A typo in the path or a renamed file can trigger a download. If Windows blocks the script, use [direct links or Python](docs/model.md), then set the folder as in the first option.

Start the server in the same window.

```powershell
$first  = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
& $exe serve $first $second 8080 131072
```

The last argument limits the prompt and reply together. Use `131072` for 128K. For 256K (`262144`), use a card with at least 12 GB of VRAM.

**[Experimental 512K window](docs/running.md#experimental-512k-window).** Build from source and set both the server and client to `524288`. This requires an SM86 or SM89 GPU with at least 16 GB of VRAM. End-to-end inference at 512K has yet to be tested.

**[Experimental automatic VRAM use · 16/24 GB](docs/running.md#experimental-automatic-vram-use).** Source builds enable Auto VRAM by default for the eligible contexts listed in the guide. Set `$env:QWENSTEIN_ENGINE_AUTO_VRAM = '0'` before launch to disable it. Physical 16/24 GB testing is pending.

The published ZIP 0.1.0 can pause silently after `CPU placement` while the server verifies the files independently of the downloader. Builds from these sources show SHA-256 progress or a cache hit. A ZIP built from these sources can reuse the downloader result for unchanged files on local NTFS under the same account.

### 3. Send a prompt

Wait for the server to print its address. Current builds print the full [model list URL](http://127.0.0.1:8080/v1/models). Open it in a browser and look for `qwen4-local`. With ZIP 0.1.0, append `/v1/models` to the printed address. The root path `/` returns HTTP 404.

In a second PowerShell window, this command should also print `qwen4-local`.

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/v1/models).data.id
```

Ask the model to write a Python function.

```powershell
$body = @{
    model = 'qwen4-local'
    messages = @(@{ role = 'user'; content = 'Write a Python function that adds two integers.' })
    max_tokens = 1024
    reasoning_effort = 'off'
} | ConvertTo-Json -Depth 5

$url = 'http://127.0.0.1:8080/v1/chat/completions'
$reply = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

## How it works

**[Full walkthrough with diagrams](docs/architecture.md)** · memory budget, request path, CPU/GPU handoff and recovery

The model does not fit in 12 GB of VRAM. Attention, recurrent state and routing stay on the GPU. Experts are split between VRAM and system RAM. During generation each processor computes the experts it holds.

```mermaid
flowchart TB
    client["OpenCode or<br/>another client"] <-->|HTTP · SSE| server["Rust server<br/>prompts and tools"]
    server --> cache["Prompt cache<br/>RAM and disk"]
    cache -->|new tokens only| core
    subgraph gpu["GPU · VRAM"]
        core["Attention, recurrent<br/>state, router"] --> hot["Frequent experts"]
        hot --> merge["Combined output"]
    end
    subgraph cpu["CPU · system RAM"]
        cold["Other experts<br/>AVX2 workers"]
    end
    core -->|inputs| cold
    cold -->|results| merge
    cold <-.->|swaps| hot
```

### Key decisions

- **The GPU hands work to the CPU directly.** A CUDA kernel writes the inputs for missing experts to memory that both processors can see, then raises a flag. CPU workers compute the experts and raise another flag when done. [GPU side](native/cuda/src/doorbell.cu) · [CPU side](src/cpu/cpu_pool.rs)
- **Expert placement follows the conversation.** During generation the engine reviews placement every four tokens and swaps at most eight experts. An expert must be in demand in two consecutive reviews and clearly ahead of the one it replaces. In a fixed pre-release test at 128K this raised generation from 62.0 to 75.4 tokens/s. [Code](src/engine/adapt.rs)
- **Long prompts are processed in chunks.** For experts outside VRAM, the default split depends on how many rows in the chunk use each expert. The CPU handles up to 16 rows per expert. Above that threshold, the GPU handles all rows for that expert. [Code](native/cuda/src/moe_sort.cu)
- **Interrupted answers stay out of the history.** When the server detects a disconnect during streaming, it rolls back to the last committed state, including expert placement. In builds from current source, an immediate, identical retry can reuse the processed prompt if its checkpoint is still in RAM. Neither 0.1.0 ZIP supports this retry optimization. [What survives an interruption](docs/architecture.md#what-survives-an-interruption)

### What we tried and dropped

| Idea | Result | Decision |
|---|---|---|
| Draft tokens with MTP | 1.037× faster, the target was 1.10× | Dropped |
| Predict repeated text from history | 1.006× on a fixture, 0.930× on a task set | Dropped |
| Apply expert swaps after two tokens instead of four | No gain at 128K or 256K | Rejected |
| Load experts on demand for follow-up turns | 0.70 → 0.55 s at 128K, but 4.9% slower at 4K | Opt-in |

These tests predate the first release. [All experiments](docs/experiments/README.md)

## OpenCode

Save this as `opencode.jsonc` in your project root, or merge it into your existing OpenCode 2 configuration. For a 256K server, set `context` to `262144`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwenstein/qwen4-local",
  "providers": {
    "qwenstein": {
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-local": {
          "name": "qwen4-local",
          "limit": { "context": 131072, "output": 4096 },
          "compatibility": { "maxTokensField": "max_tokens" },
          "body": {
            "temperature": 0,
            "chat_template_kwargs": { "enable_thinking": false }
          }
        }
      }
    }
  }
}
```

**Desktop** — Open the project folder containing `opencode.jsonc` in OpenCode Desktop and select `qwen4-local`. The Desktop installer may leave `opencode` off `PATH`. We tested the configuration with the CLI.

**CLI** — Run `opencode` from that folder. If PowerShell cannot find it, use the full path to your installed CLI, for example `& 'C:\Tools\OpenCode\opencode-cli.exe'`. Replace the example path with yours.

This example disables reasoning to leave the 4,096 output tokens for answers and tool calls. [How to enable reasoning](docs/running.md#opencode-2--opencodejsonc)

## Other clients

Set the base URL to `http://127.0.0.1:8080/v1` and the model to `qwen4-local`. Check these settings:

- **`max_tokens`** defaults to 256 and includes reasoning. Raise it, or a reply can end before the visible answer.
- **`reasoning_effort`** defaults to `high`. Use `off`, `low`, `high` or `xhigh`.
- **Sampling is off.** Omit `temperature` or set it to `0`. Other values return an error.
- **Unsupported options.** The server rejects `stop`, `response_format` types other than `text` and `tool_choice` values other than `auto`. It ignores unknown top-level fields such as `seed` and `top_k`.

## Qwenstein Live

Enabling telemetry changes the disk cache key. To keep your existing cache, run these commands in the server shell before starting the server.

```powershell
$env:QWENSTEIN_ENGINE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'Qwenstein\prompt-cache-live'
$env:QWENSTEIN_ENGINE_TELEMETRY_PORT = '8788'
```

Start the server in that shell. Live requires the [source tree](https://github.com/rislanov/qwenstein). In a second shell at the repository root, run `node tools/live/dashboard.mjs web --live` with Node.js 20+ and open [the dashboard](http://127.0.0.1:8787). [Terminal and browser guide](tools/live/README.md)

The screenshot shows simulated data. Run `node tools/live/dashboard.mjs web` to try it without a model.

![Qwenstein Live showing throughput, memory and expert placement during generation](assets/qwenstein-live.png)

## Limitations

- The server supports one local user, text input and the two specified Unsloth UD-Q4_K_M files.
- By default the server caches prompts in RAM and on disk. Cached token IDs can reveal the original text. Keep cache files private. [Cache settings](docs/running.md)
- The 0.1.0 candidate did not pass hardware stability testing. [Hardware checks](tests/stand/README.md)
- Throughput alone cannot predict coding success. In the [OpenCode trials](bench/compare/README.md), we ran five scenarios five times per engine. Qwenstein and llama.cpp each succeeded in **15 of 25 attempts**. Each missed the special rule for `-1` in all ten repository repair attempts.

## Documentation and license

[Server and clients](docs/running.md) · [Architecture](docs/architecture.md) · [Restore KLD references](docs/restore.md) · [Benchmark methodology](bench/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

Qwenstein is [MIT licensed](LICENSE). Inspired by Strata, llama.cpp and RustingStrata. See [third-party notices and model terms](THIRD_PARTY.md).
