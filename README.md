# <img src="assets/pixelstein.png" width="80" height="80" align="absmiddle" alt="" /> Qwenstein 0.1.0

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md) · [Guides](docs/README.md)

**Run Qwen4-35B-A3B locally with a 256K context window on a 12 GB GeForce RTX 40 GPU.**

**Experimental · Windows x64 · ZIP or source** · [MIT](LICENSE)

Qwenstein is a local inference server with an OpenAI-compatible API for one coding agent. Qwen4-35B-A3B uses a mixture of experts (MoE). For each token, the model selects a few specialized networks called experts. Qwenstein keeps the most frequently used experts in VRAM and splits the work between the CPU and GPU.

| RTX 4070 Ti 12 GB · 256K context | Tokens/s |
|---|---:|
| Prompt processing | **1,802** |
| Generation | **68.72** |

Pre-release build, 258,048 input tokens, Core i5-14600KF and 64 GB DDR5. [How we measured throughput](bench/README.md)

[Quick start](#quick-start) · [Connect OpenCode](#opencode) · [Limitations](#limitations)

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

## Why Qwenstein?

| Total time, lower is better | 256K context, five requests | Recorded OpenCode sessions |
|---|---:|---:|
| **Qwenstein** | **136.23 s** | **33.06 s** |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 282.21 s | 58.92 s |
| [Strata](https://github.com/Niko1221/Strata) | 369.15 s | 35.31 s |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | 502.15 s | 43.52 s |

Measured with a pre-release build on an RTX 4070 Ti 12 GB, Core i5-14600KF and 64 GB DDR5. The 256K test ran once. OpenCode times are medians of three replays. Settings and outputs varied by engine. [Full results, limits and a 4K test you can run](bench/README.md)

Qwenstein had the lowest total HTTP time in these OpenCode replays. Strata returned the first fragment after a tool call sooner.

- **Prefix reuse.** In a 128K test we compared Qwenstein before and after it could reuse the cached conversation prefix without a session header. Time to the first meaningful SSE event on the second turn [fell from 49.5 s to 0.2 s](docs/experiments/README.md).
- **Streaming and tool calls.** Use OpenCode or another client that supports OpenAI Chat Completions.
- **Live monitoring.** Track generation speed, memory use and GPU load in the [browser or terminal](#qwenstein-live).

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
- The speed tests above do not measure how well an agent completes coding tasks. In a separate [OpenCode repository task](bench/compare/README.md), neither run produced a passing solution. At 128K, OpenCode blocked an unexpected command and the run stopped before scoring. At 256K, the solution failed hidden tests.

## Documentation and license

[Server and clients](docs/running.md) · [Architecture](docs/architecture.md) · [Restore KLD references](docs/restore.md) · [Benchmark methodology](bench/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

Qwenstein is [MIT licensed](LICENSE). Inspired by Strata, llama.cpp and RustingStrata. See [third-party notices and model terms](THIRD_PARTY.md).
