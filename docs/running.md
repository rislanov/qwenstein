# Running the local server

[English](running.md) · [Русский](running_RU.md) · [Srpski](running_SR.md)

From the repository root after [building](development.md) and [restoring inputs](model.md), run in PowerShell. The last argument covers prompt and output together (normally 4096–262144 IDs, or exactly 524288 for the experiment below).

```powershell
$model = '..\qwenstein-artifacts\252c8a4e'
$first = Join-Path $model 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $model 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
.\target\dist\bin\qwenstein.exe serve $first $second 8080 131072
```

Open the printed `/v1/models` URL in a browser and look for `qwen4-local`, or check in a second shell with `Invoke-RestMethod http://127.0.0.1:8080/v1/models`. Match client limits to server capacity.

The `CPU placement` line shows the Windows processor group, worker count, logical processor IDs and host ID. Within the primary group, the server respects process affinity and default CPU sets. It selects one worker per physical core in the fastest available class, including all cores on a single-class CPU. The host uses a slower core first, then a spare fast core, then an SMT sibling. If no logical processor remains, the server reserves one core for the host. Restart after changing affinity.

The reference machine uses a Core i5-14600KF. Other topologies and small pools are experimental. On a slow CPU, long prompts may hit the GPU wait deadline. Check for timeouts before relying on a reduced worker count.

Build into a fresh directory. Keep the previous build and settings together for rollback.

## OpenCode 2 · `opencode.jsonc`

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

This example uses greedy decoding and turns off reasoning so that all 4,096 output tokens are available for the reply and tool calls. To enable reasoning, remove `chat_template_kwargs` from `body` and keep `temperature` at `0`. The server defaults to `high`. Reasoning counts toward `output`, so increase that limit if replies are cut short. Do not combine `enable_thinking: false` with `reasoning_effort` set to `low`, `high` or `xhigh`.

## Settings and rollback

Set variables before launch. For instance, `$env:QWENSTEIN_ENGINE_CACHE_DIR = '..\cache-check'` isolates cache files. Size limits accept bytes or `M` and `G` suffixes. Use a separate nonzero port in `QWENSTEIN_ENGINE_TELEMETRY_PORT` for Live.

| Setting | Default | When to change it and how to roll back |
|---|---|---|
| `serve SHARD1 SHARD2 PORT CONTEXT` | Required arguments | Set the model files, loopback port and total token capacity. Set client limits to fit. |
| `--adapt 0` | Automatic expert placement | Force static placement. Remove `--adapt 0` to restore automatic selection. |
| `--cpu-workers N` | `auto` | Set a positive upper limit on CPU workers for `serve`, `bench` or `kld`. For example, use `--cpu-workers 4`. Omit the flag or pass `auto` to restore automatic selection. |
| `QWEN_ON_DEMAND` | Off | Set to `1` for experimental on-demand expert loading on eligible warm turns. Unset to roll back. |
| `QWENSTEIN_LIVE_HARDWARE` | On with live telemetry | Set to `0` before launch to disable the shared Windows CPU, GPU, PCIe and disk sampler. [Measurement scope](../tools/live/README.md#windows-host-counters) |
| `QWENSTEIN_ENGINE_GEOMETRY` | Automatic by GPU and context size | Use `floating` only on cards with 12 GB or more and outside 512K. See the test overrides below. |
| `QWENSTEIN_ENGINE_AUTO_VRAM` | On for eligible 16/24 GB configurations | Set `0` for the original budgets or `1` for explicit opt-in. Unset to restore automatic selection. |
| `QWENSTEIN_ENGINE_PREFILL_RETRY` | Enabled | Use `0` to diagnose a delayed CPU job without chunk retry. Unset to restore retry. |
| `QWENSTEIN_ENGINE_BARE_BOOLEAN` | `1` | Use `0` for strict parsing of boolean tool arguments. Set `1` to restore compatible parsing. |
| `QWENSTEIN_ENGINE_CACHE_RAM` | Minimum of 16 GiB, 25% of RAM and RAM minus GGUF size minus 16 GiB. A zero result from the formula gives a 512 MiB active-session and shared-prefix cache. | Set a limit to fit available RAM, or `0` to disable this tier. Unset to restore the formula. The server pauses RAM cache reuse under system memory pressure. |
| `QWENSTEIN_ENGINE_CACHE_DISK` | Minimum of 32 GiB and 10% of the volume's free space at startup | Set a custom cap or `0` to disable disk. Unset to restore the default. |
| `QWENSTEIN_ENGINE_CACHE_DIR` | `%LOCALAPPDATA%\Qwenstein\prompt-cache` | Set a dedicated directory for isolated runs, or unset to return to the default. |
| `QWENSTEIN_ENGINE_CACHE_IDLE_SAVE` | `0` | Try `30` seconds with disk caching to save after idle and preload on the next start. Set `0` to turn both off. |
| `QWENSTEIN_ENGINE_AGENT_API` | `0` | Use `1` for experimental Responses and Messages. Set `0` to disable them. |
| `QWENSTEIN_ENGINE_REPLAY_IDS` | Off | Use `1` to log the generated-ID digest for session replay. Unset after capture. |
| `QWENSTEIN_ENGINE_PREFILL_CPU_TIME` | Off | Use `1` for CPU timing in a diagnostic run. Unset before measuring production timings. |

The build sets `QWENSTEIN_ENGINE_LIB_DIR` and `QWENSTEIN_GGML_LIB_DIR`.

### Experimental 8 GB profile

Build from source for an 8 GB RTX 30 (SM 8.6) or RTX 40 (SM 8.9). Leave `QWENSTEIN_ENGINE_GEOMETRY` unset. Set the server and client to `131072` tokens for 128K, including the chat template, tool definitions and reply. The server rejects a larger window at startup.

After CUDA workspace setup the server tries Primary first. It switches to Fallback if free VRAM is too low or the primary allocation fails its memory checks. Both keep the requested context. If neither fits, close other GPU applications and restart. The `info` reading precedes workspace allocation.

| `geometry.level` | Free VRAM after setup | `prefill_chunk` at 128K |
|---|---:|---:|
| `primary` | 6656 MiB | 4096 |
| `fallback` | 6144 MiB | 2048 |

At 64K both modes use 4096-token chunks. In `server policy`, check that `geometry.profile` is `8gb`. Inspect `geometry.level`, `geometry.reason`, `prefill_chunk` and `slots_per_pool` to confirm the selection.

Tests used a 12 GB RTX 4070 Ti with constrained budgets. Physical 8 GB validation is pending in [#32](https://github.com/rislanov/qwenstein/issues/32). At 4K, Primary matched 5550 of 5952 top tokens in the diagnostic Quick check, three below the minimum. Both budgets passed the diagnostic Full check.

### Experimental 512K window

Build the executable and backend DLL together from the same revision. Use an SM86 or SM89 GPU with at least 16 GB of VRAM. At 512K, Auto VRAM defaults to on for 24 GB cards. The 16 GB budget stays unchanged. This build does not support RTX 50.

On an RTX 4070 Ti with 12 GB, the server [rejected 512K, and a separate manual launch at 128K succeeded](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8181282519). Separate [component tests](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8189106035) verified sparse attention at the last four positions and restored 5,760 MiB of history on the GPU without loading the model. Full 512K inference on 16, 24 and 32 GB cards remains unverified.

Leave `QWENSTEIN_ENGINE_GEOMETRY` unset. Use a separate cache directory. Set the final server argument and client `limit.context` to exactly `524288`. With `limit.output` set to `32768`, the remaining 491,520 tokens include the chat template and tool definitions. A full KV and index history alone takes 5,760 MiB per snapshot. Check `QWENSTEIN_ENGINE_CACHE_RAM` before relying on full-session reuse.

With automatic VRAM expansion disabled, check `geometry.profile` for `512k` and `geometry.level` for `primary` or `fallback`. After CUDA setup, the server checks for about 14,585 MiB of free VRAM for Primary or 14,073 MiB for Fallback. If neither budget fits, startup fails. The server never shortens the requested window. The bundled profile enables automatic fitted placement. A custom profile or `--adapt 0` uses static placement with the same memory checks. This replaces the previous unqualified floating behavior at exactly 512K. The server rejects `floating`, compact overrides and insufficient memory at this size. To roll back, restart with the previous cache directory and restore the previous limit on both sides.

### Experimental automatic VRAM use

Build from source. On supported SM86 and SM89 GPUs, the server automatically tries to keep more experts in VRAM for the contexts below. Use the bundled profile, leave `QWENSTEIN_ENGINE_GEOMETRY` unset and omit `--adapt 0`. Choose the same context on the server and client. The server never selects 512K for you.

| GPU class | Eligible context sizes |
|---|---|
| 16 GB | 128K and 256K |
| 24 GB | 128K, 256K and 512K |

CUDA must report total VRAM within ±256 MiB of 16 or 24 GiB for automatic selection. Other sizes, including 8 and 12 GB, keep their previous defaults. Setting `QWENSTEIN_ENGINE_AUTO_VRAM=1` also allows eligible intermediate and larger cards to use the existing 16 or 24 GB limits. All memory checks still apply.

After CUDA setup the server chooses a fixed budget in 512 MiB steps and checks available memory again after allocation. It can fall back to the original plan or refuse startup. It never shrinks your context.

Check the server log for `geometry.expanded` set to `true` and `geometry.ranking` set to `embedded:expanded-v1.qprof`. The executable contains the full ranking of 10,240 experts and preserves the original first 3,642 entries. The expanded ranking is independent of the working directory. Keep the original `profiles/default.qprof` in place for disk caching. A missing or false `geometry.expanded` means the original budget applies. Check `geometry.plan_id` and `geometry.reason` for the selection, `expert_budget_bytes` for the expert budget and `geometry.initial_resident_experts` for the count after reserving adaptive slots.

Changing placement can start a cold cache and change generated tokens. [Long-session replay](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8200320525) measured static expert coverage. Speed and memory use on physical 16 GB and 24 GB cards remain unverified.

If startup fails or the server slows down, set `$env:QWENSTEIN_ENGINE_AUTO_VRAM = '0'` and restart to use the original budgets. To restore the default, run `Remove-Item Env:QWENSTEIN_ENGINE_AUTO_VRAM -ErrorAction SilentlyContinue` and restart.

### Testing on a card with 12 GB or more

To test on a larger card, set `$env:QWENSTEIN_ENGINE_GEOMETRY = '8gb'` before launch. Use `8gb-fallback` to force the lower budget or `fixed-4k` for the standard budget with 4096-token chunks. Use a separate cache directory for each run. Remove the variable and restart to restore automatic selection.

Check `geometry.level`, `slots_per_pool` and `fitted` in `server policy`. If the primary pools do not fit, the server tries smaller pools (`fallback`). A smaller context alone cannot bypass the free VRAM threshold for `fixed`. [Check the available memory](#startup-troubleshooting). Automatic selection of fitted mode requires the bundled profile and at least 700 MiB of free VRAM after loading.

## Keeping disk cache entries

**At startup the server deletes incompatible `.qwc` files in the selected directory.** Use a separate `QWENSTEIN_ENGINE_CACHE_DIR` for each configuration. To preserve a session for diagnosis, stop the server and copy the directory before trying other settings.

The cache key depends on the build (including the backend DLL), model weights, profile, context size, placement mode and memory geometry. Even with the same settings, less free VRAM can switch the server from `primary` to `fallback` and change the key.

The cache uses the resolved plan and expert order. The raw `QWENSTEIN_ENGINE_AUTO_VRAM` value is excluded from the key, along with `QWENSTEIN_ENGINE_CACHE_*` and `QWENSTEIN_ENGINE_LIB_DIR`. Other `QWENSTEIN_ENGINE_*` settings, including `QWENSTEIN_ENGINE_TELEMETRY_PORT` for Live, still affect the key.

Token IDs in the cache can reveal prompt text. Keep these files out of bug reports. To disable disk caching, set `$env:QWENSTEIN_ENGINE_CACHE_DISK = '0'` before launch. Existing files remain on disk.

## Restart check

With disk enabled, make a tool call, press Ctrl+C and wait for exit. Restart the same build with the same `serve` arguments, profile, cache directory and `QWENSTEIN_ENGINE_*` settings. In `server policy`, check that `fitted`, `geometry.level`, `slots_per_pool` and `arena_bytes` match the previous run. Continue with the tool result. `X-Qwenstein-Session` is optional. Check `cache_source`, `cached_ids` and `new_ids` in `request timing`. For streaming, `ttft_s` measures the first meaningful event. For JSON it includes the entire reply.

If results diverge, keep logs and cache for diagnosis. Restore the last verified binaries, DLLs and profile with a fresh cache directory. Repeat the model and restart checks.

## Startup troubleshooting

Run `.\target\dist\bin\qwenstein.exe info` before downloading the model. The first two lines have this format.

```text
<GPU name> sm_89
<free> MiB free / <total> MiB total VRAM
```

If startup or the first request fails, look for the full error in the server console.

| Symptom | What to check |
|---|---|
| A DLL is missing | Keep `target\dist\bin` intact. Check `CUDA_PATH` and rebuild with the [required tools](development.md). |
| `Unsupported GPU`, `check CUDA device: backend status 3`, `open device arena: backend status 3` | CUDA failed. Check the driver and run `info`. Expect `sm_89` on RTX 40 or `sm_86` on RTX 30 with the experimental ZIP. The minimum is 8 GB for this experimental source build and 12 GB for the earlier ZIPs. |
| `CPU pool needs at least two available logical processors` | Allow at least two logical processors in the same primary group. Check the process affinity mask and CPU sets, then run `info` again. |
| `pin CPU worker` / `pin graph host outside the worker set` | If affinity changed, restart the server. Rebuild the executable and backend DLL together. |
| `open device arena: backend status 2` | Memory allocation failed. Close other GPU applications and rerun `info`. On 12 GB cards aim for about 10 GiB free. For 8 GB see the profile above. |
| First start appears to stall | ZIP 0.1.0 can verify silently after `CPU placement`. In builds from these sources, the terminal shows bytes per shard on stderr. Redirected logs show only start and result lines or a cache hit. Wait for the listening address. If a hash fails, [check the files](model.md). |

**12 GB and larger cards, except at 512K.** To size the GPU allocation from available memory, set `$env:QWENSTEIN_ENGINE_GEOMETRY = 'floating'` in the server shell and restart the server. If allocation still fails, try a smaller context and lower the client limit to match. Remove `QWENSTEIN_ENGINE_GEOMETRY` and restart to restore automatic selection.
