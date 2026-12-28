# Measuring Qwenstein

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

## Native 4K timing check

After the [Windows build](../README.md#quick-start), stop the server and run from the repository root. Set `$ModelDir` to your existing GGUF directory. The first command verifies both shards offline. Add `--fetch` only if a file is missing.

~~~powershell
$ModelDir = '..\qwenstein-artifacts\252c8a4e'
python -I -B bench/quick.py prepare --model-dir $ModelDir
if ($LASTEXITCODE) { throw 'Model verification failed' }
$first  = Join-Path $ModelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $ModelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
.\target\dist\bin\qwenstein.exe bench $first $second tests/fixtures/fixture_4k.json --repeats 2
~~~

The bundled fixture uses 3,584 prompt tokens in a 4K window. The command measures Qwenstein prefill, decode and warm latency.

## Historical measurements

These pre-release measurements used Windows, an RTX 4070 Ti 12 GB, a Core i5-14600KF and 64 GB DDR5. They predate 0.1.0. The tables preserve aggregate results. Exact build versions and raw session logs are unavailable in this source distribution.

All four engines answered all five requests correctly in the 256K run. The elapsed time reduction against llama.cpp was `1 − 136.23 / 282.21 ≈ 52%` in that run.

| Engine · seconds, lower is better | 128K | 256K | OpenCode |
|---|---:|---:|---:|
| **Qwenstein** | **69.41** | **136.23** | **33.06** |
| llama.cpp | 146.22 | 282.21 | 58.92 |
| Strata | 179.90 | 369.15 | 35.31 |
| RustingStrata | 230.54 | 502.15 | 43.52 |

Times include HTTP streaming and exclude server startup. Settings and outputs varied by engine. We ran each context size once, starting with 110,164 and 220,165 input tokens respectively. The OpenCode column shows the median total HTTP time across three replays of recorded sessions.

### Prefill and generation

Separate Qwenstein runs measured throughput. The 256K run processed 258,048 input tokens. Prompts, output lengths and settings varied across engines, so these phase rates cover Qwenstein alone.

| Tokens/s | Qwenstein |
|---|---:|
| Prefill · 128K | **1896** |
| Prefill · 256K | **1802** |
| Decode · 128K | **75.38** |
| Decode · 256K | **68.72** |

Session replays measure response time. In a separate [OpenCode repository task](compare/README.md), the 128K run stopped before scoring and the 256K solution failed hidden tests.

[Experiment results](../docs/experiments/README.md)

## Preliminary diagnostic

With Python 3.12 and GitHub CLI, [Quick](quick.py) checks releases for four engines. Only the unscored llama.cpp probe is implemented. It requires Windows, an idle RTX 4070 Ti 12 GB and a trusted CUDA build of `llama-server.exe` from the latest stable tag. The probe uses one slot, 128K context, Q8_0 KV and six CPU threads.

Set `$ModelDir` to the existing directory with both original GGUF filenames. Set `$Server` to the executable, `$Sha256` to its pinned digest and `$RunDir` to a new private directory outside Git. Use the probe only on an idle, authorized stand.

Run `python -I -B bench/quick.py devices` locally to list cards. Keep the output private. To select a card, pass `--gpu-uuid $GpuUuid` to both `plan` and `probe` with its full UUID. Quick selects automatically only when exactly one card meets the model and VRAM checks. Utilization above 10% blocks the selected card.

~~~powershell
python -I -B bench/quick.py plan --model-dir $ModelDir
python -I -B bench/quick.py prepare --model-dir $ModelDir
python -I -B bench/quick.py probe --model-dir $ModelDir --server $Server --server-sha256 $Sha256 --out $RunDir
python -I -B bench/quick.py report $RunDir
~~~

Quick restricts the server to the selected UUID, checks its logged PCI address and CUDA model buffer, and samples that card during each request. The report shows device-wide peak VRAM use and the negotiated PCIe generation and width at peak observed utilization. Each request must have a sample above 10% utilization and verified placement. Keep each card and configuration in separate private run directories. After hardware changes, repeat A/A calibration on the reference card with the same build and inputs before comparing results. This diagnostic alone does not calibrate the stand.

Use `plan --offline` to skip GitHub. Without `--model-dir`, the runner checks `QWENSTEIN_SHARD_1` and `QWENSTEIN_SHARD_2` or the locked workspace paths. Only `prepare --fetch` downloads missing shards. It preserves existing files and stops on mismatches. If publishing a verified shard fails, repeat `prepare --fetch` to reuse the verified `.gguf.partial` file.

For shared builds, keep the llama.cpp and GGML DLLs, including `ggml-cuda.dll`, beside `llama-server.exe`. The probe verifies the executable against `$Sha256`. It records DLL hashes in `report` for manual comparison with the trusted build.

The probe sends the same development prompt twice, checks 4,096 input tokens, zero cached tokens and 128 output tokens, and records time to first visible text. Output is private and marked `scoreable: false`. No scores or profiles are published.

## Reading diagnostic output

Before the first stable release, an online Quick plan can report a missing release. `plan --offline` skips the lookup. The unscored external probe checks its reference hardware.

`ubench pcie` and the P-only DDR row report `not_measured`. Mixed-core DDR rows contain measurements. In `bench --profile`, `sol_reference` identifies the fixed bandwidth model behind `sol_ms` and `sol_ratio`. Only `phases_ms` is timed locally.

For a synthetic depth of 16K, use `--synthetic-depth 16384 --capacity 20480 --heldout-routes FILE`. The route file is required at every synthetic depth, even though the CLI help shows it in brackets. Set capacity to the depth plus 4,096 tokens.

For synthetic depth tests, `h_model` estimates the fraction of routes served from VRAM with the fitted static profile. `modeled_hit_rate_loss` is the original profile’s hit rate minus `h_model` on the same routes. The server does not read a route file for these estimates.

[Paired measurements](../tests/performance/README.md)
