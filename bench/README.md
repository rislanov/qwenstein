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

## Public HTTP benchmark

For a confirmed full cancellation retry, all prompt IDs come from active RAM and there is no prefill. The rate is undefined (JSON null, empty CSV cell, n/a in the report). Cold and warm cases still require measured prefill. The standard system-prefix retry keeps its 28-ID suffix. For a long user message, see [the exact retry test](../tests/http/cancel_retry.py).

Use a clean Windows checkout, the matching source build with `target/dist/package-inputs.json`, the verified model directory above and a single supported GPU reported by `nvidia-smi`. The repeated text is synthetic and should not be compared with the historical table. Use a fresh output directory each time. Run the 4K smoke test first. The second command adds 128K and 256K. The last two commands also work offline without model files. The warm continuation has a 16-token limit. For hosts with multiple GPUs, see [#25](https://github.com/rislanov/qwenstein/issues/25).

~~~powershell
python -I -B bench/public_bench.py run ../smoke --model-dir $ModelDir
python -I -B bench/public_bench.py run ../full --model-dir $ModelDir --full --repeats 3
python -I -B bench/public_bench.py report ../full/public
python -I -B bench/public_bench.py fixtures ../requests
~~~

The generator writes deterministic request bodies and prints SHA-256 digests. Each depth starts with one excluded pair (repeat 0). Every pair uses a fresh server with disk caching off. Greedy decoding with thinking disabled must return 64 repetitions of `blue` in 64 tokens. The warm request extends a fixed transcript with a synthetic tool result and must return `ORCHID` with prefix reuse. The runner records actual prompt, cached and generated counts. A separate fresh server disconnects after first content and retries the same request only after confirmed interruption. This [retry diagnostic](https://github.com/rislanov/qwenstein/issues/12) does not qualify stability.

Server timings cover new IDs during prefill and committed steps during decode. `first_token_s` ends at the first engine ID. `visible_s` and `wall_s` run from client start to first content and `[DONE]`. `s_per_token` divides decode time by the number of output tokens after the first. System RAM and device VRAM peaks are sampled during HTTP at a target interval of 500 ms. Missing samples yield `n/a`. The timeout defaults to 1,800 seconds per launch or turn.

The CSV records the cache source. A warm turn requires a passing cold turn. The report excludes mixed placements and incompatible token counts or cache sources within a workload. Decode time includes the final committed stop step when present. To flag a known failure for this build, add `--failed-check kld`, `--failed-check regression` or `--failed-check paired` to `run`. The report lists these failures and exits nonzero. Missing evidence stays unverified. Repetitions alone do not constitute paired measurements.

Only share the reviewed `public` folder. Keep sibling logs and HTTP captures private. `manifest.json` pins inputs and settings, `attempts.jsonl` records outcomes, and `report` regenerates `attempts.csv` and `summary.md`. A nonzero exit flags exceptions including incomplete runs. Inspect all rows before comparing placements. Collect A/A noise on hardware separately. [Paired checks](../tests/performance/README.md) and [KLD](../tests/quality/kld/README.md) remain required for qualification.

### Complete A/A calibration

Regenerate the [new results](aa/current/noise.csv) offline. The [schedule](aa/current/schedule.json) fixes the measured revision, order AB, BA, AB, exclusions and statistic. Use the full command above with `--repeats 1` in six fresh directories. All 90 rows passed, including 18 separate cancellation retries. The maximum symmetric difference in cold decode throughput was 0.10%, 0.66% and 3.75% at 4K, 128K and 256K. Three pairs give a descriptive range only.

The earlier 256K failure hit the CPU job deadline twice during a burst of slow jobs. The underlying stall remains unexplained. Neither the server deadline nor the 1800 s request limit changed. Check `cpu_timeouts`, `prefill_retries` and `interrupted_prefill_retries` for terminal and recovered attempts. Treat a warm turn with one or two samples at 500 ms as a snapshot. No samples means no peak. The [quality record](aa/current/quality.json) ties separate KLD and regression runs to this binary and inputs. The offline report cannot authenticate private evidence and leaves qualification unverified.

~~~sh
python -I -B bench/aa/noise.py ../completeAA --current
~~~

### Earlier A/A sample

Rebuild the [six public bundles](aa/noise.csv) offline in a fresh output directory. The command writes one CSV and Markdown report per half and a combined `noise.csv`.

~~~sh
python -I -B bench/aa/noise.py ../aaReport
~~~

The RTX 4070 Ti ran commit `a0793acd98330a432a5a83ff176a80248545a890` on both sides. This version did not record internal prefill retries on successful requests. New runs mark recovered requests as `prefill_recovered` and exclude them from aggregates. A single memory sample can miss the peak. Three pairs ran in order AB, BA, AB using `--full --repeats 1` per half and the default timeout. Exclude repeat zero and the separate retry diagnostic. Require successful warmups, matching placement, cache source, token counts and output hashes. No replacement runs. Noise is the maximum of max(B/A, A/B) − 1 across three complete pairs. This descriptive series does not qualify the separate paired regression workloads.

Of 90 records, 88 passed. At 256K in 3a the CPU exceeded its prefill deadline twice, including the internal retry. The cold request failed and its warm continuation was skipped. The report retains the successful 3b observations but computes only descriptive ranges and medians over the two complete pairs (n = 4), without a noise verdict. All 18 cancellation retries passed. These diagnostics do not establish long-session stability.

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

~~~powershell
python -I -B bench/quick.py plan --model-dir $ModelDir
python -I -B bench/quick.py prepare --model-dir $ModelDir
python -I -B bench/quick.py probe --model-dir $ModelDir --server $Server --server-sha256 $Sha256 --out $RunDir
python -I -B bench/quick.py report $RunDir
~~~

Use `plan --offline` to skip GitHub. Without `--model-dir`, the runner checks `QWENSTEIN_SHARD_1` and `QWENSTEIN_SHARD_2` or the locked workspace paths. Only `prepare --fetch` downloads missing shards. It preserves existing files and stops on mismatches. If publishing a verified shard fails, repeat `prepare --fetch` to reuse the verified `.gguf.partial` file.

For shared builds, keep the llama.cpp and GGML DLLs, including `ggml-cuda.dll`, beside `llama-server.exe`. The probe verifies the executable against `$Sha256`. It records DLL hashes in `report` for manual comparison with the trusted build.

The probe sends the same development prompt twice, checks 4,096 input tokens, zero cached tokens and 128 output tokens, and records time to first visible text. Output is private and marked `scoreable: false`. Inspect the server log for actual placement. No scores or profiles are published.

## Reading diagnostic output

Before the first stable release, an online Quick plan can report a missing release. `plan --offline` skips the lookup. The unscored external probe checks its reference hardware.

`ubench pcie` and the P-only DDR row report `not_measured`. Mixed-core DDR rows contain measurements. In `bench --profile`, `sol_reference` identifies the fixed bandwidth model behind `sol_ms` and `sol_ratio`. Only `phases_ms` is timed locally.

For a synthetic depth of 16K, use `--synthetic-depth 16384 --capacity 20480 --heldout-routes FILE`. The route file is required at every synthetic depth, even though the CLI help shows it in brackets. Set capacity to the depth plus 4,096 tokens.

For synthetic depth tests, `h_model` estimates the fraction of routes served from VRAM with the fitted static profile. `modeled_hit_rate_loss` is the original profile’s hit rate minus `h_model` on the same routes. The server does not read a route file for these estimates.

[Paired measurements](../tests/performance/README.md)
