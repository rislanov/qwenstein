# OpenCode regression on Qwenstein

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

The [Quick diagnostic](../quick.py) uses the local server launcher. This directory also contains loopback replay, timing, scheduling and tool-call tests. Historical recordings, build registrations and the scoring driver are kept separately.

## Verified patches per hour

Run from the repository root with Python 3.12. The first command grades known good and bad patches in fresh folders. Times in this demo are synthetic. The second regenerates `summary.md` offline from `manifest.json` and `attempts.jsonl`.

~~~sh
python -I -B bench/compare/patches.py demo ../controls
python -I -B bench/compare/patches.py report ../controls
~~~

For live trials, prepare a private `../engines.json` with trusted absolute paths. Replace the placeholders in angle brackets and check both server commands on the same GPU. Keep the brace placeholders. Pin matching builds, model, KV format and placement per [#27](https://github.com/rislanov/qwenstein/issues/27). The example arguments need hardware validation.

~~~json
{
  "repeats": 2,
  "opencode": "<OpenCode>",
  "gguf": ["<shard1>", "<shard2>"],
  "qwenstein": ["<Qwenstein>", "serve", "{first}", "{second}", "{port}", "{capacity}"],
  "llama.cpp": ["<llama-server>", "--host", "127.0.0.1", "--port", "{port}", "--alias", "qwen4-local", "--model", "{first}", "--ctx-size", "{capacity}", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
}
~~~

Use OpenCode 2 with `--standalone run`. Version 1.19.6 fails preflight. Check the client against a mock provider before registration. Use fresh directories outside the checkout.

~~~sh
python -I -B bench/compare/patches.py preflight ../client --config ../engines.json
python -I -B bench/compare/patches.py register ../trials --config ../engines.json
python -I -B bench/compare/patches.py run ../trials --config ../engines.json
python -I -B bench/compare/patches.py report ../trials
~~~

Registration freezes file hashes, budgets and order. Each repeat reverses engine order. Each attempt starts a server, isolated client and workspace. Use an isolated test machine. File permissions and the restricted Python checker do not provide OS isolation. The client must reproduce the failure, edit allowed files, pass visible checks and continue after a tool result. Hidden cases run separately. Tasks cover a unit test, a build log, two files and a generated archive with rules at the start, middle and end. For the [repository task](https://github.com/rislanov/qwenstein/issues/13), 128K and 256K mean capacity. Inspect actual prompt counts separately.

Schema 1. Only publish the three report files after review. Keep `private/`, config and cancellation output local. Every attempt counts, including server startup, grading, shutdown and failures. Zero solves leave time per patch undefined. Incomplete series have no aggregate rates. Post-tool latency runs from request receipt to first content or tool call. Missing counters show as `n/a`. Replay requires explicit `usage.prompt_tokens_details.replayed_tokens`. Missing completion counts prevent a solved verdict. Keep HTTP replay timings separate.

For a separate [cancellation diagnostic](https://github.com/rislanov/qwenstein/issues/12) against a running server, close the stream after the first visible content and retry the same request. Inspect `retry.json` and server logs for actual cancellation and restoration. Repeat at 262144 in a new directory. This checks transport only.

~~~sh
python -I -B bench/compare/patches.py cancel ../retry --port 8080 --capacity 131072
~~~

### Isolated Windows trials (schema 2)

Qwenstein `cb66a18ba2ba4e66b9e9491c90e527d0b60f2145` · llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` · OpenCode 2.7.0 · RTX 4070 Ti 12 GB · Q8_0 · AB BA AB BA AB.

Use a dedicated WSL2 test installation with the distribution name below unused. From the checkout root, build the root filesystem from the two verified archives. Compare installed versions to [the package list](patch-current/packages.txt). Alpine mirrors can change. Each job verifies the client binary and uses a fresh temporary directory, PID, mount and network namespaces, an unprivileged user, no Windows drives or interop and a loopback relay limited to the local model API. Only public project files and client settings enter the workspace. Keep the host isolated as well.

~~~powershell
curl.exe -fLsS -o ../alpine.tar.gz https://dl-cdn.alpinelinux.org/alpine/v3.22/releases/x86_64/alpine-minirootfs-3.22.8-x86_64.tar.gz
curl.exe -fLsS -o ../oc.tar.gz https://github.com/anomalyco/opencode/releases/download/v2.7.0/opencode-linux-x64-musl.tar.gz
python -I -B bench/compare/wsl/rootfs.py ../alpine.tar.gz ../oc.tar.gz ../rootfs.tar
wsl --import QwensteinBench29 ../wsl29 ../rootfs.tar --version 2
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk add --no-cache python3 bash libstdc++ libgcc util-linux iproute2 ca-certificates git && opencode --version && python --version'
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk info -v | sort'
(Resolve-Path bench/compare/wsl/bridge.py).Path
~~~

Set `opencode` to the absolute path printed above, use five repeats and append `"-lv", "4"` to the single-slot llama.cpp arguments above. Run preflight, register and run in that order. Registration pins the launcher, client and sources. To repeat the automatic candidate export use `python -I -B bench/compare/patches.py export ../trials`. Review every candidate before publication. Interrupted runs retain a partial report and skip automatic export. For independent verification use only the published bundle.

~~~powershell
Copy-Item -Recurse bench/compare/patch-current ../copy29
python -I -B bench/compare/patches.py report ../copy29
python -I -B bench/compare/patches.py regrade ../copy29
(Get-FileHash ../copy29/summary.md).Hash -eq (Get-FileHash bench/compare/patch-current/summary.md).Hash
~~~

Each patch digest covers compact sorted JSON mapping editable filenames to SHA-256 of the original UTF-8 bytes. Regrading checks completeness and runs the hidden checks in new directories. The client receives inline history labels explicitly identified as such, with unchanged permissions. [GPU observations](patch-current/checks.csv) match server processes to a single device at two-second intervals. The [cancel controls](patch-current/cancel.json) disconnected on first visible content and retried identical bodies at both capacities on both engines. All four retries completed outside scoring.

[All 50 candidates](patch-current/summary.md) reached grading. Each engine solved 15/25, with ten failed repository cases that missed the special rule for −1. Only Qwenstein preserved the reserve in all ten. All four cancellation retries reached the 512-token limit, verifying transport only. No denials, tool errors or timeouts. Including failures, Qwenstein produced 36.91 verified patches/hour and llama.cpp 14.28. Compare costs only within each setup. Six false strict flags are rendered differently. Initial repository prompts used 89,541/176,917 and 89,511/176,887 tokens respectively. Keep [fixed replay timings](../README.md) separate.

Neither server supplies a direct replay count here. With a cold start, every following cache hit matched the entire previous evaluated frontier, proving zero repeated prefix evaluation across 205 continuations. Qwenstein timing records match request IDs and prompt plus decode steps. Single-slot llama.cpp logs match task starts and releases, with one final sampled token still unevaluated. Shorter hits or missing evidence leave replay undefined. Uncached equals prompt minus cached. Post-tool p95 uses nearest rank.

### Earlier Windows run (schema 1)

[50 live attempts](patch-sample/summary.md) used the same RTX 4070 Ti 12 GB, the pinned GGUF shards, Q8_0 KV and five repeats (AB BA AB BA AB). Both engines passed the three shorter tasks five times each. Neither produced a verified repository repair. Qwenstein hit permission denials at 128K and failed hidden cases at 256K. llama.cpp hit denials at both depths. A denial can invalidate a trajectory even if a later visible test passes. Budget and permission interruptions count in the denominator. Tool errors count CLI error events. A failing test can still be a completed shell action. The tool limit is checked from history and during grading. The proxy checks output budgets before forwarding and requires temperature zero and thinking off.

The unmodified client request renders differently. Qwenstein retained six false strict flags that llama.cpp omitted. Initial repository inputs were 89514/176890 and 89484/176860 tokens respectively. Compare each cost only within its recorded setup. There is no paired speed verdict or explicit replay count. The first interrupted pilot (three unscored records and one interrupted in progress) exposed Linux absolute paths rejected by Windows. The final series used a fresh registration with identical order and budgets. Its launcher mapped only the exact guest project directory and known project files to relative paths for grading.

The source revisions and hashes below identify this run. The registered OpenCode hash identifies the private launcher. It ran OpenCode 2.7.0 as an unprivileged user in a fresh WSL2 mount, PID and network namespace, with no Windows drives, a temporary workspace and a loopback relay. The launcher is external. For offline regeneration copy manifest.json and attempts.jsonl from patch-sample to a new folder and run the report command there.

- Qwenstein `2acda54d26c417f44aaa28ce2bb5970cc5d33176`
- llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` (CUDA SM 89, `-lv 4`)
- OpenCode linux-x64-musl SHA-256 `a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544`

Regrade the 35 submitted patches offline using the six distinct candidate sets in `patch-sample/candidates.json`. The 15 permission interruptions never reached hidden grading. The separately reviewed candidates reproduce the grades. The attempt records have no patch hashes to confirm byte identity.

~~~sh
python -I -B -m unittest discover -s bench/compare -p test_patches.py -k regrade_sample
~~~

## Offline tests

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## OpenCode repository task

The agent had to fix the page allocator in `solution.py` using rules scattered through a long project history. It had to reproduce the failure, edit only that file and rerun the check. At 128K, OpenCode blocked an unexpected command before scoring. At 256K, the proposed fix failed the hidden tests. The session replay timings in the [benchmark results](../README.md) measure a different workload.

The offline tests above use a fixture client. To run [the task harness](live.py) with OpenCode, pass the path to the executable as `opencode=...` to both `preflight` and `run`. Both return `UNSUPPORTED` if the path is missing or does not point to a file. Preflight checks the client against a mock provider. Only `run` forwards requests to the local server.

## Optional Strata probes

These are unscored checks for Windows x64 with one RTX 4070 Ti 12 GB. Run each engine separately. The revisions below identify the source used to check launch options. See the [single-run observations](strata-sample.csv) for each tested capacity.

Build [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/6204c2edd0159ebd983fb3fbc692f23f9556945d) with CUDA or follow the [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) GGUF guide for the native executable, Windows Python virtual environment, Qwen4 tokenizer directory, trunk, pack and expert profile. Use the original two pinned shards in the model directory to prepare Strata’s artifacts. Its server starts with `--engine strata --offline`, INT8 KV and MTP disabled. RustingStrata uses `serve --gpu --kv q8 --mtp 0`. Keep the selected engine’s settings only. The fixture command in [#26](https://github.com/rislanov/qwenstein/issues/26) is required for real runs. Use absolute paths outside Git and the matching cold/warm JSON. Change both capacity and fixture for another depth.

~~~powershell
$root = (Resolve-Path ..\external).Path
python -I -B bench/public_bench.py fixtures "$root\fixtures"
$cfg = @{
    engine = "rustingstrata"
    revision = "6204c2edd0159ebd983fb3fbc692f23f9556945d"
    exe = "$root\rust-bin\rustingstrata.exe"
    capacity = 4096
    fixture = "$root\fixtures\4096.json"
    model_dir = "$root\model"
}
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\rust.json"
$cfg += @{
    python = "$root\venv\Scripts\python.exe"
    server = "$root\Strata\terminal\serve\server.py"
    trunk = "$root\trunk40.gguf"
    pack = "$root\pack-trunk40"
    profile = "$root\expert-profile.bin"
    tokenizer = "$root\tokenizer"
}
$cfg.engine = "strata"
$cfg.revision = "464a7bde8c67caf98a65a971fa8bc9856720941c"
$cfg.exe = "$root\strata-bin\strata.exe"
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\strata.json"
python -I -B bench/compare/strata.py pin "$root\rust.json" "$root\rust.pin"
python -I -B bench/compare/strata.py run "$root\rust.pin" "PASTE_PIN_SHA256" "$root\rust-run-1" --timeout 900
~~~

Replace `PASTE_PIN_SHA256` with the digest printed by `pin`. For Strata use `strata.json`, `strata.pin` and a fresh output directory. Inspect the private pin for the exact command and hashes. Freeze its digest separately. Create a new pin for any change. Each run starts a new server with a private home and a shared cache for the two turns. The default timeout is 600 seconds each for startup and replay.

Keep the pin and run directory private. The public files are `probe.json`, `manifest.json`, `attempts.jsonl` and `attempts.csv`. The last two use #26 columns with a whole-probe status and nulls for missing metrics. The separate schema prevents pooling with Qwenstein. Each prompt and warm cache must reach capacity minus 768. RustingStrata must log `loaded qwen4-local` after kernel compilation. Check both the exit code and `probe.json`. New probes share the Quick lock, reject GPU utilization above 10% at startup and mark module collection errors as incomplete. The sample predates these checks. A missing usage counter remains null. The command returns nonzero for failed or incomplete checks, missing or ambiguous GPU evidence, or lack of observed process release. Compare `private-gpus.json` locally across arms and verify actual placement and free VRAM separately. Confirm the provenance of derived weights, tokenizer, rendered token IDs and KV format on the reference machine before any [paired comparison](https://github.com/rislanov/qwenstein/issues/27). A completed probe cannot enter a speed ratio.

Reference builds used CUDA 13.1, SM 89, Python 3.12, one worker and a 900 s timeout. Run the build commands in the respective upstream checkout. Strata used a uniform 40 × 256 profile, the tokenizer extracted from the first shard and a split trunk packed with `--compat-bf16`. This conversion rounded 302 tensors. Equality of weights and KV is unproven. The DLL directory digest does not cover every module loaded via PATH.

Stage each executable with its two runtime DLLs listed below. Set `$first` to the first pinned shard. Run the Strata steps from its checkout.

~~~powershell
# RustingStrata: nvrtc-builtins64_131.dll, nvrtc64_130_0.dll
cargo build --locked --release --bin rustingstrata
# Strata: cublas64_13.dll, cublasLt64_13.dll
cmake -S engine -B ../stbuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite
cmake --build ../stbuild --target strata
python -m venv "$root\venv"
$py = "$root\venv\Scripts\python.exe"
& $py -m pip install -r terminal/requirements.txt
& $py terminal/tools/strata_tokenizer.py --gguf $first --out "$root"
& $py terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$root\expert-profile.bin"
& $py terminal/tools/qwen4_split_gguf.py --gguf $first --out "$root\trunk40.gguf"
& $py terminal/tools/iq_pack.py --gguf "$root\trunk40.gguf" --out "$root\pack-trunk40" --compat-bf16
~~~

## Three-depth crossover

Regenerate the [December 2026 measurements](strata-pairs/summary.md) from the public bundle alone. Set `$root` to an existing output parent outside Git.

~~~powershell
python -I -B bench/compare/strata_report.py bench/compare/strata-pairs "$root/offline-report"
~~~

For new data use the two 4096 pins above as launch templates, the same revisions and an absolute `$Build` directory from scripts/build-test.ps1. The reference Qwenstein build was `09325df`. Run from the repository root. Preserve the registration hash separately. Never publish the working directory. Only review the public subdirectory for sharing.

~~~powershell
$wire = "$root/wire"
python -I -B bench/compare/strata_pairs.py wire $wire
$env:QWEN_SHARD1,$env:QWEN_SHARD2 = (Get-ChildItem "$root/model/*.gguf" | Sort-Object Name).FullName
# Use separate clean source trees for the two offline probes.
$rust = "$root/RustingStrata"
$q = "$root/q-source"
$revision = (Get-Content "$Build/build.json" -Raw | ConvertFrom-Json).source_sha
git worktree add --detach $q $revision
New-Item -ItemType Directory -Force "$q/examples", "$rust/examples" | Out-Null
Copy-Item bench/compare/qwenstein_ids.rs "$q/examples/"
Copy-Item bench/compare/rusting_ids.rs "$rust/examples/"
cargo run --locked --release --manifest-path "$q/Cargo.toml" --example qwenstein_ids -- $wire
cargo run --locked --release --manifest-path "$rust/Cargo.toml" --example rusting_ids -- $wire
# Use the compiled kernel cache from the pinned RustingStrata probe above.
$cubin = (Get-Item "$root/rust-run-1/server-home/rusting_strata/*.cubin").FullName
@{build=$Build; model_dir="$root/model"; wire=$wire; cubin=$cubin
  rustingstrata="$root/rust.pin"; strata="$root/strata.pin"} |
    ConvertTo-Json | Set-Content -Encoding utf8 "$root/config.json"
$runner = "bench/compare/strata_pairs.py"
$hash = python -I -B $runner register "$root/series" --config "$root/config.json"
$hash
python -I -B $runner run "$root/series" --config "$root/config.json" --sha256 $hash
python -I -B bench/compare/strata_report.py "$root/series/public" "$root/new-report"
~~~

The [manifest](strata-pairs/manifest.json) fixes the order and build hashes before any trials. Three engines run sequentially on one physical GPU. Each depth gets a separate excluded warmup per engine, three A/A pairs per engine and six alternating AB/BA pairs per comparison. Each launch has a fresh home and process, with a cold 64-token response then a warm tool result (limit 16). Temperature is zero, thinking off. The same SSE client sends both requests. Native renderer probes compare the full input IDs as little-endian u32. Strata checks /tokenize on the serving process. GPU identity stays local. The runner checks readiness, loaded modules, job PIDs and GPU release. Module hashes refer to the readiness snapshot. Startup is separate. RAM and VRAM cover the whole machine every 500 ms and can miss short peaks.

The [pairs](strata-pairs/pairs.csv) use B/A for wall time through DONE, time to first visible content and estimated stream rate (output minus one over the first-to-last delta interval). Only cold wall time is primary. Engine counters have different boundaries and are never divided across engines. Absent counters are unavailable. An error or incompatible placement within one configuration suppresses its ratio. No replacements. For six independent continuous paired ratios the minimum and maximum give 96.875% distribution-free median coverage. Serial runs can be correlated. Treat the interval as descriptive. Require the entire interval outside the worst symmetric A/A band of both engines and agreement across orders. Otherwise the result is inconclusive.

Qwenstein used automatic CPU workers and fitted pools. RustingStrata used 14 threads and 3469/2669/1848 GPU experts. Both use Q8_0 groups of 32. RustingStrata took less cold wall time at 128K and 256K. The 4K and all stream-rate results are inconclusive. Warm RustingStrata counted one more cached ID and one fewer output token. Strata ran on GPU 0 with automatic expert placement and unreported slot counts. Its INT8 KV groups contain 64 values. The pack rounds weights and the native window `--spec 2` reports draft tokens even with MTP off. These mismatches exclude warm RustingStrata and all Strata ratios. All 270 turns returned the expected output. Replay measures neither [retry stability](https://github.com/rislanov/qwenstein/issues/12) nor [live task quality](https://github.com/rislanov/qwenstein/issues/13). See [profiling](https://github.com/rislanov/qwenstein/issues/19).
