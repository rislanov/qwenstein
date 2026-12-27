# Windows build and verification

[English](development.md) · [Русский](development_RU.md) · [Srpski](development_SR.md)

Start with the [offline tests](../tests/README.md) or build from source for the [native 4K timing check](../bench/README.md).

Use PowerShell 7.4+ in an x64 MSVC developer environment with Ninja, CMake 3.22+, Rust, Python 3.12 and CUDA Toolkit 13.1 or later in the 13.x series (`CUDA_PATH`). The test build records NVIDIA driver information via `nvidia-smi` and also needs Node.js 20+. Point `LLAMA_SRC` at a clean llama.cpp checkout at commit `aa16847d7c49c1094d076dc8e1cdd2413b485a98`. Run from the repository root.

Use `git clone` so the build can record the source commit. If you build from a ZIP without Git metadata, set `QWENSTEIN_BUILD_COMMIT` in the build shell to the exact 40-character commit SHA of those sources before running `build.ps1`. Without a commit ID, the server logs `disk cache requires the source commit at build time` and runs without disk caching. The test scripts require a clean Git checkout.

Start `pwsh` from the **x64 Native Tools Command Prompt for Visual Studio** so it inherits the MSVC and Windows SDK environment. Replace the example paths below with your installation directories. These settings apply only to the current shell and its children.

```powershell
$env:CUDA_PATH = 'C:\path\to\CUDA\v13.1'
$env:PATH = "$HOME\.cargo\bin;C:\path\to\cmake\bin;C:\path\to\ninja;$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:PATH"
Get-Command cl, cmake, ninja, cargo, nvcc, python, node
$env:LLAMA_SRC = 'C:\path\to\llama.cpp'
.\scripts\build.ps1 -LlamaSource $env:LLAMA_SRC
```

The [build](../scripts/build.ps1) combines AVX2 GGML, CUDA and `cargo build --locked --release --features runtime`. Keep `target/dist/bin` together with its DLLs and notices. Preserve `profiles/default.qprof` and the previous verified package for rollback.

Set `QWENSTEIN_ENGINE_EAGER=1` for a diagnostic run of `bench` or `kld` to trace mismatches with CUDA graph execution. Unset it before measuring performance. Warm-up with `QWEN_ON_DEMAND=1` remains opt-in.

## Windows Level 0

From a clean Git checkout, build the test binaries and run Level 0 with fresh output directories. This needs the native build tools. It runs without the model or stand inputs.

```powershell
.\scripts\build-test.ps1 -LlamaSource $env:LLAMA_SRC -OutputDirectory ..\build-test
.\scripts\test.ps1 -Level 0 -BuildDirectory ..\build-test -OutputDirectory ..\level-0
```

## Regression

[Restore the inputs](restore.md)

The regression suite compares two different commit SHAs, even during preflight. If the repository contains only the initial 0.1.0 commit, use it as the control once a second revision is available.

Reserve the GPU and 20 GiB of free disk space. Build a different control revision in a separate directory using the same profile. Set `$ControlManifest` to the path to its `build.json` and `$ControlSha` to its full commit SHA.

~~~powershell
python -I -B tests/regression/run.py ..\regression --inputs-root .. --build-manifest ..\build-test\build.json --source-sha (git rev-parse HEAD) --control-manifest $ControlManifest --control-sha $ControlSha --preflight
~~~

The command above checks inputs and both builds without running inference. Remove `--preflight` to run the suite.

The [runner](../tests/regression/run.py) first checks the control at 64K, 128K and 256K against the digests in [reference.json](../tests/regression/reference.json). The candidate must reproduce those digests and the Quick KLD digest. The suite also checks HTTP and restart behavior.

The [validator](../tests/regression/validate.py) expects the reference system’s fixed number of expert slots per pool at each context size. If you see `Control digest differs`, the control failed before the candidate ran. Check the control revision, inputs and profile against the reference setup. Keep `run.json`, `results.json` and the logs with the candidate SHA outside Git.

## Windows ZIP packages

Under **Actions → Windows x64 build → Run workflow**, choose a branch. The workflow produces a ZIP, `SHA256SUMS` and `contents.json` as a seven-day artifact. It never creates a release. The default clean build bypasses caches. With caching enabled, public repositories reuse Cargo downloads only. The native cache contains separate NVIDIA libraries and is restricted to local builds and private repositories.

For local packaging, use a clean Git checkout, a fresh x64 Native Tools shell and a trusted cache outside the checkout. Preparation downloads and verifies CUDA 13.1.0 components and notices. Use new output directories. On an exact cache hit skip preparation and omit `-LlamaSource` and `-CudaToolkit`. Before extraction compare the ZIP hash with `SHA256SUMS`. See `START.txt` for runtime requirements.

~~~powershell
./scripts/prepare-cuda.ps1 -OutputDirectory ../cuda
./scripts/build.ps1 -LlamaSource $env:LLAMA_SRC -CudaToolkit ../cuda -NativeCache ../native-cache -OutputDirectory ../dist -Jobs 2
./scripts/package-windows.ps1 -Bin ../dist/bin -BuildManifest ../dist/package-inputs.json -OutputDirectory ../package
~~~
