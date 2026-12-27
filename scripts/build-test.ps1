#Requires -Version 7.4
param(
    [Parameter(Mandatory)] [string] $LlamaSource,
    [Parameter(Mandatory)] [string] $OutputDirectory,
    [string] $CudaToolkit = $env:CUDA_PATH,
    [ValidateRange(1, 32)] [int] $Jobs = 4
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot
$sha = git -C $repo rev-parse HEAD
if (git -C $repo status --porcelain) { throw 'Use a clean checkout.' }
$llama = git -C $LlamaSource rev-parse HEAD
if ($llama -ne 'aa16847d7c49c1094d076dc8e1cdd2413b485a98' -or
    (git -C $LlamaSource status --porcelain --untracked-files=no)) {
    throw 'Use the pinned clean llama.cpp revision.'
}
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a fresh build directory.' }
$out = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
Get-ChildItem Env: | Where-Object Name -Match '^(QWEN|RUSTFLAGS$|CARGO_ENCODED_RUSTFLAGS$)' |
    ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
& "$PSScriptRoot/build.ps1" -LlamaSource $LlamaSource -CudaToolkit $CudaToolkit -OutputDirectory $out -Jobs $Jobs
$common = @('test', '--manifest-path', "$repo/Cargo.toml", '--locked', '--release', '--features', 'runtime',
            '--no-run', '--target-dir', "$out/rust", '--jobs', $Jobs, '--message-format=json-render-diagnostics')
& cargo @common --lib > "$out/lib.jsonl"
$tests = Get-Content "$out/lib.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'qwenstein' -and
        $_.target.kind -contains 'lib' -and $_.profile.test -and $_.executable }
if (@($tests).Count -ne 1) { throw 'Expected exactly one library test executable.' }
Copy-Item -LiteralPath $tests.executable -Destination "$out/bin/qwenstein-tests.exe"
& cargo @common --all-targets > "$out/all-targets.jsonl"
if ($sha -ne (git -C $repo rev-parse HEAD) -or (git -C $repo status --porcelain)) {
    throw 'Source changed while building.'
}
$files = @{}
Get-ChildItem "$out/bin" -File | Where-Object Extension -In '.exe', '.dll' | ForEach-Object {
    $files[$_.Name.ToLowerInvariant()] = @{
        path = $_.FullName
        sha256 = (Get-FileHash $_.FullName).Hash.ToLowerInvariant()
    }
}
$manifest = [ordered]@{
    source_sha = $sha
    qsa_backend = 'native'
    settings = @{}
    files = $files
    llama_cpp = $llama
    features = @('runtime')
    rustflags = $env:RUSTFLAGS
    cargo_encoded_rustflags = $env:CARGO_ENCODED_RUSTFLAGS
    toolchain = @{
        rustc = @(rustc -vV)
        cargo = cargo --version
        msvc = (Get-Command cl.exe).FileVersionInfo.FileVersion
        windows_sdk = $env:WindowsSDKVersion
        cmake = (cmake --version)[0]
        ninja = ninja --version
        cuda = @(& "$CudaToolkit/bin/nvcc.exe" --version)
        driver = nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
        python = python --version
        node = node --version
    }
    profile_sha256 = (Get-FileHash "$repo/profiles/default.qprof").Hash.ToLowerInvariant()
    cpu_profile = (Get-FileHash "$repo/profiles/cpu-host.json").Hash.ToLowerInvariant()
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content "$out/build.json" -Encoding utf8NoBOM
