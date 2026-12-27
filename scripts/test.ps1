#Requires -Version 7.4
param(
    [Parameter(Mandatory)] [ValidateSet(0)] [int] $Level,
    [Parameter(Mandatory)] [string] $OutputDirectory,
    [Parameter(Mandatory)] [string] $BuildDirectory,
    [string] $SourceSha
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot
$build = (Resolve-Path -LiteralPath $BuildDirectory).Path
$head = git -C $repo rev-parse HEAD
if (!$SourceSha) { $SourceSha = $head }
if (git -C $repo status --porcelain) { throw 'Use a clean checkout.' }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a fresh evidence directory.' }

$out = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$inventory = "$repo/tests/inventory"
Get-ChildItem Env: | Where-Object Name -Match '^(QWEN|RUSTFLAGS$|CARGO_ENCODED_RUSTFLAGS$|PYTHONPATH$)' |
    ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
if ($Level -eq 0) {
    if ($head -ne $SourceSha) { throw 'Level 0 must build the checkout being tested.' }
    & python -I -B "$repo/scripts/check-fixtures.py" > "$out/fixture-hashes.log"
    & python -I -B "$repo/tests/links/check_links.py" > "$out/links.log"
    $features = if ($IsWindows) { 'runtime' } else { 'ci-stubs' }
    if ($IsWindows) {
        # Compile-time assertions exercise the same counter arithmetic used by the host helper.
        & cl.exe /nologo /std:c++17 /EHsc /Zs "$repo/tests/live/pcie_rates.cpp" > "$out/pcie-rates.log"
        & python -I -B "$inventory/model.py" --build "$build/build.json" --sha $SourceSha --verify-bin "$build/bin"
        $env:QWENSTEIN_GGML_LIB_DIR = "$build/bin"
        $env:QWENSTEIN_ENGINE_LIB_DIR = "$build/bin"
        $env:PATH = "$build/bin;$env:PATH"
    } else {
        & g++ -std=c++17 -fsyntax-only "$repo/tests/live/pcie_rates.cpp" > "$out/pcie-rates.log"
        $env:QWENSTEIN_GGML_LIB_DIR = "$build/lib"
        $env:LD_LIBRARY_PATH = "$build/lib:$env:LD_LIBRARY_PATH"
    }
    $env:CARGO_TARGET_DIR = "$build/rust"
    $manifest = "$repo/Cargo.toml"
    & cargo fmt --manifest-path $manifest --check --verbose *> "$out/fmt.log"
    & cargo clippy --locked --all-targets --manifest-path $manifest --features $features --message-format=json-render-diagnostics > "$out/clippy.jsonl"
    & cargo test --locked --release --all-targets --manifest-path $manifest --features $features --no-run --message-format=json-render-diagnostics > "$out/artifacts.jsonl"
    & python -I -B "$inventory/check.py" --offline "$out/offline" --rust "$out/rust" --build "$out/artifacts.jsonl" --run-rust
}
if ($head -ne (git -C $repo rev-parse HEAD) -or (git -C $repo status --porcelain)) {
    throw 'Source changed during testing.'
}
$platform = if ($IsWindows) { 'win32' } else { 'linux' }
@{ harness = $head; source = $SourceSha; level = $Level; platform = $platform } | ConvertTo-Json | Set-Content "$out/identity.json"
