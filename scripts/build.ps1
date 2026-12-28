#Requires -Version 7.4
param(
    [string] $LlamaSource,
    [string] $NativeCache,
    [string] $CudaToolkit = $env:CUDA_PATH,
    [string] $OutputDirectory = 'target/dist',
    [ValidateRange(1, 32)] [int] $Jobs = 6,
    [switch] $AdaOnly
)

$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot
function Invoke-Checked($Command, [string[]] $Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE) { throw "$Command exited with code $LASTEXITCODE." }
}

$helper = "$PSScriptRoot/native_cache.py"
$key = ''
$git = Test-Path -LiteralPath "$repo/.git"
$clean = $false
$sha = $env:QWENSTEIN_BUILD_COMMIT
if ($git) {
    $sha = git -C $repo rev-parse HEAD
    $clean = !(git -C $repo status --porcelain)
    $env:QWENSTEIN_BUILD_COMMIT = $null
}
Get-ChildItem Env: | Where-Object Name -Match '^(RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS|CARGO_.*_RUSTFLAGS)$' |
    ForEach-Object { [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process') }
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$bin = "$output/bin"
if ((Test-Path -LiteralPath $bin) -and (Get-ChildItem -LiteralPath $bin -Filter 'cublas*.dll')) {
    throw 'Legacy cuBLAS binaries in bin. Use a fresh -OutputDirectory.'
}
if ($NativeCache) {
    if ($AdaOnly) { throw 'Build the Ada-only control without -NativeCache.' }
    if (!$clean -or (Get-ChildItem -Force $output)) {
        throw 'Native caching requires a clean checkout and empty output.'
    }
    $key = & "$PSScriptRoot/native-cache.ps1"
    $bundle = Join-Path $NativeCache $key
}
if ($NativeCache -and (Test-Path -LiteralPath $bundle)) {
    Write-Host "Native hit $key"
    python -I -B $helper restore $bundle $key $bin
} else {
    if (!$LlamaSource) { throw 'Native build requires -LlamaSource.' }
    if ($NativeCache) {
        Write-Host "Native miss $key"
        if (!$PSBoundParameters.ContainsKey('CudaToolkit') -or !$CudaToolkit) {
            throw 'Pass -CudaToolkit from prepare-cuda.ps1 explicitly.'
        }
        if (git -C $LlamaSource status --porcelain) { throw 'Dirty llama.cpp checkout.' }
        python -I -B "$PSScriptRoot/windows_build.py" validate $CudaToolkit
    }
    $llama = (Resolve-Path -LiteralPath $LlamaSource).Path
    if (!$CudaToolkit) { throw 'Set CUDA_PATH or pass -CudaToolkit.' }
    $cuda = (Resolve-Path -LiteralPath $CudaToolkit).Path
    $nvcc = (Resolve-Path -LiteralPath "$cuda/bin/nvcc.exe").Path
    $env:CUDA_PATH = $cuda
    $env:PATH = "$cuda/bin/x64;$cuda/bin;$env:PATH"

    Get-Command cl.exe, cmake, ninja, cargo | Out-Null
    $bin = (New-Item -ItemType Directory -Path "$output/bin" -Force).FullName
    $configure = @('-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release')

    Invoke-Checked cmake (@('-S', "$repo/native/ggml", '-B', "$output/avx2") + $configure + @(
        "-DLLAMA_CPP_SOURCE=$llama"
    ))
    Invoke-Checked cmake @('--build', "$output/avx2", '--parallel', $Jobs)

    Invoke-Checked cmake (@('-S', "$repo/native/cuda", '-B', "$output/native") + $configure + @(
        "-DCUDAToolkit_ROOT=$cuda", "-DCMAKE_CUDA_COMPILER=$nvcc", "-DQW_ADA_ONLY=$($AdaOnly.IsPresent)"
    ))
    Invoke-Checked cmake @('--build', "$output/native", '--parallel', $Jobs)

    Copy-Item -LiteralPath @(
        "$output/native/lib/qwenstein-host.exe",
        "$output/avx2/lib/qwenstein_ggml.dll", "$output/avx2/lib/qwenstein_ggml.lib",
        "$output/native/lib/qwenstein_backend.dll", "$output/native/lib/qwenstein_backend.lib"
    ) -Destination $bin
    foreach ($dependency in 'cudart64_13.dll') {
        $dll = "$cuda/bin/x64/$dependency"
        if (!(Test-Path -LiteralPath $dll -PathType Leaf)) { $dll = "$cuda/bin/$dependency" }
        Copy-Item -LiteralPath $dll -Destination $bin
    }
    Copy-Item -LiteralPath "$llama/LICENSE" -Destination "$bin/GGML-LICENSE.txt"
    Copy-Item -LiteralPath "$repo/native/third_party/ggml-cuda/NOTICE" -Destination "$bin/GGML-CUDA-NOTICE.txt"
    Copy-Item -LiteralPath "$repo/licenses/ARM-LICENSE.txt" -Destination "$bin/ARM-LICENSE.txt"
    foreach ($component in 'cuda_cudart') {
        $terms = "$cuda/licenses/$component-windows-*/LICENSE"
        if (Test-Path $terms) { Copy-Item $terms "$bin/$component-LICENSE.txt" }
    }
    if ($NativeCache) {
        if ($key -ne (& "$PSScriptRoot/native-cache.ps1")) { throw 'Native inputs changed.' }
        python -I -B $helper save $bin $bundle $key
    }
}

$env:QWENSTEIN_GGML_LIB_DIR = $bin
$env:QWENSTEIN_ENGINE_LIB_DIR = $bin
$env:PATH = "$bin;$env:PATH"
Invoke-Checked cargo @('build', '--manifest-path', "$repo/Cargo.toml", '--target-dir', "$output/rust",
    '--locked', '--release', '--features', 'runtime', '--jobs', $Jobs)
Copy-Item -LiteralPath "$output/rust/release/qwenstein.exe" -Destination $bin
if ($clean) {
    $clean = $sha -eq (git -C $repo rev-parse HEAD) -and !(git -C $repo status --porcelain)
}
if ($NativeCache -and !$clean) { throw 'Source changed during build.' }
python -I -B $helper inputs $output "$sha" "$key" "$clean"
Write-Host "Qwenstein build outputs: $bin"
