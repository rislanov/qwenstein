#Requires -Version 7.4
param(
    [Parameter(Mandatory)] [string] $CudaToolkit,
    [Parameter(Mandatory)] [string] $OutputDirectory
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$source = (Resolve-Path "$PSScriptRoot/../tools/vram_hold.cu").Path
$nvcc = (Resolve-Path "$CudaToolkit/bin/nvcc.exe").Path
$pin = @((Get-Content "$PSScriptRoot/../inputs.lock.json" -Raw | ConvertFrom-Json).files |
    Where-Object path -EQ 'qwenstein/tools/vram_hold.cu')
if ($pin.Count -ne 1 -or (Get-FileHash $source).Hash -ne $pin[0].sha256) { throw 'Changed VRAM control.' }
$out = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
Push-Location $out
try {
    $flags = @('-gencode=arch=compute_86,code=sm_86', '-gencode=arch=compute_89,code=sm_89',
               '-O2', '--cudart=static', $source, '-o', 'vram_hold.exe')
    & $nvcc @flags
    @{
        source = $pin[0].sha256
        compiler = (Get-FileHash $nvcc).Hash
        version = @(& $nvcc --version)
        flags = $flags
        binary = (Get-FileHash ./vram_hold.exe).Hash
    } | ConvertTo-Json | Set-Content ./build.json
} finally {
    Pop-Location
}
