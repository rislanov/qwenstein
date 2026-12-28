#Requires -Version 7.4
# Run after the clean Windows packaging job. Only the dual-image ZIP is uploaded.
param([Parameter(Mandatory)] [string] $Work)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

# Keep the inspection tool outside the pinned compiler tree and the runtime ZIP.
$archive = 'cuda_cuobjdump-windows-x86_64-13.1.80-archive'
$url = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cuobjdump/windows-x86_64/$archive.zip"
Invoke-WebRequest $url -OutFile "$Work/$archive.zip"
if ((Get-FileHash "$Work/$archive.zip").Hash -ne '4857f9965e1d22178fb4a1394278169d743f84c599116920f5f2468eaf734fa0') {
    throw 'Unexpected cuobjdump archive'
}
Expand-Archive "$Work/$archive.zip" -DestinationPath "$Work/inspection"
$cuobjdump = "$Work/inspection/$archive/bin/cuobjdump.exe"

function Confirm-BackendImages([string] $Package, [string] $Label, [string[]] $Expected) {
    $zip = Get-Item "$Package/qwenstein-0.1.0-windows-x64-cuda13.zip"
    $out = "$Work/unpacked-$Label"
    Expand-Archive $zip.FullName -DestinationPath $out
    $dll = "$out/qwenstein_backend.dll"
    $listing = & $cuobjdump --list-elf $dll
    $images = @([regex]::Matches(($listing -join "`n"), 'sm_[0-9]+[a-z]*') | Group-Object Value)
    if ((($images.Name | Sort-Object) -join ',') -ne ($Expected -join ',')) {
        throw "Unexpected CUDA images in $Label build: $listing"
    }
    foreach ($group in $images) {
        Write-Host "$Label $($group.Name) images $($group.Count)"
        if ($group.Count -ne $images[0].Count) { throw "Unequal CUDA image counts in $Label build" }
    }
    Write-Host "$Label ZIP bytes $($zip.Length)"
    return @{ Hash = (Get-FileHash $dll).Hash; Bytes = $zip.Length }
}

$dual = Confirm-BackendImages "$Work/package" clean @('sm_86', 'sm_89')
# Omitting LlamaSource forces a failure on a cache miss.
& "$PSScriptRoot/build.ps1" -NativeCache "$Work/native-cache" -OutputDirectory "$Work/cached" -Jobs 2
& "$PSScriptRoot/package-windows.ps1" -Bin "$Work/cached/bin" -BuildManifest "$Work/cached/package-inputs.json" -OutputDirectory "$Work/package-cached"
$cached = Confirm-BackendImages "$Work/package-cached" cached @('sm_86', 'sm_89')
if ($dual.Hash -ne $cached.Hash) { throw 'Cached backend differs from the clean build' }

& "$PSScriptRoot/build-vram-hold.ps1" -CudaToolkit "$Work/cuda" -OutputDirectory "$Work/vram-hold"
& "$PSScriptRoot/build.ps1" -LlamaSource "$Work/llama" -CudaToolkit "$Work/cuda" -AdaOnly -OutputDirectory "$Work/ada" -Jobs 2
& "$PSScriptRoot/package-windows.ps1" -Bin "$Work/ada/bin" -BuildManifest "$Work/ada/package-inputs.json" -OutputDirectory "$Work/package-ada"
$ada = Confirm-BackendImages "$Work/package-ada" ada @('sm_89')
Write-Host "Dual minus Ada-only ZIP bytes $($dual.Bytes - $ada.Bytes)"
