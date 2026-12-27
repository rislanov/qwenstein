#Requires -Version 7.4
param(
    [Parameter(Mandatory)] [string] $Bin,
    [Parameter(Mandatory)] [string] $BuildManifest,
    [Parameter(Mandatory)] [string] $OutputDirectory
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
python -I -B "$PSScriptRoot/package_windows.py" $Bin $BuildManifest $OutputDirectory
