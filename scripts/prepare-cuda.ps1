#Requires -Version 7.4
param([Parameter(Mandatory)] [string] $OutputDirectory)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
python -I -B "$PSScriptRoot/windows_build.py" prepare $OutputDirectory
