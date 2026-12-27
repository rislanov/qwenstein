#Requires -Version 7.4
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if (!$IsWindows -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64' -or !$env:WindowsSDKVersion) {
    throw 'Use an x64 Native Tools shell with a Windows SDK.'
}
$compiler = (Get-Command cl.exe).FileVersionInfo.FileVersion
$cmakeVersion = (cmake --version)[0]
$ninjaVersion = ninja --version
python -I -B "$PSScriptRoot/native_cache.py" key $compiler $env:WindowsSDKVersion $cmakeVersion $ninjaVersion
