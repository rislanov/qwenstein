#Requires -Version 7.4
[CmdletBinding()]
param([string]$ModelDir)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$lock = Get-Content -LiteralPath (Join-Path $root 'inputs.lock.json') -Raw | ConvertFrom-Json
$shards = @($lock.files | Where-Object purpose -eq 'GGUF weights' | Sort-Object path)
if ($shards.Count -ne 2) { throw 'Expected two GGUF shards in inputs.lock.json' }

if (!$ModelDir) {
    $ModelDir = Join-Path (Split-Path -Parent $root) (Split-Path -Parent $shards[0].path)
}
$directory = [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($ModelDir, $PWD.Path)).FullName
foreach ($shard in $shards) {
    $file = Join-Path $directory (Split-Path -Leaf $shard.path)
    $path = $file
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
        $path = "$file.part"
        if (!(Test-Path -LiteralPath $path) -or (Get-Item -LiteralPath $path).Length -lt $shard.size) {
            $curl = Get-Command -Name curl -CommandType Application | Select-Object -First 1
            & $curl -q -fL -C - -o $path $shard.url
            if ($LASTEXITCODE -ne 0) { throw "Download failed. Run the command again to resume $path" }
        }
    }

    Write-Host "Verifying $path"
    if ((Get-Item -LiteralPath $path).Length -ne $shard.size) {
        throw "Size mismatch. Move $path aside and retry."
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $shard.sha256) {
        throw "SHA-256 mismatch. Move $path aside and retry."
    }
    if ($path -ne $file) { [IO.File]::Move($path, $file) }
}

# Only return the directory after both shards pass verification.
$directory
