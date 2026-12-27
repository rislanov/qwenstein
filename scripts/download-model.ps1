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
function Test-Shard($Stream, $Shard, $Path, $Ordinal) {
    $total = $Shard.size
    $bytes = 0L
    $timer = [Diagnostics.Stopwatch]::StartNew()
    [Console]::Error.WriteLine("GGUF shard ${Ordinal}: checking (0/$total bytes)")
    $hash = [Security.Cryptography.IncrementalHash]::CreateHash('SHA256')
    $active = $false
    $status = 'failed'
    try {
        if ($Stream.Length -ne $total) { throw "Size mismatch. Move $Path aside and retry." }
        while (($read = $Stream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $hash.AppendData($buffer, 0, $read)
            $bytes += $read
            if (![Console]::IsErrorRedirected -and $timer.ElapsedMilliseconds -ge 500) {
                [Console]::Error.Write("`rGGUF shard ${Ordinal}: $bytes/$total bytes")
                $active = $true
                $timer.Restart()
            }
        }
        if ($bytes -ne $total -or [Convert]::ToHexString($hash.GetHashAndReset()) -ne $Shard.sha256) {
            throw "SHA-256 mismatch. Move $Path aside and retry."
        }
        $status = 'verified'
    } finally {
        $hash.Dispose()
        if ($active) { [Console]::Error.WriteLine() }
        [Console]::Error.WriteLine("GGUF shard ${Ordinal}: $status ($bytes/$total bytes)")
    }
}

$buffer = [byte[]]::new(4MB)
$ordinal = 0
foreach ($shard in $shards) {
    $ordinal++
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

    $stream = [IO.File]::OpenRead($path)
    try { Test-Shard $stream $shard $path $ordinal } finally { $stream.Dispose() }
    if ($path -ne $file) { [IO.File]::Move($path, $file) }
}

# Only return the directory after both shards pass verification.
$directory
