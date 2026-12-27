#Requires -Version 7.4
[CmdletBinding()]
param([string]$ModelDir)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$lockPath = Join-Path $root 'inputs.lock.json'
$lock = Get-Content -LiteralPath $lockPath -Raw | ConvertFrom-Json
$shards = @($lock.files | Where-Object purpose -eq 'GGUF weights')
if ($shards.Count -ne 2) { throw 'Expected two GGUF shards in inputs.lock.json' }

# Native exit codes are part of the package contract. Never retry rejected data.
$PSNativeCommandUseErrorActionPreference = $false
$verifier = Join-Path $root 'qwenstein.exe'
$native = [IO.File]::Exists($verifier)
if ($native) {
    & $verifier verify-model --check-contract $lockPath
    $code = $LASTEXITCODE
    if ($code -in -1073741515, -1073741511) { # DLL or entry point missing
        [Console]::Error.WriteLine("Verifier dependency unavailable ($code). Using standalone SHA-256.")
        $native = $false
    } elseif ($code -ne 0) {
        throw "GGUF contract check failed ($code). Use a matching script, lock and executable."
    }
}

function Stop-InvalidShard($Reason, $Path, $Final) {
    $message = "$Reason mismatch. Move $Path aside and retry."
    if ($Final -and $env:LOCALAPPDATA -and [IO.Path]::IsPathFullyQualified($env:LOCALAPPDATA)) {
        $receipt = Join-Path $env:LOCALAPPDATA 'qwenstein/verified.json'
        try { [IO.File]::Delete($receipt) }
        catch [IO.DirectoryNotFoundException] {}
        catch { throw "$message Cannot remove verified.json. Direct startup may still trust a stale record. $_" }
    }
    throw $message
}

function Open-TransferLock {
    $path = Join-Path $directory '.qwenstein-download.lock'
    for ($attempt = 0; ; $attempt++) {
        try { return [IO.File]::Open($path, 'OpenOrCreate', 'ReadWrite', 'None') }
        catch [IO.IOException] {
            if (($_.Exception.HResult -band 65535) -ne 32) { throw }
            if ($attempt -ge 40) { throw 'Model directory busy. Retry after the other downloader finishes.' }
            Start-Sleep -Milliseconds 250
        }
    }
}

function Assert-SafePart($Path) {
    $item = [IO.FileInfo]::new($Path)
    if ($item.LinkTarget -or ($item.Exists -and ($item.LinkType -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)))) {
        throw "Unsafe linked part. Move $Path aside and retry."
    }
}

if (!$ModelDir) {
    $ModelDir = Join-Path (Split-Path -Parent $root) (Split-Path -Parent $shards[0].path)
}
$directory = [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($ModelDir, $PWD.Path)).FullName
function Test-Shard($Stream, $Shard, $Path, $Ordinal, $Final) {
    $total = $Shard.size
    $bytes = 0L
    $timer = [Diagnostics.Stopwatch]::StartNew()
    [Console]::Error.WriteLine("GGUF shard ${Ordinal}: checking (0/$total bytes)")
    $hash = [Security.Cryptography.IncrementalHash]::CreateHash('SHA256')
    $active = $false
    $status = 'failed'
    try {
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
            Stop-InvalidShard 'SHA-256' $Path $Final
        }
        $status = 'verified'
    } finally {
        $hash.Dispose()
        if ($active) { [Console]::Error.WriteLine() }
        [Console]::Error.WriteLine("GGUF shard ${Ordinal}: $status ($bytes/$total bytes)")
    }
}

$files = @($shards | ForEach-Object { Join-Path $directory (Split-Path -Leaf $_.path) })
$transferLock = $null
try {
    if (![IO.File]::Exists($files[0]) -or ![IO.File]::Exists($files[1])) {
        $transferLock = Open-TransferLock
        # Avoid downloading a sibling when an existing file already rules out
        # success. Check finals first so a bad part cannot hide a stale receipt.
        for ($i = 0; $i -lt 2; $i++) {
            if (![IO.File]::Exists($files[$i])) { continue }
            $stream = [IO.File]::OpenRead($files[$i])
            try {
                if ($stream.Length -ne $shards[$i].size) { Stop-InvalidShard 'Size' $files[$i] $true }
            } finally { $stream.Dispose() }
        }
        for ($i = 0; $i -lt 2; $i++) {
            if ([IO.File]::Exists($files[$i])) { continue }
            $part = [IO.FileInfo]::new("$($files[$i]).part")
            Assert-SafePart $part.FullName
            if ($part.Exists -and $part.Length -gt $shards[$i].size) {
                Stop-InvalidShard 'Size' $part.FullName $false
            }
        }
    }
    $paths = $files.Clone()
    for ($i = 0; $i -lt 2; $i++) {
        if ([IO.File]::Exists($files[$i])) { continue }
        if (!$transferLock) { throw 'A model file disappeared. Retry the download.' }
        $path = $paths[$i] = "$($files[$i]).part"
        $shard = $shards[$i]
        Assert-SafePart $path
        $part = [IO.FileInfo]::new($path)
        if (!$part.Exists -or $part.Length -lt $shard.size) {
            $curl = Get-Command -Name curl -CommandType Application | Select-Object -First 1
            & $curl -q -fL -C - -o $path $shard.url
            if ($LASTEXITCODE -ne 0) { throw "Download failed. Run the command again to resume $path" }
            Assert-SafePart $path
            $part.Refresh()
            if ($part.Length -ne $shard.size) { Stop-InvalidShard 'Size' $path $false }
        }
    }

    if ($native) {
        & $verifier verify-model --model-dir $directory --promote-parts
        $code = $LASTEXITCODE
        if ($code -ne 0) { throw "GGUF verification failed ($code)." }
    } else {
        $streams = [IO.FileStream[]]::new(2)
        try {
            for ($i = 0; $i -lt 2; $i++) {
                $streams[$i] = [IO.File]::OpenRead($paths[$i])
            }
            # Check both lengths before reading either payload. Report a bad
            # final first so its stale receipt is invalidated under the guard.
            $lengths = @($streams[0].Length, $streams[1].Length)
            $badPart = $null
            for ($i = 0; $i -lt 2; $i++) {
                if ($lengths[$i] -ne $shards[$i].size) {
                    if ($paths[$i] -eq $files[$i]) { Stop-InvalidShard 'Size' $paths[$i] $true }
                    $badPart = $paths[$i]
                }
            }
            if ($badPart) { Stop-InvalidShard 'Size' $badPart $false }
            $buffer = [byte[]]::new(4MB)
            for ($i = 0; $i -lt 2; $i++) {
                Test-Shard $streams[$i] $shards[$i] $paths[$i] ($i + 1) ($paths[$i] -eq $files[$i])
            }
            # Hold both read guards through hashing. Release each part only for its move.
            for ($i = 0; $i -lt 2; $i++) {
                if ($paths[$i] -ne $files[$i]) {
                    $streams[$i].Dispose()
                    [IO.File]::Move($paths[$i], $files[$i])
                }
            }
        } finally {
            foreach ($stream in $streams) { if ($stream) { $stream.Dispose() } }
        }
    }
} finally {
    if ($transferLock) { $transferLock.Dispose() }
}

$directory
