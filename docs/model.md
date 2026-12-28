# Model inputs

[English](model.md) · [Русский](model_RU.md) · [Srpski](model_SR.md)

Use both UD-Q4_K_M shards of Qwen4-35B-A3B from Unsloth revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`. The [lock file](../inputs.lock.json) specifies names, sizes, SHA-256 and sources for the shards and reference inputs. A matching model name alone cannot establish compatibility.

## Download options

### Windows builds from these sources

From the extracted ZIP folder, run the command below in Command Prompt or Windows PowerShell 5.1 or later. The published ZIP 0.1.0 lacks this command.

```powershell
.\qwenstein.exe download-model
```

The default directory is `..\qwenstein-artifacts\252c8a4e` relative to the working directory. For a different location, use `.\qwenstein.exe download-model --model-dir "D:\Models\Qwen 4"` instead. Use a writable folder that you control. Check the path first. Missing files trigger a download.

The EXE uses the Windows system copy of `curl.exe` for HTTPS transfers. Rerun the same command to resume an interrupted `.part`. The EXE checks both sizes and SHA-256 hashes before renaming parts. Existing files are never overwritten. If a hash fails, move the reported file aside before retrying. This also applies to a full-size `.part`, which cannot be repaired by resuming. Only continue after exit code 0. Progress goes to stderr. Set `$modelDir` to the directory printed on stdout. If you already have both files, skip this step and pass them directly to `serve`.

### PowerShell script

Run [download-model.ps1](../scripts/download-model.ps1) from the extracted Windows ZIP folder or the repository root in PowerShell 7.4+. It uses `curl.exe` and defaults to `..\qwenstein-artifacts\252c8a4e`. To use another directory, including one with existing shards, pass `-ModelDir`.

```powershell
$modelDir = .\scripts\download-model.ps1 -ModelDir 'D:\Models\Qwen4'
```

Rerun the command to resume a `.gguf.part` download. The script checks the size and SHA-256 of each file before renaming it. It also verifies existing GGUF files without downloading them again. If verification fails, move the reported file aside and retry. On success, use `$modelDir` in the [server command](../README.md#quick-start). Keep the original filenames for manual downloads.

Already have both files? Set `$modelDir = 'D:\Models\Qwen4'` directly to skip the script. The server checks both files on a cache miss. The script always verifies both, even on a cache hit. In the published ZIP 0.1.0, the downloader and server verify independently. The server may hash both files without showing progress.

**Current sources.** A ZIP built from these sources can share the verification result with the server under the same account on local NTFS. The standalone script (including fallback for a missing loader dependency) writes no verification record. Old records require one full check after upgrade. Keep the user cache private and trusted. If files are busy, close other writers and retry. If invalidation fails, resolve the cache permissions and verify again before starting the server.

[Part 1 · 23.7 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [Part 2 · 11.5 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) · [SHA-256 checksums](../inputs.lock.json)

## Download or verify with Python

The server, native benchmark and stand share one pair of GGUF files. With Python 3.12, fetch only missing files and check both SHA-256 hashes. Omit `--fetch` for offline verification. The Python downloader starts an interrupted file from scratch. It allows up to four hours per file.

```powershell
python -I -B bench/quick.py prepare --fetch --model-dir ..\qwenstein-artifacts\252c8a4e
```

If the shards already exist elsewhere, pass that directory to `--model-dir` and use the same paths for the server. For registered stand tests, move the pair to the location above before [restoring references](restore.md).

[Plan::read](../src/model/plan.rs) checks tensor names, types and dimensions. Keep the original tokenizer, chat template and [placement profile](../profiles/default.qprof) with the build. Changing the tokenizer can invalidate prefix matches and token digests even for identical visible text.
