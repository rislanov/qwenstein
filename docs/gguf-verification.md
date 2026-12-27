# GGUF verification on Windows

Design proposal for [#1 · Verification progress](https://github.com/rislanov/qwenstein/issues/1) and [#2 · Duplicate verification](https://github.com/rislanov/qwenstein/issues/2). Baseline `f4dfff2a`. This document describes work to implement and measure.

## Target behavior

A first-time user should see which file is being checked. With a matching Windows package, the downloader should verify each byte once and the first server process should reuse that result if both files are unchanged. A user with existing files can still set `$modelDir` directly and start the server without a download.

Count **logical bytes submitted to full-file SHA-256**, separately from transfer, header validation, mapping and loading weights for inference. The [two pinned files](../inputs.lock.json) total 35,184,587,040 bytes (S). These targets cover the documented Windows `serve` configuration with the host arena enabled, an empty verification cache on a supported local volume and a restart under the same account.

| Workflow | Downloader | First serve | Next serve |
| --- | ---: | ---: | ---: |
| Current script, then server | S | S | 0 |
| Proposed ZIP, fresh or resumed download | S | 0 | 0 |
| Proposed ZIP, existing files via `-ModelDir` | S | 0 | 0 |
| Existing files passed straight to the server | — | S | 0 |
| Standalone script without the packaged verifier | S | S | 0 |

The downloader always verifies the files it returns. Only the server may skip hashing on a valid cache hit. A cache miss must remain safe even if it costs another S. Report this separately from the fast path. No speedup is assumed.

## Existing contracts

- [PowerShell](../scripts/download-model.ps1) selects two entries from the lock file, resumes missing shards with `curl`, verifies sizes and hashes, and moves verified `.part` files into place. An existing directory can still trigger a download if a name is missing. Success produces exactly one directory on the success stream.
- [Model loading](../src/model/gguf.rs) orders the shards and checks the GGUF directories and pinned headers. Full payload validation uses the compiled sizes and digests in `PINNED_PAYLOADS`. The two hash workers run concurrently.
- [The host arena](../src/engine/arena.rs) verifies before populating its buffers. [Windows file handling](../src/engine/arena_windows.rs) reads the same objects through guarded handles. The existing receipt records final paths, sizes, last-write times, volume and file IDs, plus both pinned hashes. Last-write time and file change time are different.
- The [placement decision](../src/engine/generation.rs) calls `ExpertArena::read` when `host_arena` is enabled. The mapping branch bypasses that call. Preserve placement, session behavior, CLI output, verification fields and all numerical inputs. Keep the change out of CUDA kernels, inference scheduling and model formats.

## 1. Make verification observable

Deliver [#1](https://github.com/rislanov/qwenstein/issues/1) independently so it remains useful if receipt reuse needs more work.

1. Add tests for byte accounting and output first. Give the verifier a small notification interface with start, progress, verified, failed and cache-hit events. Include the shard ordinal, total length and bytes hashed. Keep file paths out of routine progress.
2. In `direct_sha256`, preserve the aligned 4 MiB reads, short-read checks and tail handling. Count the payload passed to the hash function, excluding alignment padding. Update per-shard counters without serializing I/O. Only report a shard as verified after comparing its digest. Join both workers on every exit.
3. Render both counters through one writer. For interactive stderr, update at most twice a second and finish the line before the next diagnostic. Redirected output gets bounded start and result lines without carriage returns, ANSI codes or per-chunk messages. A hit gets one line and zero bytes hashed. Keep `verification_hit`, `verify_s` and existing JSON consumers working. Do not emit progress on stdout.
4. Replace the standalone PowerShell `Get-FileHash` call with a bounded streaming SHA-256 loop using .NET, a reusable buffer and deterministic disposal. Send throttled diagnostics to stderr. Check the exact byte count and digest before moving a file. Retain resume, original filenames and the directory-only result. Cover invocation both as a script and through `$modelDir = ...`.
5. Measure the same cold hash operation with progress disabled and enabled using a test harness. Record elapsed time, line count and correctness with terminal and redirected output. Do not add a production switch that skips verification.

## 2. Share the result with the server

### Prove the Windows behavior first

Use two tiny test files, test-only pins and a separate cache directory. Exercise a local NTFS volume before changing the download flow.

1. After the writer closes, flush each staged file through a writable handle and close it. Open the staged file for verification with `GENERIC_READ | DELETE`, `FILE_SHARE_READ` and `FILE_FLAG_NO_BUFFERING`. Recheck length under the guard. Use the existing alignment rules. Opening directly avoids a second [ReOpenFile](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile) with incompatible sharing. Keep the existing read-only guards on complete files.
2. Try concurrent writes, deletes and swaps while hashing. Promote a verified part through its held handle with [SetFileInformationByHandle](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfileinformationbyhandle), [FileRenameInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_rename_info), an absolute destination in the same directory and replacement disabled. Attempt the same operation with an occupied destination.
3. Obtain the final identity from the held handle. Confirm the destination names the same volume and file ID through an attributes-only open with compatible sharing. Close all guards, then reopen in another process using the server's usual flags. Require equal final identities and a real cache hit. Repeat with spaces, Unicode and a mixed final/part pair.
4. Check that the packaged executable can start the verifier without initializing CUDA, allocating an arena or loading weights. Inspect startup DLL dependencies and exercise a Windows installation without a GPU driver. If startup requires a driver, retain the standalone path for that environment.

If promotion or identity stability fails, keep that workflow on full verification without handing off a receipt. Deliver progress and any proven existing-file path separately. Record the gap for #2. Never synthesize identity from a later path lookup.

### One verification implementation in the Windows package

- Extract the pin comparison, guarded hashing, identity and receipt code from [GGUF loading](../src/model/gguf.rs), [arena verification](../src/engine/arena.rs) and [Windows I/O](../src/engine/arena_windows.rs) into a shared internal API. Accept an ordered pair of open files and a progress sink. Return a verified pair tied to those guards. Only this result can authorize receipt creation. Keep mapped model validation in the server.
- Add a thin `verify-model` dispatch in [the CLI](../src/main.rs) for the Windows runtime build. Keep CI stubs and non-Windows builds independent of Win32. Reuse the existing executable and dependencies. Propose two invocations, both silent on stdout.

```text
qwenstein.exe verify-model --check-contract <lock-file>
qwenstein.exe verify-model --model-dir <directory> --promote-parts
```

- Resolve the package executable relative to the script root only. Never search the working directory, model directory or PATH. Before transfer, compare the parsed lock entries with the build's contract. Require exactly the expected leaf names in canonical order, sizes and SHA-256 values. Derive names from the build's lock file and use the existing compiled pins. Test agreement in CI. The second invocation must enforce compiled expectations independently. No caller-supplied digest can authorize a receipt.
- Use distinct nonzero results for contract mismatch, invalid content, I/O or busy files, and destination conflicts. In PowerShell scope native error handling locally, inspect `$LASTEXITCODE` immediately and keep stderr separate. Use the standalone streaming path when the packaged executable is absent or a known loader failure prevents startup during preflight. It writes no receipt. Never retry a rejected check through another verifier.
- Keep the [Windows package](../scripts/package_windows.py) self-contained. Exercise the extracted ZIP from another working directory. Review the [package inputs](../scripts/native_cache.py) and preserve existing integrity checks.

### Transfer, verify, promote, publish

1. PowerShell owns transfer. When any final is missing, serialize cooperating writers for the target directory before modifying any part and rescan under the lock. Hold the lock through promotion. Release on failure or cancellation. A complete, read-only model directory must work without a lock file in it.
2. Prefer an existing final over a leftover part. For a missing final, start or resume an absent or short part with the existing curl options. Skip curl for an exact-size part. Reject oversized files. On bad length or hash identify the file and explain how to move it aside. Never overwrite an existing final or silently delete user data.
3. After both candidates are present, the native command opens and guards the pair, checks sizes and hashes both complete payloads against the pins, even with a matching receipt. Recheck file identity and length before promotion. A failed hash leaves the staged files in place and produces no success output. Reject unsafe staged aliases or reparse targets before writing. Exclude unsupported identity or sharing semantics from reuse.
4. Keep both guards through promotion and publication. Move only verified parts using the tested handle operation. Two moves are individually atomic. If the second fails, publish no receipt and leave the first final intact. A retry verifies the mixed pair again. Bound retries to transient sharing violations and report a busy file separately from corruption.
5. Build the existing `verified.json` record from both **final** guarded identities and pinned hashes. Use the server's cache location and existing unique temporary file, sync and rename protocol. A cache write failure after successful file verification may warn and return the directory. It must never create a partial hit. PowerShell returns the directory once, after both finals succeed.
6. The server opens its own guards, keeps its GGUF checks and compares the entire record. A missing, malformed or mismatched record requires full verification of both files. Preserve hard errors on failed model validation. Reject wrong data before inference. Ensure a concurrent receipt writer can cause at most a cache miss for a different pair.

### Limits of identity caching

This cache assumes a trusted local user and cache directory. It cannot establish integrity against a person able to forge the receipt. Test both replacement at the same path with restored size and last-write time, and an in-place edit with restored last-write time. The first must miss on file ID. The second can retain every field in the current format.

If a stale hit is reproducible, address it in a separate prerequisite commit before enabling reuse. Add [ChangeTime](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_basic_info) from each final handle, version the record, treat legacy records as misses and retest after rename and reopen. Require a full hash wherever the necessary identity cannot be established. Report any extra misses, including the first launch after migration. Test a failed downloader check followed by direct server startup with an older receipt present. On a confirmed size or digest mismatch in an existing final, both native and standalone verification must invalidate the current user's old verification record before releasing the file guards. Removing that one cache file may cost a rehash for another pair. Do not clear other caches. If removal fails for a reason other than absence, fail explicitly and warn that direct startup may still trust a stale record. Test both paths with deletion allowed and denied. This is distinct from a failed write of a new receipt after successful validation.

## 3. Implementation order and evidence

Keep each step reviewable. Start each change with failing tests for the behavior it introduces.

1. Trace every full-file hash call for each supported placement at the baseline. Count logical bytes across the whole process with test-only instrumentation around hash updates. Confirm whether any additional user-facing path needs progress or cache handling. Measure the existing script's successful full-file hash calls by file length. Label inferred byte counts separately.
2. Implement server and standalone script progress. Check the output contract and overhead. This is the first independently releasable change.
3. Run the handle and startup experiments. Extract the shared verifier with identical server behavior. Implement stale-record invalidation in both native and standalone verification, resolve any identity gaps and rerun the cache tests.
4. Wire preflight and verification for existing finals first. Enable staged promotion only after the interruption, contention and identity cases pass.
5. Test a newly built package. Update setup and troubleshooting text in English, Russian and Serbian, including the direct-folder shortcut. Keep previously released packages unchanged.

### Regression matrix

Use synthetic fixtures and an isolated loopback transfer for automated failure cases. Inject small pins only in test code. Do not ship a pin override.

| Area | Cases and required observations |
| --- | --- |
| Hash loop | Lengths around alignment and chunk boundaries, uneven workers, short read, cancellation and wrong digest. Exact logical totals, no false verified event, all workers and handles released. |
| Output | Interactive and redirected, slow read, hit, failure, PowerShell assignment, spaces and Unicode. Periodic per-shard progress in a terminal, bounded logs otherwise, no success value on failure, parseable machine output. |
| Transfer | Empty directory, interrupted second transfer, complete first part, exact corrupt part, oversized part, stale part next to a final and mixed pair. Check curl calls, retries and file preservation. |
| Handoff | Missing, truncated, corrupt and replaced files between script and server. Swap a same-size copy with restored timestamps. A valid replacement must be rehashed. An invalid one must fail before readiness. |
| Contention | Two downloaders, held writer, destination created during promotion, second rename failure, process exit before receipt rename. Verify safe retry and no incorrect hit. |
| Cache | Hit, missing record, invalid JSON, old schema, changed pins, changed IDs, restored timestamps, different account/cache and denied receipt writes or invalidation. Verify read counts and startup result. |
| Packaging | Extracted ZIP, source without executable, mismatched lock, missing dependency, invocation from another directory, CI stubs. No silent downgrade on rejection and no extra executable. |

Register tests in [the inventory](../tests/inventory/README.md). Keep selectors aligned for any Level 1–3 additions. Use fresh output directories and the [development instructions](development.md) for prerequisites, builds and ZIP assembly.

```powershell
python -I -B scripts/check-fixtures.py
python -I -B tests/links/check_links.py
python -I -B tests/inventory/check.py --offline ..\offline
.\scripts\build-test.ps1 -LlamaSource $env:LLAMA_SRC -OutputDirectory ..\build-test
.\scripts\test.ps1 -Level 0 -BuildDirectory ..\build-test -OutputDirectory ..\level-0
```

Check the extracted ZIP with `info`, the [documented startup sequence](../README.md), `GET /v1/models`, one local chat request and a restart. Check that invalid inputs never reach readiness. Preserve the original model, lock file, reference outputs, hashes and tolerances.

### Measurement and decision

Compare baseline, progress only and shared verification on the same hardware, model, build settings and storage. Use at least three paired repetitions per comparison, alternating order. Isolate the receipt directory per trial. Keep it for that trial's restart. State whether the OS file cache was controlled. An empty receipt alone says nothing about physical disk reads.

- Exercise every workflow in the target table. For fresh transfer use a local HTTP server with range support serving the original bytes to a disposable directory through a test harness. Keep production URLs and pins intact. Log transfer separately. A pre-staged copy tests promotion only. If a full transfer cannot be run, mark it unmeasured.
- Use disposable independent copies for destructive tests. Never modify the source model through a link. Keep raw logs and model data outside Git.
- Report per run the transfer time, downloader verification time, total script time, server `verify_s`, `verification_hit`, time to readiness, logical bytes hashed by each process and exit status. Summarize medians and spread. Include progress overhead and any fallback reason.
- Accept #1 when progress, stream isolation, corruption handling and overhead reporting pass. Accept #2 when the supported workflows meet the byte targets, invalid files fail before inference and fresh, existing and restart timings are available. Report untested paths explicitly. A faster startup alone cannot establish correctness.
