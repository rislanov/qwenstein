# HTTP correctness

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Offline tests cover HTTP framing, streaming, cancellation, recovery and fault responses. For a running GPU test use an isolated build and verified model files. Set `$BuildHash` to the SHA-256 of build.json.

~~~powershell
python -B -m unittest discover -s tests/http
python -I -B tests/http/http_suite.py ..\http --inputs-root .. --build-manifest ..\build-test\build.json --build-sha256 $BuildHash --source-sha (git rev-parse HEAD) --seconds 900
~~~

Only supply `--tool-request FILE --tool-sha256 HASH` together for a frozen reserve_vials request. Without it the tool case is marked `not_run`. Fault injection requires an external harness.

## Tool argument order

Run the synthetic [renderer check](../../src/protocol/tests/tool_order.rs) with Rust and the [client controls](../../bench/compare/test_tool_order.py) with Python 3.12 and Node.js 20+.

~~~sh
cargo test --locked --lib synthetic_tool_arguments -- --nocapture
python -I -B -m unittest discover -s bench/compare -p test_tool_order.py
~~~

The Rust test compares plain and streamed calls, then changes only the final call in a one- or two-call turn. It prints the common prefix of the generated history and the next prompt, with a zero-based first difference or `null`. The offline tokenizer uses bytes. With the pinned GGUF shards in `QWENSTEIN_MODEL_DIR`, run `cargo test --locked --lib pinned_tool_arguments -- --ignored --nocapture` for model token IDs. Matching IDs can hide a changed JSON type or a duplicate key.

To test a real client, run `python -I -B bench/compare/tool_order.py --opencode PATH_TO_EXECUTABLE --v1` with OpenCode 1.x. Omit `--v1` for the OpenCode 2 configuration. A loopback SSE provider sends one or two synthetic `read` calls with a fresh marker in each file. The probe compares the arguments in the next request with those sent, reports the executable hash and deletes the temporary project and recordings. A failed probe is inconclusive. On the second call, `number_normalized` means `3.0` became `3` with the key order unchanged.

Neither check measures cache reuse. On the stand, compare the saved boundary, cached and replayed tokens, time to first token, total latency, logits and committed state against a clean replay for each case.

### Reference stand observations

OpenCode 2.7.0 (SHA-256 `c5b30f63511b44e04f3d1c4a5474ee03133e2549047032f932d9e7cb4f121522`) uses `read.path` (1.x uses `read.filePath`). With the synthetic SSE provider, it kept key order and changed the second limit from 3.0 to 3. A separate [HTTP matrix](tool-order.csv) used Qwenstein `6a952a3b3044a395194240a3e886b664844dac9a`, the pinned shards, a single RTX 4070 Ti, default placement, greedy decoding, no thinking and no disk cache. Each variant started a new server. Plain and streamed 4K requests used one and two parallel lookups with decimal limits and integer offsets. The first streamed turn could reuse the shared prefix. Each row represents one observation. Empty fields indicate unavailable or inapplicable data. ID differences compare the next prompt with its unedited rendering, starting at zero.

To replay HTTP, follow the CSV order per variant (JSON one and two calls, then SSE one and two when present). Start from the first two base messages and tools, then append the actual assistant response and one ORCHID result per call. Apply only the listed arguments or reverse the calls for `swap`. Use budgets 200 then 16, SSE usage enabled and a fresh X-Qwenstein-Session key per row. For `other` change the key before continuing. For `unknown` use an unrelated final result ID. Before continuing on the same key, `stale` inserts a user-only “Say OK.” request (four tokens) and `interrupt` disconnects a user-only “Repeat blue 200 times separated by spaces.” stream (64 tokens) after its first content delta and waits 300 ms.

At 4K, unchanged and whitespace-only echoes needed 15 or 24 uncached IDs. Reversing the final argument order needed 55 or 113. Shortening the decimal needed 53 or 111. The first changed token for one call was at 3305 (9226 to 3075) or 3309 (13 to 198), respectively. Neither change invalidated the entire prompt. At 128K the one-call counts were 15, 55 and 53. At 256K the model emitted an integer, so normalization was a no-op. Reversal needed 53 instead of 15. These single observations do not establish a speedup.

Four unknown IDs returned HTTP 400. All 48 other 4K continuations returned the expected code. The interruption case cancels a separate text stream before resuming. The Rust test covers an incomplete tool block. Duplicate keys and a number represented as text can render identically. Reusing a different prefix based on the call ID or sorted JSON would risk discarding edits. The server still requires matching token IDs.

The [inputs](tool-replay.json) give the original calls and each returned argument string. Append `capacity - 1024` copies of ` x` to the system text. The CSV uses the committed history length (`saved`) and its exact common prefix with the next prompt (`common`). The first difference is blank for a full match. Of the uncached IDs, `replayed = common - cached` were identical prior context. The remaining `novel = prompt - common` start at the edit or the new turn. For example, reversal at 4K with one call replays 11 IDs and processes 44 beyond the shared prefix. At 256K the TTFT went from 0.173 to 0.527 s. Plain responses have no separate visible-token measurement.

Run the ignored test below from the repository root with the Windows test build, pinned QWEN_SHARD1 and QWEN_SHARD2 and an exclusive GPU. Match each CSV witness to the [results](tool-state.json). The test at `cbee87a` uses three new sessions for each distinct history and boundary (11 at 4K, three at 128K and two at 256K). It verifies greedy generation of the saved history and exercises active or RAM fallback. The independent matched replay computes the same IDs from zero with the same prefill and decode split, without restoring anything. It compares the first prediction and four teacher-forced steps including a diagnostic step beyond the answer. All four full logit vectors and expert IDs matched exactly. Committed IDs, KV, recurrent state, restored cursors, routing counts and adaptive journal and policy matched after the prompt and after the four steps. Job counters and other transient cursor words are excluded. This isolates the token path. Session changes and interruption are tested separately over HTTP.

The third session processes the entire next prompt from zero using normal cold batching. The old assistant turn now runs inside prefill. State and routes differed already in the prompt state and subsequent decode, while all top choices agreed. Each `cold_rows` triple gives full-vocabulary KL(matched ‖ cold) in nats, matched top-two logit margin and top-1 agreement. Across 64 rows the mean was 0.001322 and the maximum 0.02851. These observations set no tolerance. The matched control isolates the batching effect without changing renderer or cache policy.

~~~powershell
& "$Build/bin/qwenstein-tests.exe" --ignored --nocapture --test-threads=1 tool_cache_replay
~~~
