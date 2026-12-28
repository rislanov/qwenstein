# Issue #32 — Coding agents at 128K under simulated 8 GB budgets

**Use Primary as the experimental default when memory allows. Keep Fallback for tighter budgets.**
On the 16 tasks where both Standard and Primary passed, Primary took a median 17.5% longer.
The biggest cost was loading the project. At 120K, Primary took 79.05 seconds to return the first
token from a cold start, 0.90 seconds to continue with 256 new tokens, and 6.67 seconds to switch
to a branch with 1,024 added tokens.

Primary passed 18 of 20 code acceptance checks. Standard and Fallback each passed 17.
One Fallback run produced a correct patch but lost the final reply to a tool markup error.
These small TypeScript projects do not establish a quality ranking or qualify physical 8 GB GPUs.

## Setup

The branch was at `258628e45cf381e888a974c560a5dedf228ddf21`. Only documentation and
`.gitattributes` changed since the [verified dist build](../binaries.csv)
`1fa43eb95af79ca2362236ad8dcdf8ba5a5faf78`. Every HTTP run used that same build.
SHA-256 checks covered the binaries and both Qwen4-35B-A3B-UD-Q4_K_M shards.
The [input manifest](../inputs.json) identifies the model. The separate diagnostic build
was used only for the ring comparison.

- Windows 11, Core i5-14600KF, 64 GiB RAM, RTX 4070 Ti 12 GB, driver 616.56.
- Local Chat Completions, capacity 131,072, temperature 0, seed 0, thinking off, six CPU workers,
  fitted placement with adaptation enabled, default.qprof and native prefill chunk sizes.
- Fresh server per independent trial, 4 GiB RAM cache, disk cache disabled.
  Standard left `QWENSTEIN_ENGINE_GEOMETRY` unset. The server selected its standard fixed policy.
  Primary used `8gb` and Fallback used `8gb-fallback`.

|Mode|HTTP processes|Profile|Level|Reason|Selected MiB|Initial GPU experts|Pool slots incl. reserve|Chunk|Min free MiB|
|---|---|---|---|---|---|---|---|---|---|
|Standard|51|standard|primary|primary-admitted|10489|2751|[581, 1644, 558]|8192|1470|
|Primary|52|8gb|primary|primary-admitted|6656|708|[134, 461, 145]|4096|5316|
|Fallback|52|8gb|fallback|forced-fallback|6144|435|[76, 301, 90]|2048|5807|

Each pool reserved 8, 16 and 8 slots respectively. Initial resident counts equal 3,642 minus
the removed slots. Adaptation subsequently changed placement. Free VRAM refers to the physical
12 GB GPU throughout this report. No artificial memory pressure was applied. The
[known diagnostic Quick result](../static-quick/README.md) of 5,550/5,952 for Primary remains open.
This experiment did not run KLD or change thresholds.

## Performance

One K means 1,024 tokens. Each row covers three independent trials of four requests each.
All 216 requests generated 256 tokens. Context came from public Qwenstein source, documentation,
tests, Git history and file reads. TTFT measures client time to the first content or tool delta.
Warm is an exact repeat. Rates are cold medians of new tokens per prefill second and decode
steps per decode second. Memory columns show the minimum free VRAM and peak server RSS across
all four scenarios. Sampling every 200 ms may miss short peaks.

|K|Mode|Cold TTFT s|Warm TTFT s|Prefill tok/s|Decode tok/s|Min free MiB|Peak RSS GiB|
|---|---|---|---|---|---|---|---|
|4|Standard|2.37|2.33|1739|75.95|1580|21.95|
|4|Primary|2.55|2.50|1612|63.24|5414|21.97|
|4|Fallback|3.13|3.07|1313|60.52|5926|22.00|
|16|Standard|8.76|8.56|1873|74.51|1571|22.43|
|16|Primary|10.27|10.09|1596|61.72|5405|22.64|
|16|Fallback|12.60|12.38|1300|60.18|5917|22.46|
|32|Standard|17.60|8.73|1864|74.88|1580|22.62|
|32|Primary|20.75|10.31|1582|62.81|5414|22.61|
|32|Fallback|25.39|12.74|1291|60.89|5926|22.61|
|64|Standard|35.39|8.88|1852|73.79|1580|23.39|
|64|Primary|41.73|10.50|1571|62.01|5414|23.38|
|64|Fallback|50.89|12.90|1288|59.02|5926|23.38|
|96|Standard|53.36|9.02|1843|73.07|1580|23.91|
|96|Primary|62.95|10.61|1562|60.93|5414|23.90|
|96|Fallback|77.09|12.97|1276|59.28|5926|23.90|
|120|Standard|67.15|4.62|1831|72.02|1580|24.46|
|120|Primary|79.05|5.44|1555|60.77|5414|24.45|
|120|Fallback|96.48|6.66|1274|59.80|5926|24.44|

The diagnostic build overlapped part of the first 32K round and may have added CPU load.
The first 16K round ran last because prompt preparation initially missed the target length.
No request was sent with the incorrect length.

### Prefix reuse

Each cell gives median **cached tokens / newly processed tokens / TTFT in seconds**.
All cold requests started with zero cached tokens. The two extensions branch from the same
prompt. Switching branches can restore an earlier checkpoint. At 120K the +1,024 branch
restored 114,688 tokens, leaving 8,192 old tokens plus 1,024 new ones to process.
An exact repeat at 4K or 16K reused no tokens.

|K|Mode|Exact repeat|Branch +256|Branch +1.024|
|---|---|---|---|---|
|4|Standard|0 / 4096 / 2.33|4096 / 256 / 0.71|4096 / 1024 / 1.13|
|4|Primary|0 / 4096 / 2.50|4096 / 256 / 0.86|4096 / 1024 / 1.23|
|4|Fallback|0 / 4096 / 3.07|4096 / 256 / 0.83|4096 / 1024 / 1.22|
|16|Standard|0 / 16384 / 8.56|16384 / 256 / 0.71|16384 / 1024 / 1.15|
|16|Primary|0 / 16384 / 10.09|16384 / 256 / 0.85|16384 / 1024 / 1.33|
|16|Fallback|0 / 16384 / 12.38|16384 / 256 / 0.83|16384 / 1024 / 1.31|
|32|Standard|16384 / 16384 / 8.73|32768 / 256 / 0.73|16384 / 17408 / 9.78|
|32|Primary|16384 / 16384 / 10.31|32768 / 256 / 0.88|16384 / 17408 / 11.52|
|32|Fallback|16384 / 16384 / 12.74|32768 / 256 / 0.85|16384 / 17408 / 13.87|
|64|Standard|49152 / 16384 / 8.88|65536 / 256 / 0.73|49152 / 17408 / 9.94|
|64|Primary|49152 / 16384 / 10.50|65536 / 256 / 0.88|49152 / 17408 / 11.68|
|64|Fallback|49152 / 16384 / 12.90|65536 / 256 / 0.86|49152 / 17408 / 14.07|
|96|Standard|81920 / 16384 / 9.02|98304 / 256 / 0.74|81920 / 17408 / 10.10|
|96|Primary|81920 / 16384 / 10.61|98304 / 256 / 0.89|81920 / 17408 / 11.81|
|96|Fallback|81920 / 16384 / 12.97|98304 / 256 / 0.89|81920 / 17408 / 14.19|
|120|Standard|114688 / 8192 / 4.62|122880 / 256 / 0.75|114688 / 9216 / 5.71|
|120|Primary|114688 / 8192 / 5.44|122880 / 256 / 0.90|114688 / 9216 / 6.67|
|120|Fallback|114688 / 8192 / 6.66|122880 / 256 / 0.90|114688 / 9216 / 7.84|

All modes accepted 131,071 input tokens plus one output token, rejected 131,072 plus one
with HTTP 400 and served the next short request with HTTP 200 without restarting.

## Coding agent

An external client executed eight tools for listing, reading, searching, patching, writing,
testing, diff and status. The installed agent exposed unrestricted shell and file access,
so this test used a restricted client. Each trial started in a new isolated Git repository.
Diff and status compared the working files with a frozen snapshot. The agent chose its own
actions and received actual tool results. No other model supplied code or corrections.

Relay fixtures used TypeScript 5.9.3 transpiled to CommonJS and executed in QuickJS WebAssembly
without host functions. Tests checked syntax and runtime behavior. Full static type checking,
Python, Rust and production monorepos remain outside this sample. The long background supplied
upstream context rather than 96K of work on the small fixture itself.

Initial files, tasks, visible and hidden tests and shuffled mode order were frozen before testing.
Each run allowed 30 turns, 900 seconds and 6,144 generated tokens, with up to 2,048 per turn.
Elapsed time excludes server startup and hidden grading. Parallel calls count separately.

1. Fix the uncached token count.
2. Parse fragmented SSE, preserving CRLF boundaries, spaces and multiline data.
3. Add queue priorities, types, FIFO tie handling and tests.
4. Share session key normalization while preserving both public APIs.
5. Write retry tests that detect five seeded mutations.
6. Implement POST /sessions with validation.
7. Change the cancelled status display while preserving machine logs.
8. Fix a metrics build syntax error.
9. Release a failed asynchronous request while preserving coalescing.
10. Implement maxOutput validation, capacity limits, documentation and tests.

PASS requires edits, passing original, current and hidden tests, and task-specific acceptance
checks. PARTIAL denotes a working change with remaining failures on task 2. FAIL includes
regressions and missing edits. Final responses are scored separately. S, P and F stand for
Standard, Primary and Fallback.

|Task|K|Standard|Primary|Fallback|Seconds S / P / F|Failures and unfinished replies|
|---|---|---|---|---|---|---|
|1|16|PASS|PASS|PASS|16.96 / 19.93 / 22.86|—|
|2|16|PASS|PARTIAL|PARTIAL|64.37 / 112.38 / 45.56|P generation limit · agent tests failed, F whitespace|
|3|16|PASS|PASS|PASS|46.03 / 51.25 / 61.48|F tool markup error|
|4|16|PASS|PASS|PASS|20.50 / 22.97 / 25.41|—|
|5|16|PASS|PASS|PASS|25.11 / 28.97 / 39.16|—|
|6|16|PASS|PASS|FAIL|22.36 / 26.10 / 13.07|F text only|
|7|16|FAIL|PASS|PASS|20.79 / 25.07 / 22.89|S machine logs changed|
|8|16|FAIL|PASS|PASS|9.25 / 19.46 / 18.27|S tool markup error|
|9|16|PASS|PASS|PASS|47.66 / 23.38 / 24.18|—|
|10|16|PASS|PASS|PASS|35.70 / 42.98 / 50.75|—|
|1|96|PASS|PASS|PASS|60.36 / 75.02 / 88.59|—|
|2|96|PARTIAL|PARTIAL|PASS|113.14 / 80.16 / 111.41|S 30 turns · agent tests failed, P event boundaries|
|3|96|PASS|PASS|PASS|78.48 / 106.25 / 104.24|—|
|4|96|PASS|PASS|PASS|66.05 / 78.45 / 89.94|—|
|5|96|PASS|PASS|PASS|69.74 / 82.72 / 99.80|—|
|6|96|PASS|PASS|PASS|65.93 / 91.88 / 98.50|—|
|7|96|PASS|PASS|PASS|74.09 / 87.09 / 115.37|—|
|8|96|PASS|PASS|PASS|61.31 / 69.85 / 83.22|—|
|9|96|PASS|PASS|FAIL|74.00 / 83.84 / 77.76|F text only|
|10|96|PASS|PASS|PASS|80.67 / 95.07 / 106.49|—|

### Efficiency across 16K and 96K

|Metric|Standard|Primary|Fallback|
|---|---|---|---|
|PASS|17/20 (85%)|18/20 (90%)|17/20 (85%)|
|PARTIAL|1/20 (5%)|2/20 (10%)|1/20 (5%)|
|FAIL|2/20 (10%)|0/20 (0%)|2/20 (10%)|
|PASS with final answer|17|18|16|
|Mean elapsed s|52.63|61.14|64.95|
|Median elapsed s|60.83|72.44|69.62|
|Median inter-turn TTFT s|0.57|0.66|0.56|
|Median time to first complete call s|53.83|37.49|45.49|
|Tool calls|231|219|180|
|Tool errors|2|0|3|
|Valid calls %|99.13|100.00|98.33|
|Token reuse after first turn %|99.87|99.86|99.82|
|Median new tokens per follow-up|23.00|20.00|20.00|
|Repeated call loops|1|0|0|
|No edits|1|0|2|
|False test claims detected|0|0|0|
|Extra CHANGES.md files|0|1|1|
|Failed to passing test transitions|6|5|1|
|Server stream errors|1|0|1|
|CUDA errors|0|0|0|
|Continuous session s|—|1837.79|1816.93|

All 20 attempts per mode contribute to elapsed times, including early failures. Comparing
only tasks both modes passed, the median per-task slowdown was 17.5% for Primary (16 pairs)
and 36.0% for Fallback (14 pairs) relative to Standard.

|K|Primary vs Standard|Fallback vs Standard|
|---|---|---|
|16|7 pairs, +15.35%|6 pairs, +34.17%|
|96|9 pairs, +18.60%|8 pairs, +39.63%|

|Modes passing code acceptance|Context / task|
|---|---|
|All three|16K/1, 16K/3, 16K/4, 16K/5, 16K/9, 16K/10, 96K/1, 96K/3, 96K/4, 96K/5, 96K/6, 96K/7, 96K/8, 96K/10|
|Standard only|16K/2|
|Standard and Primary|16K/6, 96K/9|
|Standard and Fallback|none|
|Primary and Fallback|16K/7, 16K/8|
|Primary only|none|
|Fallback only|96K/2|
|None|none|

Valid-call rates use received structured calls. Bad paths, arguments and unknown tools count
as errors. Streams failing before a call was formed count separately. Cache reuse divides
total cached tokens by total prompt tokens after the first turn. A loop means three consecutive
repetitions of the same sequence of one to four calls and arguments. This misses some semantic loops.
Visible tests moving from failure to success give a lower bound on self-correction.
A filter checked common English test success claims against actual test runs. Passing visible
tests while failing hidden checks does not imply fabricated test output. Extra CHANGES.md files
flag potentially unnecessary edits. Acceptance tests cannot establish correctness beyond their coverage.

## Near capacity

|Task|K|Standard|Primary|Fallback|Seconds S / P / F|Failures and unfinished replies|
|---|---|---|---|---|---|---|
|1|112|PASS|PASS|PASS|70.17 / 89.09 / 110.48|—|
|7|112|FAIL|PASS|PASS|63.12 / 91.99 / 111.13|S text only|
|8|112|PASS|PASS|PASS|69.92 / 81.54 / 97.93|—|
|1|120|PASS|PASS|PASS|79.12 / 90.92 / 114.88|—|
|7|120|FAIL|PASS|PASS|87.90 / 112.22 / 114.45|S 30 turns, P 30 turns|
|8|120|PASS|PASS|PASS|73.26 / 85.52 / 103.23|—|

On task 7 at 120K, Standard performed 20 searches without editing. Primary repeatedly ran
tests and diff after making the right change. Both reached 30 turns. The largest prompt reached
126,118 tokens, so client recovery from a completely full window remains untested.

## Recall across long contexts

Task 11 required an adapter with a specific signature, return contract, option and default,
blank-key handling and a protected legacy file. The five notes appeared roughly 0.6–1.1%,
24–25%, 49–50%, 73–76% and 99.9% through the prompt. Execution and file integrity were checked.

|Task|K|Standard|Primary|Fallback|Seconds S / P / F|Failures and unfinished replies|
|---|---|---|---|---|---|---|
|11|64|PASS|PASS|PASS|49.14 / 66.00 / 64.00|—|
|11|96|PASS|PASS|PASS|64.11 / 83.53 / 98.54|—|
|11|120|PASS|PASS|PASS|76.51 / 91.11 / 119.25|—|

## Tool calling

|Check|Standard|Primary|Fallback|
|---|---|---|---|
|Single read over SSE|PASS|PASS|PASS|
|Single read via plain JSON|PASS|PASS|PASS|
|Nested object, Russian text, quotes and multiline code|PASS|PASS|PASS|
|Sequential reads, long result and last line|PASS|PASS|PASS|
|Recover from wrong path and record result|PASS|PASS|PASS|
|Original prompt, 122.880 tokens|Text, stop|Call and correct answer|Text, stop|
|Clarified prompt, 122.880 tokens|SSE markup error|Call and correct answer|Call and correct answer|

The two [earlier synthetic prompts](../report.md) were checked against their saved token IDs
and hashes. Each cell used one cold run. The original instruction explicitly required a file
read, though the protocol did not force tool selection. Two ordinary stop responses contained
no structured call. On the clarified Standard request the server returned HTTP 200 followed by
an SSE error and logged `invalid Qwen4 tool-call markup`. The client never received a complete
call. Separating model output errors from parser errors requires tokens captured before parsing.
All three successful continuations reused 122,906 tokens and processed 20 new ones.
Plain JSON covered receiving a call. SSE covered the full loop.

## Shared prefill ring parity

A separate diagnostic worktree at `258628e` kept the shared-ring policy enabled in both variants.
A used one bank. B allocated two extra physical banks (239,075,328 bytes) outside the expert
budget and kept the largest bank inside the original lease. Logical leases were 1,328 and
768 MiB, with 4,096 and 2,048 token chunks respectively. Geometry, slot counts and the sequence
of lease and overwrite sizes matched within each budget. The profile, mask logic and projection
order were unchanged. Placement maps were not independently dumped byte for byte.

The canonical JSON SHA-256 of the 122,880 input IDs was
`324a1434e9520812fd29290a96b2bc17289693724979fceba1d77e84b5d6508d`.
The comparison hashed every emitted vector of 248,320 FP32 logits at chunk boundaries and
all 32 forced decode steps. It also hashed exported KV history and indices, GDN state, PLE
and cursors after cold prefill, decode, checkpoint restore plus 1,024 new tokens, and a full
retry after cancellation. Cancellation at the first ready chunk callback returned an error
and reset position to zero. Normal prefill does not emit logits for every intermediate row.

|Mode|A/A|B/B|A/B|Prefill + decode vectors per run|State + KV snapshots|Verdict|
|---|---|---|---|---|---|---|
|Primary|match|match|match|62 + 32|4 + 4|PASS|
|Fallback|match|match|match|122 + 32|4 + 4|PASS|

All eight runs exited with code zero. No emitted vector or exported state diverged within
a budget. This check ran separately from timing and does not cover every internal tensor.

## Continuous operation

Each mode kept one server alive. The client disconnected after 32 content events, sent an empty
history and then a valid request. Only the deliberate cancellation left a generation unfinished.
The agent cycled through fresh copies of the ten projects while accumulating conversation history.
A new history started above 119,000 tokens or after an unfinished dialogue. Counts include the
initial history. Repeated tasks are excluded from the independent quality sample.

|Mode|Seconds|Stages|PASS|Histories|Max prompt|Cancelled|Bad request|Recovery|
|---|---|---|---|---|---|---|---|---|
|Primary|1837.79|72|65|8|119223|1|400|200|
|Fallback|1816.93|60|48|7|120573|1|400|200|

|Mode|Start min|Turns|Inter-turn TTFT s|Decode tok/s|Reuse %|Min free MiB|Peak RSS GiB|
|---|---|---|---|---|---|---|---|
|Primary|0|83|0.70|62.08|99.88|5316|24.31|
|Primary|5|98|0.67|62.12|99.89|5316|24.32|
|Primary|10|104|0.71|62.41|99.87|5316|24.32|
|Primary|15|99|0.72|61.91|99.88|5316|24.32|
|Primary|20|105|0.72|62.39|99.89|5316|24.32|
|Primary|25|100|0.69|62.04|99.88|5316|24.32|
|Fallback|0|65|0.71|59.59|99.92|5828|24.20|
|Fallback|5|85|0.60|59.96|99.88|5807|24.37|
|Fallback|10|86|0.60|60.28|99.89|5807|24.37|
|Fallback|15|86|0.56|60.10|99.89|5807|24.37|
|Fallback|20|85|0.58|59.95|99.88|5807|24.37|
|Fallback|25|82|0.58|59.92|99.89|5807|24.37|

These are complete five-minute intervals. Reuse covers follow-up turns within a stage.
Decode rates are medians over completed turns. Fallback RSS grew by about 0.18 GiB early
and then stabilized. Neither mode showed sustained slowdown, steadily growing memory,
hangs, CUDA failures or obvious synchronization errors. Longer runs could still expose leaks.
Matching token counts alone cannot establish internal state integrity.
## Failure cases and next checks

Use the task numbers above with the indicated initial context and mode, starting from a clean
fixture. For follow-ups, replay the preceding turns as well. These observations include errors
in code written by the agent. They do not by themselves establish engine defects.

| Scenario | Observation | Next check |
|---|---|---|
| 16K task 8 S, 16K task 3 F, clarified prompt S | Incomplete or invalid call markup. The Fallback patch already passed. | Compare pre-parser tokens with the raw SSE stream. |
| Original prompt S and F | Text stop despite a required read. | Test mandatory tool selection and client handling of missing actions. |
| 16K task 6 F, 96K task 9 F, 112K task 7 S | Announced work without calling a tool or editing. | Detect completion without action. |
| 16K task 7 S | Display change also altered machine logs. | Exercise UI and log paths independently. |
| 16K task 2 P/F, 96K task 2 S/P | Lost spaces, merged events or incorrect new tests. | Split CRLF at every offset and check whitespace. |
| 96K task 2 S, 120K task 7 P/S | Repeated writes, checks or searches reached 30 turns. | Detect repeated calls without changes to the diff. |
| 96K task 7 F and other invalid calls | Unknown run_file, bad paths or arguments. | Validate calls against tool schemas. |
| Continuous task 10 | Primary accepted null as an omitted maxOutput seven times, Fallback six times. Visible tests passed. | Include null in client acceptance tests and compare with isolated task 10. |
| Continuous task 2 F | All six solutions were partial, including a split multiline event. | Replay the same history and fragments. |
| Exact repeat and +1,024 branch | A partial checkpoint restore added prefill work. | Trace selection of the closest reusable checkpoint. |

## Implications for issue #32

1. **Everyday use.** Primary is practical for interactive edits with a warm history. Cold 120K
   starts take roughly 79 seconds. Autonomous edits still need acceptance tests and completion checks.
2. **Time cost.** Primary took about 18% longer on jointly solved tasks. Its median inter-turn
   TTFT was 0.66 seconds. Reusing the right prefix matters more than the nominal context length.
3. **Code quality.** The sample shows no consistent loss from the smaller budgets. Individual
   failures matter, especially fragmented SSE parsing. Larger projects and more languages need testing.
4. **Tools.** Most received calls were valid. Missing actions, loops and markup errors remain
   possible even with a high valid-call rate.
5. **Cache.** Sequential agent turns reused more than 99.8% of prompt tokens. Exact repeats
   and branch switches could still cost several seconds.
6. **Long contexts.** No engine failure was isolated to contexts above 64K or 96K. Repetition
   occurred at 120K and at shorter lengths. All nine distributed-requirement tests passed.
7. **Default.** Prefer Primary when admitted. Fallback reduces the logical budget by another
   512 MiB at the cost of slower cold prefill.
8. **Release.** No new shared-ring blocker surfaced. The known diagnostic Quick failure,
   tool markup errors, unfinished conversations and physical 8 GB qualification remain open.
   Existing release criteria still apply.
9. **Physical GPUs.** On RTX 3060 Ti, 3070, 4060 and 4060 Ti 8 GB, check allocation and
   automatic budget selection, WDDM dedicated and shared memory, desktop headroom, PCIe and
   host memory, sustained 120K work, cancellation, continuation and the same agent tasks.
10. **Priorities.** Reduce redundant prefill on branch switches, then improve cold prefill with
    fewer resident experts. On the client, handle interrupted SSE explicitly and detect no-action
    stops and repeated calls without progress.

This public report contains aggregate measurements and failure descriptions. The local evidence
includes 60 main trials, 18 near-capacity trials, nine recall trials and 132 continuous-session
stages. Raw prompts, traces, fixture repositories, diagnostic changes and machine-local files
are excluded from this publication.
