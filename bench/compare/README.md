# OpenCode regression on Qwenstein

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

The [Quick diagnostic](../quick.py) uses the local server launcher. This directory also contains loopback replay, timing, scheduling and tool-call tests. Historical recordings, build registrations and the scoring driver are kept separately.

## Verified patches per hour

Run from the repository root with Python 3.12. The first command grades known good and bad patches in fresh folders. Times in this demo are synthetic. The second regenerates `summary.md` offline from `manifest.json` and `attempts.jsonl`.

~~~sh
python -I -B bench/compare/patches.py demo ../controls
python -I -B bench/compare/patches.py report ../controls
~~~

For live trials, prepare a private `../engines.json` with trusted absolute paths. Replace the placeholders in angle brackets and check both server commands on the same GPU. Keep the brace placeholders. Pin matching builds, model, KV format and placement per [#27](https://github.com/rislanov/qwenstein/issues/27). The example arguments need hardware validation.

~~~json
{
  "repeats": 2,
  "opencode": "<OpenCode>",
  "gguf": ["<shard1>", "<shard2>"],
  "qwenstein": ["<Qwenstein>", "serve", "{first}", "{second}", "{port}", "{capacity}"],
  "llama.cpp": ["<llama-server>", "--host", "127.0.0.1", "--port", "{port}", "--alias", "qwen4-local", "--model", "{first}", "--ctx-size", "{capacity}", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
}
~~~

Use OpenCode 2 with `--standalone run`. Version 1.19.6 fails preflight. Check the client against a mock provider before registration. Use fresh directories outside the checkout.

~~~sh
python -I -B bench/compare/patches.py preflight ../client --config ../engines.json
python -I -B bench/compare/patches.py register ../trials --config ../engines.json
python -I -B bench/compare/patches.py run ../trials --config ../engines.json
python -I -B bench/compare/patches.py report ../trials
~~~

Registration freezes file hashes, budgets and order. Each repeat reverses engine order. Each attempt starts a server, isolated client and workspace. Use an isolated test machine. File permissions and the restricted Python checker do not provide OS isolation. The client must reproduce the failure, edit allowed files, pass visible checks and continue after a tool result. Hidden cases run separately. Tasks cover a unit test, a build log, two files and a generated archive with rules at the start, middle and end. For the [repository task](https://github.com/rislanov/qwenstein/issues/13), 128K and 256K mean capacity. Inspect actual prompt counts separately.

Only publish the three report files after review. Keep `private/`, config and cancellation output local. Every attempt counts, including server startup, grading, shutdown and failures. Zero solves leave time per patch undefined. Incomplete series have no aggregate rates. Tool errors include failed checks reported by the client. Post-tool latency runs from request receipt to first content or tool call. Missing counters show as `n/a`. Replay requires explicit `usage.prompt_tokens_details.replayed_tokens`. Missing completion counts prevent a solved verdict. Keep HTTP replay timings separate.

For a separate [cancellation diagnostic](https://github.com/rislanov/qwenstein/issues/12) against a running server, close the stream after the first visible content and retry the same request. Inspect `retry.json` and server logs for actual cancellation and restoration. Repeat at 262144 in a new directory. This checks transport only.

~~~sh
python -I -B bench/compare/patches.py cancel ../retry --port 8080 --capacity 131072
~~~

### Windows hardware run

[50 live attempts](patch-sample/summary.md) used the same RTX 4070 Ti 12 GB, the pinned GGUF shards, Q8_0 KV and five repeats (AB BA AB BA AB). Both engines passed the three shorter tasks five times each. Neither produced a verified repository repair. Qwenstein hit permission denials at 128K and failed hidden cases at 256K. llama.cpp hit denials at both depths. A denial can invalidate a trajectory even if a later visible test passes. Budget and permission interruptions count in the denominator. Tool errors count CLI error events. A failing test can still be a completed shell action. The tool limit is checked from history and during grading. The proxy checks output budgets before forwarding and requires temperature zero and thinking off.

The unmodified client request renders differently. Qwenstein retained six false strict flags that llama.cpp omitted. Initial repository inputs were 89514/176890 and 89484/176860 tokens respectively. Compare each cost only within its recorded setup. There is no paired speed verdict or explicit replay count. The first interrupted pilot (three unscored records and one interrupted in progress) exposed Linux absolute paths rejected by Windows. The final series used a fresh registration with identical order and budgets. Its launcher mapped only the exact guest project directory and known project files to relative paths for grading.

The source revisions and hashes below identify this run. The registered OpenCode hash identifies the private launcher. It ran OpenCode 2.7.0 as an unprivileged user in a fresh WSL2 mount, PID and network namespace, with no Windows drives, a temporary workspace and a loopback relay. The launcher is external. For offline regeneration copy manifest.json and attempts.jsonl from patch-sample to a new folder and run the report command there.

- Qwenstein `2acda54d26c417f44aaa28ce2bb5970cc5d33176`
- llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` (CUDA SM 89, `-lv 4`)
- OpenCode linux-x64-musl SHA-256 `a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544`

Regrade the 35 submitted patches offline using the six distinct candidate sets in `patch-sample/candidates.json`. The 15 permission interruptions never reached hidden grading.

~~~sh
python -I -B -m unittest discover -s bench/compare -p test_patches.py -k regrade_sample
~~~

## Offline tests

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## OpenCode repository task

The agent had to fix the page allocator in `solution.py` using rules scattered through a long project history. It had to reproduce the failure, edit only that file and rerun the check. At 128K, OpenCode blocked an unexpected command before scoring. At 256K, the proposed fix failed the hidden tests. The session replay timings in the [benchmark results](../README.md) measure a different workload.

The offline tests above use a fixture client. To run [the task harness](live.py) with OpenCode, pass the path to the executable as `opencode=...` to both `preflight` and `run`. Both return `UNSUPPORTED` if the path is missing or does not point to a file. Preflight checks the client against a mock provider. Only `run` forwards requests to the local server.
