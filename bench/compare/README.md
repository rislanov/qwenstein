# OpenCode regression on Qwenstein

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

The [Quick diagnostic](../quick.py) uses the local server launcher. This directory also contains loopback replay, timing, scheduling and tool-call tests. Historical recordings, build registrations and the scoring driver are kept separately.

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## OpenCode repository task

The agent had to fix the page allocator in `solution.py` using rules scattered through a long project history. It had to reproduce the failure, edit only that file and rerun the check. At 128K, OpenCode blocked an unexpected command before scoring. At 256K, the proposed fix failed the hidden tests. The session replay timings in the [benchmark results](../README.md) measure a different workload.

The offline tests above use a fixture client. To run [the task harness](live.py) with OpenCode, pass the path to the executable as `opencode=...` to both `preflight` and `run`. Both return `UNSUPPORTED` if the path is missing or does not point to a file. Preflight checks the client against a mock provider. Only `run` forwards requests to the local server.
