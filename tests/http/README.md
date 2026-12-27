# HTTP correctness

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Offline tests cover HTTP framing, streaming, cancellation, recovery and fault responses. For a running GPU test use an isolated build and verified model files. Set `$BuildHash` to the SHA-256 of build.json.

~~~powershell
python -B -m unittest discover -s tests/http
python -I -B tests/http/http_suite.py ..\http --inputs-root .. --build-manifest ..\build-test\build.json --build-sha256 $BuildHash --source-sha (git rev-parse HEAD) --seconds 900
~~~

Only supply `--tool-request FILE --tool-sha256 HASH` together for a frozen reserve_vials request. Without it the tool case is marked `not_run`. Fault injection requires an external harness.
