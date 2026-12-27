# Live runtime tests

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Run offline stream and cancellation checks, then optionally exercise a verified Windows build for an hour. Use a new output directory and the SHA-256 of build.json.

~~~powershell
python -B -m unittest discover -s tests/live
python -I -B tests/soak/short.py --workspace .. --source . --build ..\build-test\build.json --out ..\soak --sha (git rev-parse HEAD) --build-sha256 $BuildHash --seconds 3600
~~~

Long sessions use restored regression inputs. See `python -I -B tests/live/night_sessions.py --help`. The [night analysis](../soak/night.py) needs separate control samples. Live browser and terminal qualification requires external recordings.
