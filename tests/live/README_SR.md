# Provera režima Live

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Proverite tok i otkazivanje lokalno. Zatim po želji proverite stabilnost Windows verzije tokom jednog sata. Potrebni su nov izlazni direktorijum i SHA-256 datoteke build.json.

~~~powershell
python -B -m unittest discover -s tests/live
python -I -B tests/soak/short.py --workspace .. --source . --build ..\build-test\build.json --out ..\soak --sha (git rev-parse HEAD) --build-sha256 $BuildHash --seconds 3600
~~~

Duge sesije koriste obnovljene ulaze regresije. Pogledajte `python -I -B tests/live/night_sessions.py --help`. [Noćna analiza](../soak/night.py) traži posebne kontrolne uzorke. Provera u pregledaču i terminalu traži spoljne snimke.
