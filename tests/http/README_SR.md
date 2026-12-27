# Provera HTTP-a

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Lokalni testovi proveravaju HTTP format, tok odgovora, otkazivanje, oporavak i odgovore na greške. Za GPU koristite izolovanu verziju i proverene datoteke modela. Postavite `$BuildHash` na SHA-256 datoteke build.json.

~~~powershell
python -B -m unittest discover -s tests/http
python -I -B tests/http/http_suite.py ..\http --inputs-root .. --build-manifest ..\build-test\build.json --build-sha256 $BuildHash --source-sha (git rev-parse HEAD) --seconds 900
~~~

Za unapred utvrđen zahtev reserve_vials navedite zajedno `--tool-request FILE --tool-sha256 HASH`. Bez njega taj slučaj dobija oznaku `not_run`. Ubrizgavanje grešaka zahteva spoljni alat.
