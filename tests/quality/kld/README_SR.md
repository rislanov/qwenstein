# Full KLD

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Za obnovu 45.056 tokena koristite Python 3.12, `tiktoken==0.11.0`, llama.cpp na `aa16847d7c49c1094d076dc8e1cdd2413b485a98` i direktorijum sa `tokenization_qwen4.py` i `tiktoken.model` iz [registra](../../../inputs.lock.json). Skripta proverava oba heša i poredi bajtove rezultata.

~~~sh
python -I -B tests/quality/kld/rebuild.py --llama LLAMA_DIR --oracle ORACLE_DIR
~~~

[Generator](rebuild.py) uzima po 4.096 tokena koda (CRLF), rotira četiri primera razgovora i uzima po 1.024 tokena originalnih tekstova (LF). Mešoviti nizovi spajaju delove koda i razgovora. Posle prvih 64 tokena svakog primera Quick ocenjuje 5.952 pozicije, a Full 43.776.

[Priprema CPU referenci](../../../docs/restore_SR.md)

Na istom računaru za svaku verziju redom pokrenite `preflight`, `run` i `audit`. Za svaki `run` izaberite nov direktorijum, a za `audit` upotrebite direktorijum tog merenja. U obrascima ispod navedite putanju do manifesta verzije, njegov SHA-256 i pun SHA revizije izvornog koda (`FULL_SHA`).

1. **Kontrola.** Za `CONTROL_SHA` navedite reviziju nezavisne kontrolne verzije. Unesite isti SHA za `FULL_SHA` i dodajte `--record-control` u sve tri komande.
2. **Provera.** Pre merenja kandidata proverite reviziju, ulazne podatke i rezultate kontrole. Na referentnom računaru uporedite mean, p99 i top-1 sa nezaokruženim vrednostima polja `baseline` u datoteci [thresholds.json](thresholds.json). Ispitajte razlike pre nego što odobrite SHA-256 kontrolnog izveštaja `receipt.json`. Skripta primenjuje propisane tolerancije na osnovne vrednosti.
3. **Kandidat.** Zadržite isti `CONTROL_SHA`. Za `FULL_SHA` navedite drugu reviziju iz koje je izgrađen kandidat. U sve tri komande zamenite `--record-control` opcijama `--control REF_DIR/receipt.json --control-sha256 APPROVED_HASH`. Sačuvajte datoteke kontrolnog merenja uz njegov izveštaj.

Skripta koristi reviziju kontrole i heš izveštaja koje navedete. Broj pozicija, mean, p99, p999 i top-1 moraju se tačno podudarati kod kandidata i kontrole.

~~~text
python -I -B tests/quality/kld/full_kld.py preflight --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA
python -I -B tests/quality/kld/full_kld.py run --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR --timeout-s SECONDS
python -I -B tests/quality/kld/full_kld.py audit --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR
~~~

## Kalibracija na referentnom sistemu

| 4K | Mean KLD | p99 | p999 | Top-1 |
|---|---:|---:|---:|---:|
| [llama.cpp N0](n0.json) | 0.06955378 | 1.40328826 | 4.24590695 | 0.93784265 |
| Qwenstein Quick | 0.05626396 | 1.10772081 | 3.60411519 | 0.94052419 |
| [Qwenstein Full](thresholds.json) | 0.06580164 | 1.26188537 | 4.16425219 | 0.94113213 |
