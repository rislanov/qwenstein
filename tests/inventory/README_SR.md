# Registar testova

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Nivo 0 poredi pronađene testove sa [manifest.csv](manifest.csv). Navedite Python modul i unittest identifikator, Node modul i TAP naslov ili Cargo cilj i tačno libtest ime. Uključite i ignorisane i opcione Rust testove. Ostale obavezne nivoe pokrenite zasebno prema [uputstvu za testiranje](../stand/README_SR.md).

Za zasebnu proveru na Windowsu podesite okruženje za izvornu izgradnju, Python 3.12 i Node.js 20+. Pokrenite iz korena repozitorijuma sa novim susednim direktorijumom za svaku verziju. Uz `--rust` navedite aktuelni Cargo JSONL. Izostavite `--run-rust` samo za pregled spiskova bez pokretanja Rust testova.

Prvo napravite [izdanje za Windows](../../docs/development_SR.md) u podrazumevanom izlaznom direktorijumu.

~~~powershell
$bin = (Resolve-Path target/dist/bin).Path
$env:QWENSTEIN_GGML_LIB_DIR = $bin
$env:QWENSTEIN_ENGINE_LIB_DIR = $bin
$env:PATH = "$bin;$env:PATH"
python -I -B tests/inventory/check.py --offline ../proof/offline
cargo test --locked --release --features runtime --all-targets --no-run --message-format=json-render-diagnostics > ../proof/build.jsonl
python -I -B tests/inventory/check.py --rust ../proof/rust --build ../proof/build.jsonl --run-rust
~~~

[Spisak selektora](../selectors/cases.json) čuva imena i nivoe testova. Putanje do privatnih podataka i planovi pokretanja čuvaju se odvojeno.
