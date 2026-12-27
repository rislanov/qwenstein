# Provera na test računaru

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Javni spisak hardverskih testova je u [cases.json](../selectors/cases.json). Izvorne numeričke reference, GPU tragovi, simulacije grešaka i kontrolne verzije čuvaju se zasebno. Nivo 0 ne proverava GPU. Preskočeni test kašnjenja jednog promašaja pretpostavlja šest jezgara visokih performansi i 67,507 GB/s memorijskog protoka.

Test gated delta na nivou 1, koji se podrazumevano preskače, čita referentne datoteke GGML-a iz direktorijuma navedenog u `QWENSTEIN_GDN_FIXTURE`. Generator pomenut u izlazu testa čuva se zasebno.

## Stabilnost verzije 0.1.0

Kandidat je prošao regresione testove izvršavanja modela i proveru numeričke tačnosti, ali nije prošao proveru stabilnosti na test računaru.

### Ranije provere stabilnosti

Prethodni kandidat nije prošao proveru na hardveru. Za ponovljene zahteve posle otkazivanja merili smo vreme do prvog tokena (TTFT) u tri para ranih i kasnih zahteva po sesiji. Tabela prikazuje prekoračenja granice. Za svaki par podelili smo kasnije vreme ranijim i iz medijane ta tri odnosa izračunali rast po sesiji.

| Merenje | Kontekst | Rast TTFT | Granica |
|---|---:|---:|---:|
| Kandidat, merenje 4 | 128K | +5,76% | 4% |
| Kontrolna verzija, merenje 1 | 256K | +6,86% | 5% |
| Kontrolna verzija, dijagnostičko merenje 5 | 256K | +9,93% | 5% |
| Zasebno ranije merenje | 128K | +7,01% | 4% |

Kontrolno merenje 3 zaustavljeno je pre pokretanja modela. Merenje 5 služilo je samo za dijagnostiku i nije ga zamenilo. Procenti prikazuju promene unutar svake sesije. Ovi rezultati ne dokazuju pogoršanje u odnosu na kontrolnu verziju.

U zasebnom ranijem kratkom testu količina slobodne video-memorije smanjila se za 37,5 MiB tokom kompilacije u pozadini, uz granicu od 16 MiB. Uzrok nije poznat. To samo po sebi ne potvrđuje curenje memorije.

[HTTP](../http/README_SR.md) · [KLD](../quality/kld/README_SR.md) · [Live](../live/README_SR.md) · [Lokalna izgradnja](../../docs/development_SR.md)
