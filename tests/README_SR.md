# Izbor provera

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Za ove provere dovoljni su Python 3.12, Node.js 20+ i Git. Model, CUDA i mreža nisu potrebni. Pokrenite komande iz korena repozitorijuma i navedite nov direktorijum za rezultate.

```sh
python -I -B scripts/check-fixtures.py
python -I -B tests/links/check_links.py
python -I -B tests/inventory/check.py --offline ../offline
```

Komande proveravaju datoteke i veze i pokreću testove za Python i Node. Puni Level 0 pokreće i Rust testove na čistoj verziji. Koristite [izgradnju iz izvornog koda na Windowsu](../docs/development_SR.md) ili CI proveru na Linuxu.

| Nivo | Provere |
| --- | --- |
| 0 | Rust, Python i Node, formatiranje, statička analiza, veze i heševi. [GitHub Actions](../.github/workflows/level-0.yml) pokreće Linux Level 0 kada se PR za `main` otvori, ponovo otvori, ažurira ili označi kao Ready for review. Preskače nacrte i podržava ručno pokretanje. |
| 1 | Težine, raspored tenzora i tokenizator. Potrebne su ranije snimljene numeričke reference. |
| 2 | CUDA u poređenju sa skalarnim kodom, tragovima i GGML. Za proveru su potrebni projektor i ranije snimljene reference. |
| 3 | Oporavak od grešaka, RAM, disk, HTTP, SSE, Live i brojači. Potrebni su testno okruženje održavalaca i posebni ulazni podaci. |

Ovde `scripts/test.ps1` pokreće samo nivo 0. Registracija nivoa 1–3 omogućava proveru spiska preskočenih testova.

[Hardverske provere](stand/README_SR.md) · [Reference](../docs/restore_SR.md)

[Inventory](inventory/README_SR.md) · [HTTP](http/README_SR.md) · [Live](live/README_SR.md) · [KLD](quality/kld/README_SR.md) · [C1′](quality/c1/README_SR.md) · [Performance](performance/README_SR.md)

## Oznake testova

- **C1′** — Uparene provere poziva alata i odgovora na skupu zadataka.
- **G9** — HTTP test u tri koraka sa dva poziva alata u kontekstu od 128K.
- **N0** — Referentni rezultati llama.cpp za poređenje izlaznih raspodela.
- **M21** — Ponavljanje snimljenih identifikatora tokena radi provere determinističkog prilagođavanja rasporeda eksperata.
- **Tier B** — Granice odstupanja raspodela i podudaranja tokena sa referentnim rezultatima CPU-a.
- **[`c6_tests.rs`](../src/engine/tests/c6_tests.rs)** — Testovi predaje poslova između CPU-a i GPU-a, isteka vremena i otkaza radnih niti.
