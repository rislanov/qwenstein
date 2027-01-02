# Pregled eksperimenata

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

## Zaključci istraživanja

Svaki red vodi do prijave ili PR-a sa opisom eksperimenta. Datumi se odnose na zapise u [dnevniku istraživanja](../../CONTRIBUTING_SR.md#kako-zabeležiti-eksperiment). A je osnovna varijanta, a B ispitivana.

| Datum zapisa | Varijanta | Zaključak i sledeći korak |
|---|---|---|
| 2027-01-01 | [Ponavljanje istog zahteva posle prekida (#62)](https://github.com/rislanov/qwenstein/pull/62) | Prihvaćeno, dostupno u aktuelnom izvornom kodu. Medijana vremena do prvog vidljivog teksta pri ponavljanju pala je sa 45,091 na 0,047 s na 128K i sa 92,329 na 0,052 s na 256K. Po šest naizmeničnih parova za svaku dubinu, svi sa istim odgovorom. Rezultat važi samo za isti zahtev posle prekida tokom slanja odgovora. U zasebnom opterećenju sa alatima na 128K, 12 parova ne isključuje rast ukupnog vremena od 2%. Sledeći korak je provera ponavljanja posle završenog odgovora u [#46](https://github.com/rislanov/qwenstein/issues/46). |
| 2026-12-30 | [Učitavanje unapred u keš CPU-a pri 128K (#48)](https://github.com/rislanov/qwenstein/issues/48) | *Retrospektiva.* Medijana brzine generisanja porasla je sa 60,608 na 62,522 tokena/s, ali je vreme u paru AB poraslo za 0,2%, a u paru BA se skratilo za 6,2%. Bio je potreban dobitak veći od 1% u oba redosleda. Odluka nije zabeležena. Sledeći korak je procena koliko se može skratiti čekanje na CPU. |
| 2026-12-30 | [Ograničenje broja zamena eksperata A2 pri 256K (#47)](https://github.com/rislanov/qwenstein/issues/47) | *Retrospektiva.* Sa povećanjem ograničenja sa 8 na 16 broj promašaja na CPU-u opao je za 17%, a brzina generisanja sa 65,597 na 64,710 tokena/s. Izmeren je samo jedan par BA. Uticaj redosleda pokretanja nije poznat. Ograničenje je ostalo na 8. Za zaključak o brzini potrebna su oba redosleda. |

## Merenja pre prvog izdanja na RTX 4070 Ti

Rezultati se odnose na navedena opterećenja. U ovim testovima `fitted A2` označava prilagodljiv raspored eksperata prema priloženom profilu i dostupnoj video-memoriji.

| Hipoteza i opterećenje | Poređenje | Ishod |
|---|---|---|
| Fitted A2 treba da ubrza dekodiranje. Fiksni snimak 128K, statički → A2 | 62.03 → 75.38 tok/s | Podrazumevano kada ima memorije. |
| Ponovna upotreba prefiksa treba da ubrza drugi korak bez zaglavlja sesije. 128K HTTP, prvi sadržajni SSE događaj, pre → posle | 49.518 → 0.205 s | Prihvaćeno. |
| Nacrti MTP treba da ubrzaju C1′ u odnosu na dekodiranje po jednom tokenu | 1.037× < 1.10× | Zatvoreno. |
| Pretraga istorije treba da ubrza ponavljanja. Fiksni ulaz / skup zadataka na 3514 mesta. Pun profil nije obezbedio rezervu VRAM-a. | 1.006× / 0.930× | Zatvoreno. |
| Dodatni prolazi treba da poboljšaju kvalitet. RustingStrata 4K greedy T1/T2/T3, HumanEval i C1′ | 75/80 → 74/80 → 74/80 · 102/112 → 105/112 → 100/112 · HumanEval 54.924/40.275/31.523 tok/s | Zatvoreno. |
| Objava A2 posle 2 umesto 4 tokena treba da uštedi 3%. Upareni test od 2048 koraka na 128K / 256K | B/A 0.99922 / 0.99539 · Δ argmax 107 / 111 | Odbačeno. |
| Učitavanje na zahtev treba da skrati obradu uz zagrejan keš. 128K +103 ID, isključeno → uključeno. 4K +19 ID pre migracija | 0.701 → 0.549 s · 4K +4.91% > 2% | Samo po izboru. |
| Da li Qwenstein skraćuje ukupno HTTP vreme? Medijane tri ponavljanja OpenCode. Redom Qwenstein, Strata, RustingStrata, llama.cpp | 33.06 · 35.31 · 43.52 · 58.92 s | Najkraće ukupno vreme, Strata brža do prvog fragmenta posle alata. |
| Da li bi uklanjanje obrade ulaza dostiglo cilj za OpenCode? Sedam kratkih koraka posle alata | 289 ms < 301 ms | Procenjena gornja granica. |

[Ranija merenja](../../bench/README_SR.md)
