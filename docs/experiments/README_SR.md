# Pregled eksperimenata

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Merenja pre prvog izdanja na RTX 4070 Ti odnose se na navedena opterećenja. U ovim testovima `fitted A2` označava prilagodljiv raspored eksperata prema priloženom profilu i dostupnoj video-memoriji.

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
