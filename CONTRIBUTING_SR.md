# Kako doprineti projektu Qwenstein

[English](CONTRIBUTING.md) · [Русский](CONTRIBUTING_RU.md) · [Srpski](CONTRIBUTING_SR.md)

Qwenstein je namenjen jednom lokalnom agentu za programiranje na Windowsu x64 uz AVX2 i NVIDIA Ada. Počnite od [arhitekture](docs/architecture_SR.md) i [uputstva za izgradnju](docs/development_SR.md).

## Kako početi

Možete odmah otvoriti zahtev za spajanje (PR) za ciljanu ispravku greške, primer za njeno reprodukovanje, test, dokumentaciju ili prevod. Iskustva sa kompatibilnošću hardvera možete prijaviti na GitHubu kao issue.

Pre refaktorisanja otvorite issue. Ako planirate optimizaciju ili izmenu CUDA jezgara, numeričkih referenci, podrazumevanih postavki, podržanog hardvera ili arhitekture, **otvorite issue i sačekajte saglasnost održavaoca pre početka rada**. Ovo važi i za ispravke grešaka u tim oblastima. Za optimizacije opišite usko grlo, predloženo rešenje i način provere brzine i ispravnosti.

## Kako prijaviti grešku

Navedite oznaku komita ili verziju izdanja, operativni sistem, procesor, grafičku karticu, verziju drajvera i korake za reprodukovanje greške. Opišite očekivani i stvarni rezultat. Priložite samo relevantnu komandu i poruku o grešci. Pre objavljivanja uklonite pristupne podatke, privatne upite i lokalne putanje.

## Kako doprineti bez GPU-a

Pokrenite [lokalne provere](tests/README_SR.md) u čistoj kopiji repozitorijuma. Potrebni su Python 3.12, Node.js 20+ i Git. Ove provere pokrivaju deo skupa Level 0. Za sve PR-ove ka grani `main` koji su spremni za pregled, CI pokreće Level 0 na Linuxu uz zamene za CUDA funkcije. Testovi namenjeni isključivo Windowsu se preskaču.

Možete otvoriti PR i bez provera na hardveru. Navedite rezultate izvršenih provera i objasnite zašto ste preskočili ostale. Ako je potrebna provera na hardveru, PR može ostati otvoren dok održavalac ne bude u mogućnosti da je obavi.

## Pre otvaranja PR-a

- Ograničite PR na jedan zadatak. Objasnite izmenu, a uz ispravku greške priložite primer ili test. Pišite kod, komentare i PR-ove na engleskom.
- Registrujte nove i preimenovane testove u [`tests/inventory/manifest.csv`](tests/inventory/manifest.csv), uključujući i ignorisane Rust testove. Za nivoe 1–3 upišite ista imena i nivoe u [`tests/selectors/cases.json`](tests/selectors/cases.json). Ažurirajte `inputs.lock.json` samo kada se promene ulazni podaci navedeni u toj datoteci. Pogledajte [uputstvo za evidenciju testova](tests/inventory/README_SR.md).
- Zajedno ažurirajte englesku, rusku i srpsku verziju svakog izmenjenog README dokumenta ili vodiča. Ako vam treba pomoć oko prevoda, u PR-u navedite za koji jezik.
- Sačuvajte preciznost težina, rutiranje, ponašanje tokenizatora, pozive alata i potvrđeni kontekst. Poštujte [numeričke tolerancije](docs/numerics_SR.md). Zasebno dogovorite izmene referentnih podataka pre ažuriranja heševa.
- Potkrepite tvrdnje o brzini [merenjima](bench/README_SR.md) pre i posle izmene. Navedite hardver, verziju programa, model, kontekst, stanje keša, proveru odgovora, broj pokretanja i greške. Optimizacije moraju očuvati kvalitet i ponašanje modela.
- Ako tokom rada na PR-u ili optimizaciji dobijete nova merenja za pokazatelj iz glavnog README dokumenta, u istom PR-u ažurirajte brojke, zaključke i veze ka rezultatima na sva tri jezika. Ako merenja nisu uporediva, zadržite postojeće brojke i objasnite razlike u PR-u.
- Zabeležite revizije izvora i licence u [THIRD_PARTY](THIRD_PARTY_SR.md).

## Privatnost

Modele, privatne upite, pristupne podatke, neobrađene dnevnike i tragove izvršavanja čuvajte van Gita. Lične podatke, lokalna korisnička imena, nazive i identifikatore računara i lokalne putanje zamenite generičkim oznakama. Navedite samo podatke o hardveru potrebne za reprodukciju rezultata. Pre komita proverite da li izlaz komande `git diff --cached` sadrži poverljive podatke.

## Upotreba veštačke inteligencije

Slobodno koristite AI alate. Ako su znatno doprineli radu, navedite ih u PR-u i opišite u čemu su pomogli. Odgovorni ste za sve izmene u PR-u. Proverite svaku izmenu i budite spremni da je objasnite. Prijavite samo rezultate testova i merenja koje ste zaista pokrenuli. Izostavite generisane planove i beleške agenata iz PR-a.
