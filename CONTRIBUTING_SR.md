# Kako doprineti projektu Qwenstein

[English](CONTRIBUTING.md) · [Русский](CONTRIBUTING_RU.md) · [Srpski](CONTRIBUTING_SR.md)

Qwenstein je namenjen jednom lokalnom agentu za programiranje na Windowsu x64 uz AVX2 i NVIDIA Ada. Počnite od [arhitekture](docs/architecture_SR.md) i [uputstva za izgradnju](docs/development_SR.md).

## Kako početi

Možete odmah otvoriti zahtev za spajanje (PR) za ciljanu ispravku greške, primer za njeno reprodukovanje, test, dokumentaciju ili prevod. Iskustva sa kompatibilnošću hardvera možete prijaviti na GitHubu kao issue.

Pre refaktorisanja otvorite issue. Ako planirate optimizaciju ili izmenu CUDA jezgara, numeričkih referenci, podrazumevanih postavki, podržanog hardvera ili arhitekture, **otvorite issue i sačekajte saglasnost održavaoca pre početka rada**. Ovo važi i za ispravke grešaka u tim oblastima. Za optimizacije opišite usko grlo, predloženo rešenje i način provere brzine i ispravnosti.

## Kako zabeležiti eksperiment

Vodite dnevnik istraživanja u javnoj prijavi na GitHubu (issue). Dajte svakoj varijanti kratko ime da biste mogli da pratite više eksperimenata u istoj prijavi. Odluke projekta opišite neutralno. Navedite veze ka tehničkim izvorima i merenjima. Izostavite imena donosilaca odluka, citate učesnika, veze ka njihovim izjavama i sadržaj internih rasprava.

**Pre ispitivanja varijante** koristite opis prijave. Ako neki podaci nedostaju, dodajte kratak komentar.

- **Izvor i obrazloženje** — Koji rad, izmena u drugom projektu, merenje ili prethodni eksperiment je podstakao ideju? Zašto bi mogla da pomogne pri ovom opterećenju na ovom hardveru? Šta bi moglo da poništi dobitak?
- **Hipoteza i kriterijumi** — Navedite očekivani efekat, osnovnu varijantu, metriku, broj pokretanja, provere ispravnosti i prag za nastavak ili prekid. Za [uparena merenja](tests/performance/README_SR.md) odredite pragove posle kontrolnih pokretanja A/A i priložite vezu do registracije. Sačuvajte početne kriterijume. Ako se prag promeni, zabeležite ga pre novih merenja ispitivane varijante. Prethodni rezultati služe samo za preliminarnu procenu prema novom pragu.

**Posle eksperimenta** dodajte jedan komentar sa istim imenom varijante, čak i ako nećete otvoriti PR.

- **Rezultati i ograničenja** — Uporedite ishod sa kriterijumima. Razlikujte procene, probne eksperimente i uporedna merenja. Za izvršene testove navedite revizije ili opis izmena, komandu bez privatnih podataka, [uslove i rezultate merenja](#pre-otvaranja-pr-a), raspon rezultata i uticaj redosleda pokretanja.
- **Odluka i razlozi** — Navedite da li je varijanta prihvaćena, odbačena ili odložena i zašto. Ako nema dovoljno podataka za zaključak, naznačite to. Ako odluka još nije doneta, zabeležite da se čeka. Neuspeh jedne varijante ostavlja mogućnost da se ispitaju druge.
- **Pouka i sledeći korak** — Šta je sada jasnije? Pod kojim uslovima bi vredelo ponoviti eksperiment? Ako postoji povezana prijava, navedite vezu.

Za malu probu dovoljno je nekoliko redova sa hipotezom, uslovom prekida i ishodom. Ako ideju odbacite pre ispitivanja, navedite izvor, presudno ograničenje i uslov za ponovno razmatranje. Označite naknadno rekonstruisane zapise i nepoznate kriterijume.

Ako otvarate PR, navedite vezu do prijave. Ako rezultat menja podrazumevano ponašanje, usmerava istraživanje u novom pravcu ili pomaže da se izbegne ponavljanje neuspešnog eksperimenta, dodajte datum, kratak zaključak i vezu do prijave u [pregled eksperimenata](docs/experiments/README_SR.md). Izostavite privatne podatke i veze iz prijave i pregleda.

## Kako prijaviti grešku

Navedite oznaku komita ili verziju izdanja, operativni sistem, procesor, grafičku karticu, verziju drajvera i korake za reprodukovanje greške. Opišite očekivani i stvarni rezultat. Priložite samo relevantnu komandu i poruku o grešci. Pre objavljivanja uklonite pristupne podatke, privatne upite i lokalne putanje.

## Kako doprineti bez GPU-a

Pokrenite [lokalne provere](tests/README_SR.md) u čistoj kopiji repozitorijuma. Potrebni su Python 3.12, Node.js 20+ i Git. Ove provere pokrivaju deo skupa Level 0. Za sve PR-ove ka grani `main` koji su spremni za pregled, CI pokreće Level 0 na Linuxu uz zamene za CUDA funkcije. Testovi namenjeni isključivo Windowsu se preskaču.

Možete otvoriti PR i bez provera na hardveru. Navedite rezultate izvršenih provera i objasnite zašto ste preskočili ostale. Ako je potrebna provera na hardveru, PR može ostati otvoren dok održavalac ne bude u mogućnosti da je obavi.

## Održavanje vodiča kroz arhitekturu

Ako izmena utiče na tok zahteva, vlasništvo nad memorijom, podelu posla između CPU-a i GPU-a, raspored eksperata ili oporavak od grešaka, u istom PR-u ažurirajte odgovarajuće odeljke i dijagrame u [vodiču kroz arhitekturu](docs/architecture_SR.md). Objasnite šta se menja pri obradi zahteva i zašto. Razlikujte podrazumevano ponašanje od posebnosti opcionih režima i objavljenih izdanja.

Proverite opis prema implementaciji i odgovarajućim testovima. Pregledajte prikaz izmenjenih Mermaid dijagrama na sva tri jezika. Uskladite identifikatore čvorova, grananja, pragove i veze ka kodu. Posle internog refaktorisanja izmenite dokumentaciju samo ako opis ili veza više nisu tačni.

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
