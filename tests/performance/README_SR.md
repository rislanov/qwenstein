# Uparene provere performansi

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Za lokalnu verziju koristite [izvornu proveru 4K](../../bench/README_SR.md). Analiza ispod koristi parove iz spoljnog sakupljača.

Sintetički testovi `fixed` popunjavaju kontekst ponavljanjem prefiksa korpusa. Za dekodiranje koriste poslednjih 2.048 identifikatora tokena iz korpusa. Ti identifikatori se već pojavljuju u prefiksu. Za nove ulaze i SSE klijent registrujte novu seriju A/A. Skripta poredi heševe ulaza i rezultata obe verzije.

Za svaki režim izvršavanja, protokol i klijenta koristite poseban registar. Spoljni sakupljač mora sačuvati sve izvorne pokušaje, uključujući neuspehe. Sažeci izgradnje označavaju potpune manifeste merenih verzija. Isključite telemetriju i merite van termina regresije na GPU.

```sh
python -B -m unittest discover -s tests/performance
python -B tests/performance/paired.py aa.json draft.json --reference REF_SHA256
```

Pratite sintetičku šemu u [test_paired.py](test_paired.py). Svako opterećenje sadrži hronološke parove pokretanja sa jedinstvenim ID oznakama. Unapred odredite broj parova. Kada kontekst dostigne 4096, 65536, 131072 i 262144 tokena (stvarna dužina upita i potvrđeni izlaz unapred određene dužine) merite brzinu potvrđenog dekodiranja i hladno popunjavanje u fixed, vreme od početka zagrejanog zahteva do prvog ID iz izvršnog sistema i prvog vidljivog teksta, kao i vreme do proverenog rešenja u sse, a spolja izmerene vršne vrednosti RAM i VRAM u memory. Za svako opterećenje zadržite ista podešavanja u obe varijante, ponavljanjima i poređenjima.

Koristite quick-4096 samo za trajanje Quick. Zabeležite kapacitet 4096, najveću zabeleženu dužinu upita i 5952 ocenjene pozicije u output_tokens. Ulazni i izlazni sažeci vezuju korpus i rezultate po pozicijama.

Nacrt ne daje ocenu. Nezavisno proverite izvorna kontrolna merenja pre merenja kandidata. Za svako opterećenje unapred odredite najmanje tri para i granice relativnih gubitaka po metrici. Svaka granica mora biti veća od raspona A/A, najvećeg odnosa u oba smera unutar parova umanjenog za jedan.

Nacrt, uzorke, ime računara, UUID grafičke kartice i punu referentnu datoteku čuvajte privatno. Zasebnim komitom sačuvajte samo registraciju `baseline.json` sa tačno tri polja. U `draft_sha256` upišite sažetak izvornih bajtova nacrta, u `review` javno obrazloženje `reason` i `series` sa vrednostima `pairs` i `limits` za svako opterećenje, a u `baseline_sha256` sažetak pune datoteke. Zasebno zabeležite SHA-256 registracije kao `REGISTRATION_SHA256`.

Komanda zamenjuje vrednost null u polju review i pravi novu privatnu datoteku u sažetom JSON formatu sa sortiranim ključevima, kodiranim znakovima van ASCII skupa i jednim završnim LF. U konfiguraciji sakupljača postavite `baseline` na putanju do te datoteke, a `baseline_sha256` na **sažetak pune datoteke** (`FULL_SHA256`) iz registracije.

```sh
python -I -B tests/performance/materialize.py PRIVATE_DRAFT baseline.json PRIVATE_FULL --sha256 REGISTRATION_SHA256
python -B tests/performance/paired.py ab.json report.json --candidate NEW_SHA256 --baseline PRIVATE_FULL --baseline-sha256 FULL_SHA256
```

Smenjujte AB i BA počevši od AB. Svaki par daje B/A bez obzira na redosled. Medijana odnosa mora biti najmanje jedan minus granica za brzinu i najviše jedan plus granica za kašnjenje i memoriju. Prihvatljiva medijana u pojasu šuma A/A uz granicu ili prekoračenje u samo jednom redosledu daje neodređen ishod. Posebno prijavite uticaj redosleda i šuma. Medijana određuje prihvatanje. Ne dodajte ponavljanja radi prolaska provere.

Za SSE na svim kapacitetima svaka varijanta u paru pokreće tri zasebna servera. Svaki ponavlja isto hladno zagrevanje i proveren topli zahtev. Tri pokretanja jedne varijante idu uzastopno po redosledu `AAA BBB` ili `BBB AAA`. A/A koristi iste grupe od tri pokretanja. Izvorni podaci ostaju u poddirektorijumima `repeat-1` do `repeat-3`. Datoteka `sample.json` sadrži medijanu svake metrike nakon provere podešavanja i izlaznih ID vrednosti u sva tri pokretanja. Isti pragovi poređenja parova primenjuju se na te medijane. Fixed, memory, Quick i dijagnostički smoke koriste po jedno pokretanje za svaku varijantu. Tri potpuna para koriste 126 pokretanja.
