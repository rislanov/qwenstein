# Merenje performansi

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

## Ugrađeno merenje na 4K

Posle [izgradnje za Windows](../README_SR.md#brzi-početak) zaustavite server i pokrenite komande iz korena repozitorijuma. Postavite `$ModelDir` na direktorijum sa modelom. Prva Python komanda proverava obe datoteke bez mreže. Dodajte `--fetch` samo ako neka nedostaje.

~~~powershell
$ModelDir = '..\qwenstein-artifacts\252c8a4e'
python -I -B bench/quick.py prepare --model-dir $ModelDir
if ($LASTEXITCODE) { throw 'Model verification failed' }
$first  = Join-Path $ModelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $ModelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
.\target\dist\bin\qwenstein.exe bench $first $second tests/fixtures/fixture_4k.json --repeats 2
~~~

Priloženi primer sadrži 3 584 tokena u prozoru od 4K. Komanda meri obradu ulaza, generisanje i kašnjenje ponovljenog zahteva u Qwensteinu.

## Javni HTTP test

Pri potvrđenom potpunom pogotku posle otkazivanja svi identifikatori ulaza učitavaju se iz aktivnog RAM-a i nema obrade ulaza. Brzina tada nije definisana (null u JSON-u, prazno polje u CSV-u, n/a u izveštaju). Za cold i warm i dalje je potrebno izmeriti obradu ulaza. Standardni zahtev sa sistemskim prefiksom zadržava završnih 28 identifikatora. Za dugu korisničku poruku pogledajte [test tačnog ponavljanja](../tests/http/cancel_retry.py).

Koristite čistu radnu kopiju na Windowsu, program izgrađen iz iste kopije sa `target/dist/package-inputs.json`, prethodno proveren direktorijum modela i jednu podržanu karticu u izlazu `nvidia-smi`. Sintetički tekst se ponavlja pa rezultate ne treba porediti sa istorijskom tabelom. Svaki put izaberite nov direktorijum za rezultate. Prvo pokrenite kratki test 4K. Druga komanda dodaje 128K i 256K. Poslednje dve komande rade i bez mreže i modela. Nastavak posle rezultata alata ima ograničenje od 16 tokena. Za računare sa više GPU uređaja pogledajte [#25](https://github.com/rislanov/qwenstein/issues/25).

~~~powershell
python -I -B bench/public_bench.py run ../smoke --model-dir $ModelDir
python -I -B bench/public_bench.py run ../full --model-dir $ModelDir --full --repeats 3
python -I -B bench/public_bench.py report ../full/public
python -I -B bench/public_bench.py fixtures ../requests
~~~

Generator upisuje ponovljiva tela zahteva i ispisuje SHA-256 vrednosti. Prvi par za svaki kapacitet služi za zagrevanje (ponavljanje 0). Za svaki par se pokreće nov server sa isključenim kešom na disku. Pohlepno dekodiranje bez razmišljanja treba da vrati 64 ponavljanja reči `blue` u 64 tokena. Topli zahtev dodaje simuliran rezultat alata zadatoj istoriji. Očekuje se `ORCHID` uz ponovnu upotrebu prefiksa. Broje se ulazni, keširani i generisani tokeni. Na zasebnom serveru klijent prekida vezu nakon prvog teksta i ponavlja zahtev tek nakon potvrđenog prekida. [Provera ponovljenog zahteva](https://github.com/rislanov/qwenstein/issues/12) ne potvrđuje stabilnost.

Server meri obradu novih tokena pri prefill fazi i potvrđene korake dekodiranja. `first_token_s` meri vreme do prvog tokena motora. `visible_s` i `wall_s` teku od početka zahteva na klijentu do prvog teksta i `[DONE]`. `s_per_token` je vreme dekodiranja podeljeno brojem izlaznih tokena posle prvog. Maksimalna potrošnja sistemskog RAM-a i VRAM-a kartice uzorkuje se tokom HTTP zahteva sa ciljnim intervalom od 500 ms. Nedostupne vrednosti se prikazuju kao `n/a`. Podrazumevani rok za pokretanje ili zahtev je 1.800 sekundi.

CSV beleži izvor keša. Topli zahtev zahteva uspešan hladni zahtev. Izveštaj isključuje različite rasporede, neusklađene brojeve tokena i različite izvore keša za isto opterećenje. Vreme dekodiranja obuhvata i završni korak potvrde stop tokena kada postoji. Za poznat neuspeh ove verzije dodajte komandi `run` opciju `--failed-check kld`, `--failed-check regression` ili `--failed-check paired`. Izveštaj navodi neuspehe i vraća kod različit od nule. Bez dokaza provera ostaje nepotvrđena. Ponavljanja sama po sebi ne čine uparenu seriju.

Delite samo pregledani direktorijum `public`. Susedni dnevnici i HTTP zapisi ostaju lokalni. `manifest.json` čuva ulaze i podešavanja, `attempts.jsonl` ishode pokušaja, a `report` ponovo pravi `attempts.csv` i `summary.md`. Izlazni kod različit od nule označava greške, uključujući nepotpuna merenja. Pre poređenja proverite raspored u svim redovima. Šum A/A izmerite zasebno na hardveru. Za kvalifikaciju su potrebne [uparene provere](../tests/performance/README_SR.md) i [KLD](../tests/quality/kld/README_SR.md).

### Potpuna kalibracija A/A

Obnovite [nove rezultate](aa/current/noise.csv) bez GPU-a. [Raspored](aa/current/schedule.json) određuje reviziju, redosled AB, BA, AB, izuzetke i način računanja. Za prikupljanje pokrenite punu komandu iznad sa `--repeats 1` u šest novih direktorijuma. Svih 90 zapisa prošlo je proveru, uključujući 18 zasebnih ponavljanja posle otkazivanja. Najveće simetrično odstupanje brzine dekodiranja sa praznim kešom bilo je 0,10%, 0,66% i 3,75% za 4K, 128K i 256K. Tri para daju samo opisnu procenu.

U prethodnoj seriji na 256K nekoliko CPU zadataka se usporilo i interni rok je dva puta prekoračen. Uzrok zastoja ostaje nepoznat. Rokovi zadatka i zahteva (1800 s) ostali su isti. Za neuspele zahteve i oporavak proverite `cpu_timeouts`, `prefill_retries` i `interrupted_prefill_retries`. Jedan ili dva uzorka memorije na 500 ms pri nastavku mogu propustiti maksimum. Bez uzoraka maksimum je nepoznat. [Pregled kvaliteta](aa/current/quality.json) povezuje zasebne KLD i regresione provere sa izvršnom datotekom i ulazima. Izveštaj bez GPU-a ne može da potvrdi privatne dokaze pa kvalifikacija ostaje nepotvrđena.

~~~sh
python -I -B bench/aa/noise.py ../completeAA --current
~~~

### Prethodna serija A/A

Obnovite izveštaje iz [šest javnih skupova podataka](aa/noise.csv) bez GPU-a. Komanda u novom direktorijumu pravi CSV i Markdown za svaku polovinu para i zbirnu tabelu `noise.csv`.

~~~sh
python -I -B bench/aa/noise.py ../aaReport
~~~

Obe strane koristile su RTX 4070 Ti i reviziju `a0793acd98330a432a5a83ff176a80248545a890`. Ta verzija nije beležila interna ponavljanja prefill obrade kod uspešnih zahteva. U novim merenjima takvi zahtevi dobijaju oznaku `prefill_recovered` i izuzimaju se iz zbirnih rezultata. Jedno merenje memorije može da propusti vršnu vrednost. Redosled tri para bio je AB, BA, AB uz `--full --repeats 1` i podrazumevani rok za svaku polovinu. Izuzeti su ponavljanje 0 i dijagnostika prekida. Potrebni su uspešno zagrevanje, isti raspored, izvor keša, brojevi tokena i heševi odgovora. Nije bilo zamena. Šum je najveća vrednost max(B/A, A/B) − 1 za tri potpuna para. Ova opisna serija ne zamenjuje zasebne uparene regresione provere.

Od 90 zapisa uspešno je 88. Pri 256K u 3a CPU je dva puta prekoračio rok za prefill, uključujući interni ponovni pokušaj. Hladni zahtev nije uspeo pa je topli preskočen. Uspešna merenja iz 3b su sačuvana. Medijane i rasponi za 256K obuhvataju samo dva potpuna para (n = 4), bez procene šuma. Svih 18 ponovnih pokušaja posle prekida je uspelo. To ne potvrđuje stabilnost dugih sesija.

## Ranija merenja

Merenja razvojnih verzija pre 0.1.0 obavljena su na Windowsu uz RTX 4070 Ti 12 GB, Core i5-14600KF i 64 GB DDR5. Tabele prikazuju zbirne rezultate. Tačne verzije programa i izvorni zapisi sesija nisu uključeni u ovaj paket izvornog koda.

U testu na 256K sva četiri pokretača tačno su odgovorila na svih pet zahteva. U tom testu vreme je bilo kraće u odnosu na llama.cpp za `1 − 136.23 / 282.21 ≈ 52%`.

| Pokretač · sekunde, manje je bolje | 128K | 256K | OpenCode |
|---|---:|---:|---:|
| **Qwenstein** | **69,41** | **136,23** | **33,06** |
| llama.cpp | 146,22 | 282,21 | 58,92 |
| Strata | 179,90 | 369,15 | 35,31 |
| RustingStrata | 230,54 | 502,15 | 43,52 |

Vreme obuhvata prenos odgovora preko HTTP-a. Pokretanje servera je izuzeto. Podešavanja i odgovori pokretača su se razlikovali. Za svaku veličinu konteksta test je izveden jednom, sa 110 164 ulazna tokena u prvom zahtevu za 128K i 220 165 za 256K. Kolona OpenCode prikazuje medijanu ukupnog vremena HTTP zahteva iz tri ponavljanja snimljenih sesija.

### Obrada ulaza i generisanje

Protok Qwensteina meren je zasebno. Pri 256K obrađeno je 258 048 ulaznih tokena. Upiti, dužine odgovora i podešavanja razlikovali su se između pokretača, pa su brzine po fazama prikazane samo za Qwenstein.

| Tokena/s | Qwenstein |
|---|---:|
| Obrada ulaza · 128K | **1896** |
| Obrada ulaza · 256K | **1802** |
| Generisanje · 128K | **75,38** |
| Generisanje · 256K | **68,72** |

Ponavljanje snimljenih sesija meri brzinu odgovora. U zasebnom [zadatku izmene repozitorijuma u klijentu OpenCode](compare/README_SR.md) test pri 128K je prekinut pre ocenjivanja, a pri 256K rešenje nije prošlo skrivene provere.

[Rezultati eksperimenata](../docs/experiments/README_SR.md)

## Preliminarna dijagnostika

[Quick](quick.py) proverava izdanja četiri pokretača pomoću Python 3.12 i GitHub CLI. Može da pokrene samo dijagnostiku za llama.cpp bez bodovanja. Potrebni su Windows, slobodna RTX 4070 Ti 12 GB i pouzdana CUDA verzija programa `llama-server.exe` iz poslednjeg stabilnog izdanja. Koristi jedan slot, kontekst 128K, Q8_0 KV i šest CPU niti.

Postavite `$ModelDir` na direktorijum sa oba GGUF fajla pod izvornim imenima, `$Server` na izvršni fajl, `$Sha256` na potvrđenu kontrolnu sumu i `$RunDir` na novi privatni direktorijum izvan Git repozitorijuma. Probu pokrenite samo na slobodnom računaru uz odobrenje.

~~~powershell
python -I -B bench/quick.py plan --model-dir $ModelDir
python -I -B bench/quick.py prepare --model-dir $ModelDir
python -I -B bench/quick.py probe --model-dir $ModelDir --server $Server --server-sha256 $Sha256 --out $RunDir
python -I -B bench/quick.py report $RunDir
~~~

Komanda `plan --offline` preskače upite ka GitHub-u. Bez `--model-dir` skripta koristi `QWENSTEIN_SHARD_1` i `QWENSTEIN_SHARD_2` ili zabeležene putanje u radnom prostoru. Samo `prepare --fetch` preuzima delove modela koji nedostaju. Ako se kontrolne sume razlikuju, skripta se zaustavlja i čuva postojeće fajlove. Ako skripta ne uspe da preimenuje provereni deo modela, ponovite `prepare --fetch`. Skripta će iskoristiti proverenu datoteku `.gguf.partial` bez ponovnog preuzimanja.

Za verzije sa dinamičkim bibliotekama stavite DLL datoteke llama.cpp i GGML, uključujući `ggml-cuda.dll`, pored `llama-server.exe`. Skripta upoređuje heš programa sa `$Sha256`. Heševe DLL datoteka beleži u izveštaju komande `report` radi ručnog poređenja sa pouzdanom verzijom.

Skripta dva puta šalje isti probni upit, proverava 4096 ulaznih tokena, nula tokena iz keša i 128 izlaznih tokena i meri vreme do prvog vidljivog teksta. Podaci ostaju lokalni uz oznaku `scoreable: false`. Stvarni raspored težina proverite u dnevniku servera. Rezultati i profili se ne objavljuju.

## Tumačenje dijagnostike

Pre prvog stabilnog izdanja Quick može prijaviti da izdanje nedostaje. `plan --offline` preskače upit. Spoljna dijagnostika proverava referentni hardver.

`ubench pcie` i DDR red samo za P jezgra prijavljuju `not_measured`. Mešoviti DDR redovi sadrže merenja. U `bench --profile`, `sol_reference` opisuje stalne parametre za računanje `sol_ms` i `sol_ratio`. Lokalna vremena faza su u `phases_ms`.

Za sintetički test na dubini od 16K navedite `--synthetic-depth 16384 --capacity 20480 --heldout-routes FILE`. Datoteka sa rutama je obavezna za svaku sintetičku dubinu, iako je opcija u pomoći za CLI prikazana u uglastim zagradama. Vrednost `--capacity` mora biti veća od dubine za 4.096 tokena.

U testovima sa sintetičkom dubinom `h_model` procenjuje udeo pristupa ekspertima u VRAM-u nakon prilagođavanja statičkog profila raspoloživoj memoriji. `modeled_hit_rate_loss` je razlika između stope pogodaka izvornog profila i `h_model` za iste rute. Server ne čita datoteku ruta za ove procene.

[Uparena merenja](../tests/performance/README_SR.md)
