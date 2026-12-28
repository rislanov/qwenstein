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

Za spisak kartica pokrenite lokalno `python -I -B bench/quick.py devices`. Ne objavljujte izlaz. Za izbor kartice prosledite njen pun UUID pomoću `--gpu-uuid $GpuUuid` komandama `plan` i `probe`. Quick automatski bira karticu samo ako tačno jedna odgovara po modelu i kapacitetu VRAM-a. Opterećenje izabrane kartice iznad 10% blokira pokretanje.

~~~powershell
python -I -B bench/quick.py plan --model-dir $ModelDir
python -I -B bench/quick.py prepare --model-dir $ModelDir
python -I -B bench/quick.py probe --model-dir $ModelDir --server $Server --server-sha256 $Sha256 --out $RunDir
python -I -B bench/quick.py report $RunDir
~~~

Quick ograničava vidljivost kartica za server na izabrani UUID, proverava PCI adresu i CUDA bafer modela u dnevniku i uzima uzorke sa te kartice tokom svakog zahteva. Izveštaj prikazuje najveću potrošnju VRAM-a cele kartice i dogovorenu generaciju i širinu PCIe veze pri najvećem zabeleženom opterećenju. Za uspešnu proveru potrebni su potvrda rasporeda i bar jedan uzorak sa opterećenjem iznad 10% za svaki zahtev. Rezultate za svaku karticu i konfiguraciju čuvajte u zasebnim privatnim direktorijumima. Posle promene hardvera pre poređenja ponovite A/A kalibraciju na referentnoj kartici sa istom verzijom programa i istim ulaznim podacima. Sama dijagnostika ne kalibriše računar.

Komanda `plan --offline` preskače upite ka GitHub-u. Bez `--model-dir` skripta koristi `QWENSTEIN_SHARD_1` i `QWENSTEIN_SHARD_2` ili zabeležene putanje u radnom prostoru. Samo `prepare --fetch` preuzima delove modela koji nedostaju. Ako se kontrolne sume razlikuju, skripta se zaustavlja i čuva postojeće fajlove. Ako skripta ne uspe da preimenuje provereni deo modela, ponovite `prepare --fetch`. Skripta će iskoristiti proverenu datoteku `.gguf.partial` bez ponovnog preuzimanja.

Za verzije sa dinamičkim bibliotekama stavite DLL datoteke llama.cpp i GGML, uključujući `ggml-cuda.dll`, pored `llama-server.exe`. Skripta upoređuje heš programa sa `$Sha256`. Heševe DLL datoteka beleži u izveštaju komande `report` radi ručnog poređenja sa pouzdanom verzijom.

Skripta dva puta šalje isti probni upit, proverava 4096 ulaznih tokena, nula tokena iz keša i 128 izlaznih tokena i meri vreme do prvog vidljivog teksta. Podaci ostaju lokalni uz oznaku `scoreable: false`. Rezultati i profili se ne objavljuju.

## Tumačenje dijagnostike

Pre prvog stabilnog izdanja Quick može prijaviti da izdanje nedostaje. `plan --offline` preskače upit. Spoljna dijagnostika proverava referentni hardver.

`ubench pcie` i DDR red samo za P jezgra prijavljuju `not_measured`. Mešoviti DDR redovi sadrže merenja. U `bench --profile`, `sol_reference` opisuje stalne parametre za računanje `sol_ms` i `sol_ratio`. Lokalna vremena faza su u `phases_ms`.

Za sintetički test na dubini od 16K navedite `--synthetic-depth 16384 --capacity 20480 --heldout-routes FILE`. Datoteka sa rutama je obavezna za svaku sintetičku dubinu, iako je opcija u pomoći za CLI prikazana u uglastim zagradama. Vrednost `--capacity` mora biti veća od dubine za 4.096 tokena.

U testovima sa sintetičkom dubinom `h_model` procenjuje udeo pristupa ekspertima u VRAM-u nakon prilagođavanja statičkog profila raspoloživoj memoriji. `modeled_hit_rate_loss` je razlika između stope pogodaka izvornog profila i `h_model` za iste rute. Server ne čita datoteku ruta za ove procene.

[Uparena merenja](../tests/performance/README_SR.md)
