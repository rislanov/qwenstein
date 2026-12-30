# Regresiona provera Qwenstein u klijentu OpenCode

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

[Dijagnostika Quick](../quick.py) koristi modul za pokretanje lokalnog servera. Ovde su i provere ponavljanja zahteva, trajanja, rasporeda i poziva alata. Prethodni snimci, registracije verzija i postupak bodovanja čuvaju se odvojeno.

## Broj proverenih ispravki po satu

Pokrenite komande iz korena repozitorijuma uz Python 3.12. Prva komanda proverava poznate ispravne i pogrešne izmene u novim direktorijumima. Vremena u primeru su simulirana. Druga komanda ponovo pravi `summary.md` bez mreže na osnovu datoteka `manifest.json` i `attempts.jsonl`.

~~~sh
python -I -B bench/compare/patches.py demo ../controls
python -I -B bench/compare/patches.py report ../controls
~~~

Za merenja napravite privatni `../engines.json` sa apsolutnim putanjama do proverenih datoteka. Zamenite tekst između znakova `<` i `>` i proverite obe komande na istoj grafičkoj kartici. Sačuvajte oznake u vitičastim zagradama. Fiksirajte uporedive verzije, model, KV format i raspored prema [#27](https://github.com/rislanov/qwenstein/issues/27). Argumente iz primera treba proveriti na hardveru.

~~~json
{
  "repeats": 2,
  "opencode": "<OpenCode>",
  "gguf": ["<shard1>", "<shard2>"],
  "qwenstein": ["<Qwenstein>", "serve", "{first}", "{second}", "{port}", "{capacity}"],
  "llama.cpp": ["<llama-server>", "--host", "127.0.0.1", "--port", "{port}", "--alias", "qwen4-local", "--model", "{first}", "--ctx-size", "{capacity}", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
}
~~~

Koristite OpenCode 2 sa `--standalone run`. Verzija 1.19.6 ne prolazi početnu proveru. Pre registracije proverite klijenta uz simulaciju provajdera. Koristite nove direktorijume van repozitorijuma.

~~~sh
python -I -B bench/compare/patches.py preflight ../client --config ../engines.json
python -I -B bench/compare/patches.py register ../trials --config ../engines.json
python -I -B bench/compare/patches.py run ../trials --config ../engines.json
python -I -B bench/compare/patches.py report ../trials
~~~

Registracija fiksira heš vrednosti datoteka, ograničenja i redosled. Svako ponavljanje obrće redosled programa. Svaki pokušaj koristi nov server, izolovanog klijenta i radni direktorijum. Koristite izolovan računar za testiranje. Dozvole za datoteke i ograničena Python provera ne obezbeđuju izolaciju operativnog sistema. Klijent mora da reprodukuje grešku, izmeni dozvoljene datoteke, prođe vidljive provere i nastavi rad posle odgovora alata. Skrivene provere se pokreću posebno. Zadaci pokrivaju jedinični test, dnevnik izgradnje, izmenu dve datoteke i generisanu istoriju sa pravilima na početku, u sredini i na kraju. U [zadatku sa repozitorijumom](https://github.com/rislanov/qwenstein/issues/13) 128K i 256K označavaju kapacitet. Stvarne veličine zahteva proverite zasebno.

Šema 1. Objavite samo tri proverene datoteke izveštaja. Zadržite `private/`, konfiguraciju i rezultate otkazivanja na računaru. Uračunajte svaki pokušaj, uključujući pokretanje i gašenje servera, proveru i neuspehe. Bez rešenja vreme po ispravci nije definisano. Nepotpune serije nemaju zbirne stope. Kašnjenje posle alata meri se od prijema zahteva do prvog teksta ili poziva alata. Nedostupni brojači imaju oznaku `n/a`. Za ponovo obrađene tokene potreban je izričit `usage.prompt_tokens_details.replayed_tokens`. Bez broja generisanih tokena nema potvrde uspeha. Vreme ponavljanja HTTP zahteva vodite posebno.

Za zasebnu [dijagnostiku otkazivanja](https://github.com/rislanov/qwenstein/issues/12) na pokrenutom serveru komanda prekida tok nakon prvog vidljivog teksta i ponavlja isti zahtev. U `retry.json` i dnevnicima servera proverite otkazivanje i vraćanje stanja. Ponovite sa 262144 u novom direktorijumu. Ovo je samo provera prenosa.

~~~sh
python -I -B bench/compare/patches.py cancel ../retry --port 8080 --capacity 131072
~~~

### Izolovana serija na Windows računaru (šema 2)

Qwenstein `cb66a18ba2ba4e66b9e9491c90e527d0b60f2145` · llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` · OpenCode 2.7.0 · RTX 4070 Ti 12 GB · Q8_0 · AB BA AB BA AB.

Na zasebnom računaru sa WSL2 i slobodnim imenom distribucije pokrenite komande iz korena repozitorijuma. Skripta proverava obe arhive. Uporedite verzije sa [spiskom paketa](patch-current/packages.txt), jer se Alpine paketi menjaju. Svaki pokušaj proverava klijenta i koristi privremeni direktorijum i zasebne prostore za procese, montiranje i mrežu. Neprivilegovan korisnik nema Windows diskove ni interop. Lokalni posrednik prosleđuje samo zahteve za API modela. Radni direktorijum dobija javne datoteke i podešavanja klijenta. Izolujte i sam računar.

~~~powershell
curl.exe -fLsS -o ../alpine.tar.gz https://dl-cdn.alpinelinux.org/alpine/v3.22/releases/x86_64/alpine-minirootfs-3.22.8-x86_64.tar.gz
curl.exe -fLsS -o ../oc.tar.gz https://github.com/anomalyco/opencode/releases/download/v2.7.0/opencode-linux-x64-musl.tar.gz
python -I -B bench/compare/wsl/rootfs.py ../alpine.tar.gz ../oc.tar.gz ../rootfs.tar
wsl --import QwensteinBench29 ../wsl29 ../rootfs.tar --version 2
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk add --no-cache python3 bash libstdc++ libgcc util-linux iproute2 ca-certificates git && opencode --version && python --version'
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk info -v | sort'
(Resolve-Path bench/compare/wsl/bridge.py).Path
~~~

Za `opencode` unesite dobijenu apsolutnu putanju. Zadajte pet ponavljanja i dodajte `"-lv", "4"` argumentima za llama.cpp sa jednim slotom. Pokrenite preflight, register i run. Registracija beleži pokretač, klijenta i izvorni kod. Za ponovni izvoz koristite `python -I -B bench/compare/patches.py export ../trials`. Pregledajte svaku datoteku pre objave. Prekid čuva delimični izveštaj i preskače automatski izvoz. Za proveru je dovoljan javni skup.

~~~powershell
Copy-Item -Recurse bench/compare/patch-current ../copy29
python -I -B bench/compare/patches.py report ../copy29
python -I -B bench/compare/patches.py regrade ../copy29
(Get-FileHash ../copy29/summary.md).Hash -eq (Get-FileHash bench/compare/patch-current/summary.md).Hash
~~~

Heš izmene obuhvata kompaktan JSON sa sortiranim imenima dozvoljenih datoteka i SHA-256 izvornih UTF-8 bajtova. Ponovno ocenjivanje proverava potpunost i pokreće skrivene testove u novim direktorijumima. Oznake u istoriji jasno su označene kao deo teksta. Dozvole su iste. [GPU merenja](patch-current/checks.csv) povezuju procese servera sa jednom karticom na svake dve sekunde. Posle [otkazivanja](patch-current/cancel.json) na prvom vidljivom tekstu sva četiri ponavljanja istog tela zahteva na oba programa i oba kapaciteta prošla su van bodovanja.

[Svih 50 izmena](patch-current/summary.md) stiglo je do ocenjivanja. Oba programa rešila su po 15/25 zadataka. U po deset dugih pokušaja izostalo je posebno pravilo za −1. Rezervu je uvažilo svih deset izmena programa Qwenstein i nijedna od deset izmena programa llama.cpp. Sva četiri ponavljanja posle otkazivanja dostigla su granicu od 512 tokena. Time se proverava samo prenos. Nije bilo odbijenih dozvola, grešaka alata ni isteka vremena. Sa neuspesima Qwenstein je dao 36,91 proverenu izmenu na sat, a llama.cpp 14,28. Trošak važi za svaku konfiguraciju zasebno. Šest zastavica strict sa vrednošću false prikazano je različito. Početni zahtevi sa istorijom imali su 89 541/176 917 i 89 511/176 887 tokena. [Fiksna ponavljanja](../README_SR.md) su prikazana odvojeno.

Direktan brojač ponovne obrade nije dostupan. Posle hladnog starta svih 205 nastavaka koristilo je ceo prethodno obrađeni prefiks, pa je broj ponovo obrađenih tokena nula. Qwenstein beleži ID zahteva i dužinu ulaza sa koracima dekodiranja. Kod llama.cpp sa jednim slotom provereni su početak i kraj zadatka, poslednji generisani token još nije obrađen. Kraće poklapanje ili nepotpuni podaci ostavljaju rezultat nepoznatim. Uncached je razlika prompt i cached. Za p95 posle alata rang se zaokružuje naviše.

### Prethodna Windows serija (šema 1)

[50 pokušaja uživo](patch-sample/summary.md) koristilo je istu RTX 4070 Ti 12 GB, fiksirane GGUF datoteke, KV Q8_0 i pet ponavljanja (AB BA AB BA AB). Oba sistema rešila su sva tri kraća zadatka po pet puta. Nije potvrđena nijedna ispravka zadatka sa istorijom. Qwenstein je na 128K naišao na zabrane, a na 256K nije prošao skrivene testove. llama.cpp je naišao na zabrane na obe dužine. Zabranjena radnja može da poništi pokušaj i kada vidljivi test kasnije prođe. Prekidi zbog dozvola i budžeta ulaze u imenilac. Greške alata računaju se po događajima klijenta. Neuspešan test može da bude završena shell radnja. Broj alata se proverava u istoriji i pri ocenjivanju. Posrednik pre slanja proverava budžet izlaza i zahteva temperaturu nula i isključeno razmišljanje.

Za neizmenjen zahtev Qwenstein je zadržao šest polja strict sa vrednošću false koja je llama.cpp izostavio. Početni ulazi sa istorijom imali su 89514/176890 odnosno 89484/176860 tokena. Troškovi važe za pojedinačne konfiguracije. Nema zaključka o ubrzanju u paru ni eksplicitnog broja ponovljenih tokena. Tokom prve prekinute serije (tri neocenjena zapisa i četvrti pokušaj u toku) Windows je odbio apsolutne Linux putanje. Nova registracija zadržala je redosled i budžete. Za ocenjivanje su samo tačan direktorijum projekta i poznate datoteke prevedeni u relativne putanje.

Ispod su revizije i heševi. Registrovani OpenCode heš označava privatni pokretač. On je pokretao OpenCode 2.7.0 bez privilegija, sa zasebnim prostorima za montiranje, PID i mrežu u WSL2, bez Windows diskova, uz privremeni projekat i lokalni HTTP posrednik. Pokretač je eksterni. Za ponovljeni izveštaj kopirajte manifest.json i attempts.jsonl iz patch-sample u novi direktorijum i prosledite ga komandi report.

- Qwenstein `2acda54d26c417f44aaa28ce2bb5970cc5d33176`
- llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` (CUDA SM 89, `-lv 4`)
- OpenCode linux-x64-musl SHA-256 `a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544`

Ponovite skrivenu proveru 35 ispravki koristeći šest različitih skupova iz `patch-sample/candidates.json`. Zbog zabrana 15 pokušaja nije stiglo do skrivene provere. Posebno proverene ispravke daju iste ocene. Zapisi pokušaja ne sadrže heševe ispravki za potvrdu podudarnosti svakog bajta.

~~~sh
python -I -B -m unittest discover -s bench/compare -p test_patches.py -k regrade_sample
~~~

## Provere bez mreže

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Zadatak za OpenCode u repozitorijumu

Agent je trebalo da ispravi dodelu memorijskih stranica u datoteci `solution.py` na osnovu pravila iz različitih delova duge istorije projekta. Trebalo je da reprodukuje grešku, izmeni samo tu datoteku i ponovi proveru. Pri 128K OpenCode je blokirao neočekivanu komandu pre ocenjivanja. Pri 256K predloženo rešenje nije prošlo skrivene testove. U [rezultatima merenja](../README_SR.md) vreme ponavljanja snimljenih sesija mereno je zasebno.

Gornji testovi bez mreže koriste probni klijent. Za pokretanje [scenarija](live.py) sa klijentom OpenCode prosledite putanju do izvršne datoteke kao `opencode=...` funkcijama `preflight` i `run`. Ako putanja nije navedena ili ne vodi do datoteke, obe funkcije vraćaju `UNSUPPORTED`. Funkcija `preflight` proverava klijent uz simulaciju provajdera. Samo `run` prosleđuje zahteve lokalnom serveru.

## Dodatne provere za Strata

Provere su predviđene za Windows x64 sa jednom karticom RTX 4070 Ti od 12 GB. Pokrećite sisteme jedan za drugim. Prema navedenim revizijama izvornog koda proverene su opcije pokretanja. Za svaki provereni kapacitet pogledajte [pojedinačna merenja](strata-sample.csv).

Prevedite [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/6204c2edd0159ebd983fb3fbc692f23f9556945d) uz CUDA ili pripremite izvršnu datoteku, virtuelno Python okruženje za Windows, direktorijum tokenizatora Qwen4, trunk, pack i profil eksperata prema uputstvu za GGUF u projektu [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md). Za pripremu datoteka Strata koristite oba originalna dela modela iz direktorijuma modela. Server Strata se pokreće sa `--engine strata --offline`, KV kešom INT8 i isključenim MTP. RustingStrata koristi `serve --gpu --kv q8 --mtp 0`. Zadržite samo podešavanja izabranog sistema. Za stvarno pokretanje potrebna je komanda za generisanje iz [#26](https://github.com/rislanov/qwenstein/issues/26). Zadajte apsolutne putanje izvan Git repozitorijuma i odgovarajući JSON za hladan i topao zahtev. Za drugu dužinu promenite i kapacitet i datoteku.

~~~powershell
$root = (Resolve-Path ..\external).Path
python -I -B bench/public_bench.py fixtures "$root\fixtures"
$cfg = @{
    engine = "rustingstrata"
    revision = "6204c2edd0159ebd983fb3fbc692f23f9556945d"
    exe = "$root\rust-bin\rustingstrata.exe"
    capacity = 4096
    fixture = "$root\fixtures\4096.json"
    model_dir = "$root\model"
}
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\rust.json"
$cfg += @{
    python = "$root\venv\Scripts\python.exe"
    server = "$root\Strata\terminal\serve\server.py"
    trunk = "$root\trunk40.gguf"
    pack = "$root\pack-trunk40"
    profile = "$root\expert-profile.bin"
    tokenizer = "$root\tokenizer"
}
$cfg.engine = "strata"
$cfg.revision = "464a7bde8c67caf98a65a971fa8bc9856720941c"
$cfg.exe = "$root\strata-bin\strata.exe"
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\strata.json"
python -I -B bench/compare/strata.py pin "$root\rust.json" "$root\rust.pin"
python -I -B bench/compare/strata.py run "$root\rust.pin" "PASTE_PIN_SHA256" "$root\rust-run-1" --timeout 900
~~~

Umesto `PASTE_PIN_SHA256` unesite heš koji ispiše `pin`. Za Strata koristite `strata.json`, `strata.pin` i novi izlazni direktorijum. Proverite tačnu komandu i heševe u lokalnoj datoteci pin. Njen heš čuvajte zasebno. Za svaku promenu napravite novi pin. Svaki pokušaj pokreće novi server sa zasebnim matičnim direktorijumom i zajedničkim kešom za dva zahteva. Podrazumevano vreme je po 600 sekundi za pokretanje i izvršavanje zahteva.

Pin i direktorijum pokušaja čuvajte lokalno. Za objavljivanje su pripremljeni `probe.json`, `manifest.json`, `attempts.jsonl` i `attempts.csv`. Poslednje dve datoteke koriste kolone iz #26, zajednički status provere i null za nepoznate metrike. Posebna šema sprečava mešanje sa rezultatima Qwenstein. Minimum za ulaz i topao keš je kapacitet umanjen za 768. RustingStrata je spreman kada posle prevođenja kernela zabeleži `loaded qwen4-local`. Proverite izlazni kod i `probe.json`. Nove provere koriste zajedničko zaključavanje sa Quick, odbijaju početno opterećenje GPU-a iznad 10% i označavaju rezultate sa greškom pri prikupljanju podataka o modulima kao nepotpune. Uzorak je nastao pre tih provera. Nedostajući brojač ostaje null. Izlazni kod se razlikuje od nule kada provera ne uspe ili je nepotpuna, uključujući nedostatak jasnih podataka o GPU i završetku procesa na njemu. Lokalno uporedite `private-gpus.json` za oba sistema i posebno proverite raspored i slobodnu memoriju kartice. Pre [poređenja u parovima](https://github.com/rislanov/qwenstein/issues/27) na referentnom računaru proverite poreklo pripremljenih težina, tokenizator, ulazne tokene i format KV. Rezultati ovih provera ne ulaze u proračun ubrzanja.

Na računaru za proveru korišćeni su CUDA 13.1, SM 89, Python 3.12, jedan radnik i rok od 900 s. Pokrenite komande za prevođenje u odgovarajućim repozitorijumima. Strata koristi ravnomeran profil 40 × 256, tokenizator iz prvog dela i izdvojeni trunk upakovan uz `--compat-bf16`. Konverzija je zaokružila 302 tenzora. Jednakost težina i KV nije potvrđena. Heš DLL datoteka iz direktorijuma ne obuhvata sve module učitane kroz PATH.

Kopirajte po dve navedene DLL datoteke uz svaku izvršnu datoteku. Postavite `$first` na prvi deo GGUF. Pokrenite korake za Strata iz njenog repozitorijuma.

~~~powershell
# RustingStrata: nvrtc-builtins64_131.dll, nvrtc64_130_0.dll
cargo build --locked --release --bin rustingstrata
# Strata: cublas64_13.dll, cublasLt64_13.dll
cmake -S engine -B ../stbuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite
cmake --build ../stbuild --target strata
python -m venv "$root\venv"
$py = "$root\venv\Scripts\python.exe"
& $py -m pip install -r terminal/requirements.txt
& $py terminal/tools/strata_tokenizer.py --gguf $first --out "$root"
& $py terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$root\expert-profile.bin"
& $py terminal/tools/qwen4_split_gguf.py --gguf $first --out "$root\trunk40.gguf"
& $py terminal/tools/iq_pack.py --gguf "$root\trunk40.gguf" --out "$root\pack-trunk40" --compat-bf16
~~~

## Poređenje u parovima na tri dubine

Ponovite [analizu iz decembra 2026](strata-pairs/summary.md) samo iz javnih podataka. Postavite `$root` na postojeći direktorijum izvan Git repozitorijuma.

~~~powershell
python -I -B bench/compare/strata_report.py bench/compare/strata-pairs "$root/offline-report"
~~~

Za nova merenja koristite oba šablona 4096 iznad, iste revizije i apsolutnu putanju `$Build` do rezultata scripts/build-test.ps1. Referentna verzija Qwenstein je `09325df`. Pokrenite iz korena repozitorijuma i sačuvajte heš registracije odvojeno. Radni direktorijum je privatan. Pre objavljivanja proverite samo poddirektorijum public.

~~~powershell
$wire = "$root/wire"
python -I -B bench/compare/strata_pairs.py wire $wire
$env:QWEN_SHARD1,$env:QWEN_SHARD2 = (Get-ChildItem "$root/model/*.gguf" | Sort-Object Name).FullName
# Use separate clean source trees for the two offline probes.
$rust = "$root/RustingStrata"
$q = "$root/q-source"
$revision = (Get-Content "$Build/build.json" -Raw | ConvertFrom-Json).source_sha
git worktree add --detach $q $revision
New-Item -ItemType Directory -Force "$q/examples", "$rust/examples" | Out-Null
Copy-Item bench/compare/qwenstein_ids.rs "$q/examples/"
Copy-Item bench/compare/rusting_ids.rs "$rust/examples/"
cargo run --locked --release --manifest-path "$q/Cargo.toml" --example qwenstein_ids -- $wire
cargo run --locked --release --manifest-path "$rust/Cargo.toml" --example rusting_ids -- $wire
# Use the compiled kernel cache from the pinned RustingStrata probe above.
$cubin = (Get-Item "$root/rust-run-1/server-home/rusting_strata/*.cubin").FullName
@{build=$Build; model_dir="$root/model"; wire=$wire; cubin=$cubin
  rustingstrata="$root/rust.pin"; strata="$root/strata.pin"} |
    ConvertTo-Json | Set-Content -Encoding utf8 "$root/config.json"
$runner = "bench/compare/strata_pairs.py"
$hash = python -I -B $runner register "$root/series" --config "$root/config.json"
$hash
python -I -B $runner run "$root/series" --config "$root/config.json" --sha256 $hash
python -I -B bench/compare/strata_report.py "$root/series/public" "$root/new-report"
~~~

[Manifest](strata-pairs/manifest.json) utvrđuje redosled i heševe pre merenja. Tri pogona rade uzastopno na jednom GPU uređaju. Na svakoj dubini svaki pogon ima zasebno zagrevanje izvan obračuna i tri A/A para, zatim po šest naizmeničnih AB/BA parova za svako poređenje. Svako pokretanje ima nov proces i matični direktorijum. Hladan odgovor od 64 tokena prati nastavak posle alata sa ograničenjem 16. Temperatura je nula, razmišljanje isključeno. SSE klijent je zajednički. Izvorni prikazi proveravaju sve ulazne ID kao u32 little-endian. Strata koristi /tokenize na aktivnom serveru. Identitet GPU ostaje lokalno. Proveravaju se spremnost, učitani moduli pri pokretanju, procesi i oslobađanje GPU. Pokretanje se meri odvojeno. RAM i VRAM se mere za ceo računar na 500 ms pa kratki maksimumi mogu izostati.

[Tabela](strata-pairs/pairs.csv) daje B/A za vreme do DONE, do prvog vidljivog teksta i procenu brzine toka (broj izlaznih tokena umanjen za jedan kroz vreme od prvog do poslednjeg dela teksta). Glavna mera je ukupno vreme hladnog zahteva. Interni brojači imaju različite granice i ne ulaze u odnose. Nedostajući podaci nisu dostupni. Greška ili promena rasporeda unutar konfiguracije isključuje odnos. Nema zamena. Za šest nezavisnih neprekidnih opažanja interval od minimuma do maksimuma pokriva medijanu sa verovatnoćom 96,875%. Uzastopna merenja mogu zavisiti jedna od drugih pa je interval opisan. Mora biti izvan najšireg simetričnog A/A opsega oba pogona uz isti smer za oba redosleda. Inače je rezultat neodređen.

Qwenstein automatski bira CPU radnike i veličinu grupa. RustingStrata koristi 14 niti i 3469/2669/1848 GPU stručnjaka. Oba koriste Q8_0 u grupama od 32. RustingStrata je imao kraće hladno vreme na 128K i 256K. Rezultati za 4K i sve brzine toka su neodređeni. Pri nastavku RustingStrata računa jedan keširani ID više i jedan izlazni token manje. Strata na GPU 0 koristi automatski raspored, nepoznat broj mesta i KV INT8 grupe od 64 vrednosti. Pakovanje zaokružuje težine, a `--spec 2` daje predložene tokene čak i bez MTP. Zato izostaju odnosi za nastavke RustingStrata i sva poređenja brzine sa Strata. Svih 270 odgovora je tačno. Odvojeno se proveravaju [stabilnost ponavljanja](https://github.com/rislanov/qwenstein/issues/12), [kvalitet stvarnih zadataka](https://github.com/rislanov/qwenstein/issues/13) i [profilisanje](https://github.com/rislanov/qwenstein/issues/19).
