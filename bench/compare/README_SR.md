# Regresiona provera Qwenstein u klijentu OpenCode

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

[Dijagnostika Quick](../quick.py) koristi modul za pokretanje lokalnog servera. Ovde su i provere ponavljanja zahteva, trajanja, rasporeda i poziva alata. Prethodni snimci, registracije verzija i postupak bodovanja čuvaju se odvojeno.

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Zadatak za OpenCode u repozitorijumu

Agent je trebalo da ispravi dodelu memorijskih stranica u datoteci `solution.py` na osnovu pravila iz različitih delova duge istorije projekta. Trebalo je da reprodukuje grešku, izmeni samo tu datoteku i ponovi proveru. Pri 128K OpenCode je blokirao neočekivanu komandu pre ocenjivanja. Pri 256K predloženo rešenje nije prošlo skrivene testove. U [rezultatima merenja](../README_SR.md) vreme ponavljanja snimljenih sesija mereno je zasebno.

Gornji testovi bez mreže koriste probni klijent. Za pokretanje [scenarija](live.py) sa klijentom OpenCode prosledite putanju do izvršne datoteke kao `opencode=...` funkcijama `preflight` i `run`. Ako putanja nije navedena ili ne vodi do datoteke, obe funkcije vraćaju `UNSUPPORTED`. Funkcija `preflight` proverava klijent uz simulaciju provajdera. Samo `run` prosleđuje zahteve lokalnom serveru.

## Dodatne provere za Strata

Provere su predviđene za Windows x64 sa jednom karticom RTX 4070 Ti od 12 GB. Pokrećite sisteme jedan za drugim. Prema navedenim revizijama izvornog koda proverene su opcije pokretanja. Za svaki provereni kapacitet pogledajte [pojedinačna merenja](strata-sample.csv).

Prevedite [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/6204c2edd0159ebd983fb3fbc692f23f9556945d) uz CUDA ili pripremite izvršnu datoteku, virtuelno Python okruženje za Windows, direktorijum tokenizatora Qwen4, trunk, pack i profil eksperata prema uputstvu za GGUF u projektu [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md). Za pripremu datoteka Strata koristite oba originalna dela modela iz direktorijuma modela. Server Strata se pokreće sa `--engine strata --offline`, KV kešom INT8 i isključenim spekulativnim generisanjem. RustingStrata koristi `serve --gpu --kv q8 --mtp 0`. Zadržite samo podešavanja izabranog sistema. Za stvarno pokretanje potrebna je komanda za generisanje iz [#26](https://github.com/rislanov/qwenstein/issues/26). Zadajte apsolutne putanje izvan Git repozitorijuma i odgovarajući JSON za hladan i topao zahtev. Za drugu dužinu promenite i kapacitet i datoteku.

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
