# Izgradnja i provera na Windows-u

[English](development.md) · [Русский](development_RU.md) · [Srpski](development_SR.md)

Počnite sa [testovima bez mreže](../tests/README_SR.md) ili izgradite izvršnu verziju iz izvornog koda za [ugrađeno merenje na 4K](../bench/README_SR.md).

Pokrenite PowerShell 7.4+ u razvojnom okruženju MSVC x64 sa Ninja, CMake 3.22+, Rust, Python 3.12 i CUDA Toolkit 13.x od verzije 13.1 (`CUDA_PATH`). Izgradnja testova beleži podatke o NVIDIA drajveru preko alata `nvidia-smi` i zahteva i Node.js 20+. Postavite `LLAMA_SRC` na čistu kopiju llama.cpp na reviziji `aa16847d7c49c1094d076dc8e1cdd2413b485a98`. Radite iz korena repozitorijuma.

Koristite `git clone` kako bi se pri izgradnji zabeležio komit izvornog koda. Ako koristite ZIP bez Git metapodataka, pre pokretanja skripte `build.ps1` u istom PowerShell prozoru postavite `QWENSTEIN_BUILD_COMMIT` na punu SHA oznaku komita (40 znakova) od kog je ZIP napravljen. Bez te oznake server ispisuje `disk cache requires the source commit at build time` i nastavlja rad bez keša na disku. Za testne skripte potrebna je čista radna kopija iz Gita.

Pokrenite `pwsh` iz okruženja **x64 Native Tools Command Prompt for Visual Studio** da biste nasledili postavke za MSVC i Windows SDK. Zamenite putanje iz primera putanjama do instaliranih alata. Postavke važe samo za trenutnu sesiju i njene potprocese.

```powershell
$env:CUDA_PATH = 'C:\path\to\CUDA\v13.1'
$env:PATH = "$HOME\.cargo\bin;C:\path\to\cmake\bin;C:\path\to\ninja;$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:PATH"
Get-Command cl, cmake, ninja, cargo, nvcc, python, node
$env:LLAMA_SRC = 'C:\path\to\llama.cpp'
.\scripts\build.ps1 -LlamaSource $env:LLAMA_SRC
```

[Skripta](../scripts/build.ps1) kombinuje AVX2 GGML, CUDA i `cargo build --locked --release --features runtime`. Sačuvajte `target/dist/bin` sa DLL datotekama i licencnim obaveštenjima. Za povratak sačuvajte `profiles/default.qprof` i prethodno provereno izdanje.

Za proveru razlika pri izvršavanju CUDA grafova pokrenite `bench` ili `kld` sa `QWENSTEIN_ENGINE_EAGER=1`. Uklonite promenljivu pre merenja. Zagrevanje sa `QWEN_ON_DEMAND=1` se uključuje zasebno.

## Level 0 na Windowsu

Iz čiste kopije repozitorijuma izgradite testove i pokrenite Level 0 sa novim izlaznim direktorijumima. Potrebni su alati za izvornu izgradnju. Provera radi bez modela i ulaza iz testnog okruženja.

```powershell
.\scripts\build-test.ps1 -LlamaSource $env:LLAMA_SRC -OutputDirectory ..\build-test
.\scripts\test.ps1 -Level 0 -BuildDirectory ..\build-test -OutputDirectory ..\level-0
```

## Regresija

[Priprema ulaza](restore_SR.md)

Čak i za preliminarnu proveru potrebna su dva različita SHA identifikatora komita. Ako repozitorijum sadrži samo početni komit 0.1.0, koristite ga kao kontrolu kada bude dostupna sledeća revizija.

Obezbedite slobodan GPU i 20 GiB na disku. U zasebnom direktorijumu izgradite kontrolnu verziju iz druge revizije sa istim profilom. U `$ControlManifest` upišite putanju do njene datoteke `build.json`, a u `$ControlSha` pun SHA kontrolne revizije.

~~~powershell
python -I -B tests/regression/run.py ..\regression --inputs-root .. --build-manifest ..\build-test\build.json --source-sha (git rev-parse HEAD) --control-manifest $ControlManifest --control-sha $ControlSha --preflight
~~~

Gornja komanda proverava ulazne podatke i obe verzije bez pokretanja modela. Za celu proveru izostavite `--preflight`.

[Skripta](../tests/regression/run.py) prvo poredi heševe rezultata kontrolne verzije za 64K, 128K i 256K sa vrednostima iz [reference.json](../tests/regression/reference.json). Kandidat mora da reprodukuje iste heševe i referentni heš za Quick KLD. Skripta proverava i HTTP i oporavak posle ponovnog pokretanja.

Za svaku veličinu konteksta [validator](../tests/regression/validate.py) očekuje isti broj mesta za eksperte u svakom skupu kao na referentnom računaru. Poruka `Control digest differs` znači da kontrolna verzija nije prošla proveru pre pokretanja kandidata. Uporedite kontrolnu reviziju, ulazne podatke i profil sa referentnom konfiguracijom. Sačuvajte `run.json`, `results.json` i dnevnike uz SHA kandidata izvan Git repozitorijuma.

## ZIP paketi za Windows

U meniju **Actions → Windows x64 build → Run workflow** izaberite granu. ZIP, `SHA256SUMS` i `contents.json` čuvaju se sedam dana kao artefakt. Izvršavanje ne pravi izdanje. Podrazumevana izgradnja zaobilazi keš. Kada je keš uključen u javnom repozitorijumu, čuva samo preuzete Cargo zavisnosti. Keš nativnih datoteka sadrži zasebne NVIDIA biblioteke i koristi se samo lokalno i u privatnim repozitorijumima.

Za lokalno pakovanje koristite čist Git klon, novu x64 Native Tools sesiju i pouzdan keš izvan klona. Prva skripta preuzima i proverava CUDA 13.1.0 komponente i licence. Koristite nove izlazne direktorijume. Pri potpunom pogotku keša preskočite pripremu i izostavite `-LlamaSource` i `-CudaToolkit`. Pre raspakivanja uporedite heš ZIP datoteke sa `SHA256SUMS`. Uslovi za pokretanje su u datoteci `START.txt`.

~~~powershell
./scripts/prepare-cuda.ps1 -OutputDirectory ../cuda
./scripts/build.ps1 -LlamaSource $env:LLAMA_SRC -CudaToolkit ../cuda -NativeCache ../native-cache -OutputDirectory ../dist -Jobs 2
./scripts/package-windows.ps1 -Bin ../dist/bin -BuildManifest ../dist/package-inputs.json -OutputDirectory ../package
~~~
