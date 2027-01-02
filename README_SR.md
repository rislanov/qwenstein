# <img src="assets/pixelstein.png" width="80" height="80" align="absmiddle" alt="" /> Qwenstein 0.1.0

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md) · [Uputstva](docs/README_SR.md)

**Pokrenite Qwen4-35B-A3B lokalno sa kontekstom od 256K na kartici GeForce RTX 40 sa 12 GB video-memorije.**

**Eksperimentalna verzija · Windows x64 · ZIP ili izvorni kod** · [MIT](LICENSE)

Qwenstein je lokalni server sa API-jem kompatibilnim sa OpenAI-jem za jednog agenta za programiranje. Qwen4-35B-A3B koristi arhitekturu mešavine eksperata (MoE). Za svaki token model bira nekoliko specijalizovanih neuronskih mreža koje se nazivaju eksperti. Qwenstein drži najčešće korišćene eksperte u video-memoriji i deli računanje između procesora i grafičke kartice.

Qwenstein je i otvoren istraživačko-razvojni projekat. Ideje iz naučnih radova i drugih pokretača proveravamo na kartici RTX 4070 Ti sa 12 GB video-memorije i objavljujemo rezultate, uključujući neuspešne. [Dnevnik eksperimenata](docs/experiments/README_SR.md)

| RTX 4070 Ti 12 GB | Kontekst 128K | Kontekst 256K |
|---|---:|---:|
| Obrada upita, tokena/s | **2 022** | **1 968** |
| Generisanje, tokena/s | **71,5** | **60,4** |

Medijane šest hladnih pokretanja sa sintetičkim upitima koji su gotovo popunili svaki kontekstni prozor. Koristili smo Qwenstein izgrađen iz izvornog koda na reviziji [`13a31a0`](bench/aa/current/schedule.json), procesor Core i5-14600KF i 64 GB DDR5 memorije. [Izvorni podaci](bench/aa/current/noise.csv) · [Metod](bench/README_SR.md)

- **Ponovna upotreba prefiksa.** U sintetičkom testu sa gotovo popunjenim prozorom od 256K server je iz aktivnog keša preuzeo 261 743 tokena i obradio 52 nova tokena. Uz isključeno rezonovanje, medijana vremena do prvog vidljivog dela odgovora bila je **0,49 s**.
- **Brzo ponavljanje posle prekida.** Kada je odgovor prekinut tokom slanja, odmah ponovljen isti zahtev pri 256K prikazao je prvi tekst za **0,05 s umesto 92 s**. To su medijane [šest parova merenja](https://github.com/rislanov/qwenstein/pull/62) sa upitom od 174 843 tokena. Ako u kešu nema odgovarajućeg prefiksa, server i dalje obrađuje ceo upit. Brzo ponavljanje je dostupno u verzijama izgrađenim iz aktuelnog izvornog koda. Nema ga u ZIP paketima 0.1.0.
- **Strimovanje odgovora i pozivi alata.** Povežite OpenCode ili drugi klijent koji podržava OpenAI Chat Completions.
- **Praćenje rada uživo.** Pratite brzinu generisanja, zauzeće memorije i opterećenje GPU-a u [pregledaču ili terminalu](#qwenstein-live).

[Poređenje](#poređenje-sa-drugim-pokretačima) · [Brzi početak](#brzi-početak) · [Kako radi](#kako-radi) · [Povezivanje sa OpenCode-om](#opencode) · [Ograničenja](#ograničenja)

## Poređenje sa drugim pokretačima

Sva merenja su izvedena na istoj kartici RTX 4070 Ti 12 GB sa istim datotekama modela. Za poređenje brzine koristili smo verzije Qwensteina izgrađene iz izvornog koda posle izdanja 0.1.0. Za OpenCode smo koristili reviziju [`cb66a18`](bench/compare/README_SR.md#izolovana-serija-na-windows-računaru-šema-2), a za sintetičke upite [`09325df`](bench/compare/README_SR.md#poređenje-u-parovima-na-tri-dubine). Kraće vreme je bolje.

### Zadaci u klijentu OpenCode, poređenje sa llama.cpp

| Zadatak | Ograničenje konteksta | Qwenstein | llama.cpp | Uspešni pokušaji po pokretaču |
|---|---:|---:|---:|---:|
| Popravka jediničnog testa | 128K | 29,3 s | **28,2 s** | 5/5 |
| Popravka greške iz dnevnika izgradnje | 128K | **31,7 s** | 41,1 s | 5/5 |
| Popravka greške u dve datoteke | 128K | **32,3 s** | 34,8 s | 5/5 |
| Popravka repozitorijuma, upit od 89K tokena | 128K | **75,5 s** | 222,3 s | 0/5 |
| Popravka repozitorijuma, upit od 177K tokena | 256K | **123,5 s** | 429,4 s | 0/5 |

Medijane pet pokušaja, sa pokretanjem servera i ocenjivanjem. Qwenstein je zadatke sa dugim upitom završavao oko tri puta brže, ali ih nijedan pokretač nije rešio. Na tri kraća zadatka njegovo ukupno vreme bilo je 10% manje. llama.cpp je koristio KV u formatu Q8 i [dokumentovane argumente](bench/compare/README_SR.md#broj-proverenih-ispravki-po-satu), koji ne zadaju veličinu grupe ni raspored eksperata. Upiti dva servera su se neznatno razlikovali. [Svi pokušaji](bench/compare/patch-current/summary.md)

### Sintetički upiti, poređenje sa RustingStrata i Strata

| Zahtev | Kontekst | Qwenstein | [RustingStrata](https://github.com/RustingStudio/RustingStrata) | [Strata](https://github.com/Niko1221/Strata) ¹ |
|---|---:|---:|---:|---:|
| Prvi, prazan keš | 128K | 65,5 s | **57,7 s** | 30,6 s |
| Prvi, prazan keš | 256K | 133,9 s | **128,4 s** | 66,6 s |
| Sledeći ² | 128K | 0,50 s | 0,75 s | 0,31 s |
| Sledeći ² | 256K | 0,56 s | 1,05 s | 0,36 s |

Medijana vremena do kraja odgovora u šest pokretanja. **Qwenstein je sporiji pri prvom zahtevu.** RustingStrata je trebalo 12% manje vremena na 128K i 4% manje na 256K. Na 4K razlika je bila u granicama šuma. Uzrok još nije utvrđen, a sledeći korak je [profilisanje](https://github.com/rislanov/qwenstein/issues/19).

¹ Strata koristi drugačiji raspored KV podataka i pri konverziji zaokružuje deo težina, pa uslovi nisu jednaki.

² RustingStrata je prijavila jedan token više u kešu i vratila jedan token manje, pa ni u ovim redovima uslovi nisu jednaki.

[Svi rezultati](bench/compare/strata-pairs/summary.md) · [Protokol](bench/compare/README_SR.md#poređenje-u-parovima-na-tri-dubine) · [Ranije poređenje pre izdanja](bench/README_SR.md#ranija-merenja)

### Numerička tačnost

Izlazne raspodele poredimo sa CPU referencom llama.cpp na 43 776 pozicija. Qwenstein je imao srednju KL divergenciju 0,066, a najverovatniji token se poklopio na 94,1% pozicija. llama.cpp sa CUDA podrškom imao je 0,070 i 93,8%. [Detalji](tests/quality/kld/README_SR.md)

## Da li će raditi na mom računaru?

| Komponenta | Šta je potrebno |
|---|---|
| Operativni sistem | Windows x64 |
| Grafička kartica | **Objavljeni ZIP paketi** · RTX 40 (Ada) ili RTX 30 (Ampere) uz eksperimentalnu podršku. Potrebno je najmanje 12 GB video-memorije. Posle inicijalizacije CUDA okruženja treba da ostane oko 10 GiB slobodne video-memorije. RTX 50 nije podržana. |
| Procesor | x86-64 sa podrškom za AVX2, FMA, F16C, BMI1 i BMI2. Procesu su potrebna najmanje dva logička procesora u primarnoj grupi procesora u Windowsu. |
| RAM | Testirano samo sa 64 GB. Keš upita može da zauzme do 16 GiB RAM-a. |
| Disk | 35,2 GB za model i dodatni prostor za izgradnju. Granica keša na disku je manja od dve vrednosti, 32 GiB ili 10% slobodnog prostora pri pokretanju. |

**Eksperimentalna podrška za RTX 30 i 40 sa 8 GB.** Izgradite server iz izvornog koda prema uputstvu ispod. Na serveru i u klijentu postavite ograničenje na `131072` tokena (128K sa odgovorom). Server automatski bira Primary ili Fallback. Testovi su izvedeni na kartici sa 12 GB uz ograničen budžet memorije. [Podešavanje i ograničenja](docs/running_SR.md#postavke-i-povratak)

Podrazumevani direktorijum keša je `%LOCALAPPDATA%\Qwenstein\prompt-cache`. [Promena ograničenja ili isključivanje keša](docs/running_SR.md#postavke-i-povratak)

## Brzi početak

### 1. Preuzmite Qwenstein

Za **ZIP za Windows** instalirajte [Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) i NVIDIA drajver sa podrškom za CUDA 13.1 i NVML. CUDA Toolkit nije potreban.

Za naredne korake potreban je **PowerShell 7.4 ili noviji**. Proverite verziju komandom `$PSVersionTable.PSVersion`. Ako koristite stariju verziju, na primer 5.1, pokrenite `winget install --id Microsoft.PowerShell --source winget` ili koristite [Microsoftov instalacioni program](https://learn.microsoft.com/powershell/scripting/install/install-powershell-on-windows). Otvorite novi terminal, pokrenite `pwsh` i ponovo proverite verziju.

**Testirate RTX 30?** Umesto izdanja v0.1.0 preuzmite [eksperimentalni ZIP](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0-sm86.1) i odgovarajući `SHA256SUMS`. Imena datoteka su ista. Provera na fizičkoj kartici RTX 30 tek predstoji. Podelite rezultate u [#11](https://github.com/rislanov/qwenstein/issues/11).

**Za RTX 40** možete koristiti [v0.1.0](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0) ili isprobati eksperimentalni ZIP.

Preuzmite `qwenstein-0.1.0-windows-x64-cuda13.zip` i `SHA256SUMS` iz istog izdanja u prazan direktorijum. Zadržite oba izvorna naziva. Ako je pregledač dodao `(1)`, uklonite taj nastavak. Pokrenite komande u tom direktorijumu.

```powershell
$ErrorActionPreference = 'Stop'
$zip = 'qwenstein-0.1.0-windows-x64-cuda13.zip'
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ((Get-Content .\SHA256SUMS -Raw).Trim() -ne "$hash  $zip") { throw 'ZIP checksum mismatch' }
if (Test-Path .\qwenstein-0.1.0) { throw 'Choose an empty directory' }
Expand-Archive -LiteralPath $zip -DestinationPath .\qwenstein-0.1.0
Set-Location .\qwenstein-0.1.0
$exe = '.\qwenstein.exe'
```

<details>
<summary>Izgradnja iz izvornog koda</summary>

Instalirajte Git, CMake 3.22+, Ninja, Python 3.12, Rust stable (MSVC), CUDA Toolkit 13.x od verzije 13.1 i Visual Studio sa alatima za izgradnju C++ programa. Pokrenite PowerShell 7.4+ (`pwsh`) iz prozora **x64 Native Tools Command Prompt for Visual Studio**, proverite da li je promenljiva `CUDA_PATH` podešena i pređite u prazan direktorijum. Za izgradnju GGML-a potrebna je revizija projekta llama.cpp navedena u nastavku. [Više o izgradnji](docs/development_SR.md)

```powershell
git clone https://github.com/rislanov/qwenstein.git
cd qwenstein
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout --detach aa16847d7c49c1094d076dc8e1cdd2413b485a98
.\scripts\build.ps1 -LlamaSource ..\llama.cpp
$exe = '.\target\dist\bin\qwenstein.exe'
```

</details>

Proverite grafičku karticu i slobodnu video-memoriju.

```powershell
& $exe info
```

Potražite `sm_89` (RTX 40) ili `sm_86` (eksperimentalna verzija za RTX 30) i red `CPU placement`. Na kartici sa 12 GB cilj je oko 10 GiB (10 240 MiB) slobodne memorije. Server podrazumevano koristi po jednu radnu nit na svakom dostupnom brzom fizičkom jezgru i ostavlja poseban logički procesor za upravljačku nit. Da biste ograničili broj radnih niti na četiri, dodajte `--cpu-workers 4` komandi `serve`. [Problemi pri pokretanju](docs/running_SR.md#problemi-pri-pokretanju)

### 2. Izaberite direktorijum modela i pokrenite server

U istom prozoru PowerShell-a **izaberite jednu opciju** za dve datoteke Unsloth UD-Q4_K_M.

**Već imate obe datoteke?** Unesite putanju do njihovog direktorijuma. Nazivi moraju odgovarati onima u komandi za pokretanje servera ispod. Preskočite skriptu za preuzimanje. Server proverava datoteke pri prvom pokretanju.

```powershell
$modelDir = 'D:\Models\Qwen4'
```

**Koristite verziju iz trenutnog izvornog koda?** Pokrenite `& $exe download-model` iz korena repozitorijuma ili raspakovanog ZIP direktorijuma. Program preuzima datoteke koje nedostaju u `..\qwenstein-artifacts\252c8a4e` pomoću sistemskog `curl.exe` bez PowerShell skripte. Posle uspešnog završetka postavite `$modelDir` na ispisanu putanju. [Izbor direktorijuma i nastavak preuzimanja](docs/model_SR.md)

**Preuzimanje uz ZIP 0.1.0 ili opcionu PowerShell skriptu.** Pokrenite skriptu iz raspakovanog direktorijuma ili korena repozitorijuma. Ona preuzima 35,2 GB pomoću `curl.exe` i proverava obe SHA-256 vrednosti prema [spisku](inputs.lock.json). Ako se veza prekine, ponovite komandu za nastavak.

```powershell
$modelDir = .\scripts\download-model.ps1
```

Da proverite datoteke u svom direktorijumu i **preuzmete one koje nedostaju**, umesto gornje komande koristite `$modelDir = .\scripts\download-model.ps1 -ModelDir 'D:\Models\Qwen4'`. Greška u putanji ili promenjen naziv datoteke mogu pokrenuti novo preuzimanje. Ako Windows blokira skriptu, koristite [direktne veze ili Python](docs/model_SR.md), pa navedite direktorijum kao u prvoj opciji.

Pokrenite server u istom prozoru.

```powershell
$first  = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
& $exe serve $first $second 8080 131072
```

Poslednji argument ograničava ukupnu dužinu upita i odgovora. Za 128K navedite `131072`. Za 256K (`262144`) potrebna je kartica sa najmanje 12 GB video-memorije.

**[Eksperimentalni kontekst od 512K](docs/running_SR.md#eksperimentalni-kontekst-od-512k).** Izgradite server iz izvornog koda i postavite ograničenje na `524288` na serveru i u klijentu. Potrebna je kartica SM86 ili SM89 sa najmanje 16 GB video-memorije. Rad modela sa punim kontekstom od 512K još nije proveren.

**[Eksperimentalni automatski izbor budžeta video-memorije · 16/24 GB](docs/running_SR.md#eksperimentalni-automatski-izbor-budžeta-video-memorije).** U verzijama izgrađenim iz izvornog koda Auto VRAM je podrazumevano uključen za veličine konteksta navedene u vodiču. Da biste ga isključili, pre pokretanja postavite `$env:QWENSTEIN_ENGINE_AUTO_VRAM = '0'`. Provere na fizičkim karticama sa 16 i 24 GB tek predstoje.

U objavljenom ZIP paketu 0.1.0 posle reda `CPU placement` može doći do pauze bez ispisa. Server proverava datoteke nezavisno od skripte. Verzije izgrađene iz ovog izvornog koda prikazuju napredak provere SHA-256 ili pogodak u kešu. U ZIP paketu napravljenom iz ovog koda server može da koristi rezultat skripte za neizmenjene datoteke na lokalnom NTFS disku pod istim nalogom.

### 3. Pošaljite prvi upit

Sačekajte da server ispiše adresu. Aktuelne verzije ispisuju punu [adresu spiska modela](http://127.0.0.1:8080/v1/models). Otvorite je u pregledaču i potražite `qwen4-local`. Ako koristite ZIP paket 0.1.0, dodajte `/v1/models` na kraj ispisane adrese. Putanja `/` vraća HTTP 404.

U drugom prozoru PowerShell-a sledeća komanda takođe treba da ispiše `qwen4-local`.

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/v1/models).data.id
```

Zatražite od modela da napiše funkciju u Pythonu.

```powershell
$body = @{
    model = 'qwen4-local'
    messages = @(@{ role = 'user'; content = 'Write a Python function that adds two integers.' })
    max_tokens = 1024
    reasoning_effort = 'off'
} | ConvertTo-Json -Depth 5

$url = 'http://127.0.0.1:8080/v1/chat/completions'
$reply = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

## Kako radi

**[Detaljan pregled sa dijagramima](docs/architecture_SR.md)** · memorijski budžet, put zahteva, razmena između CPU-a i GPU-a i oporavak

Model ne staje u 12 GB video-memorije. Pažnja, rekurentno stanje i rutiranje ostaju na GPU-u. Eksperti su podeljeni između video-memorije i RAM-a. Tokom generisanja svaki procesor računa eksperte koje čuva.

```mermaid
flowchart TB
    client["OpenCode ili<br/>drugi klijent"] <-->|HTTP · SSE| server["Server u Rustu<br/>upiti i alati"]
    server --> cache["Keš upita<br/>RAM i disk"]
    cache -->|samo novi tokeni| core
    subgraph gpu["GPU · video-memorija"]
        core["Pažnja, rekurentno<br/>stanje, ruter"] --> hot["Česti eksperti"]
        hot --> merge["Zajednički rezultat"]
    end
    subgraph cpu["CPU · RAM"]
        cold["Ostali eksperti<br/>AVX2 niti"]
    end
    core -->|ulazi| cold
    cold -->|rezultati| merge
    cold <-.->|zamena| hot
```

### Ključne odluke

- **GPU direktno predaje posao procesoru.** CUDA kernel upisuje ulaze za eksperte koji nedostaju u memoriju dostupnu i CPU-u i GPU-u, pa postavlja signal. CPU niti računaju eksperte i javljaju kraj svojim signalom. [GPU strana](native/cuda/src/doorbell.cu) · [CPU strana](src/cpu/cpu_pool.rs)
- **Raspored eksperata prati razgovor.** Tokom generisanja server proverava raspored na svaka četiri tokena i menja najviše osam eksperata. Ekspert mora biti tražen u dve uzastopne provere i jasno ispred onog koga zamenjuje. U testu pre izdanja sa fiksnim snimkom na 128K generisanje je ubrzano sa 62,0 na 75,4 tokena/s. [Kod](src/engine/adapt.rs)
- **Dugi upiti se obrađuju u delovima.** Za eksperte van video-memorije izbor procesora zavisi od broja redova u tekućem delu kojima je potreban dati ekspert. Podrazumevano, ako je potrebno obraditi do 16 redova, računanje obavlja CPU. Za više od 16 redova sve redove za tog eksperta obrađuje GPU. [Kod](native/cuda/src/moe_sort.cu)
- **Prekinut odgovor ne ulazi u istoriju.** Kada server otkrije prekid veze tokom slanja odgovora, vraća poslednje potvrđeno stanje, uključujući raspored eksperata. Ako odmah ponovite isti zahtev, verzije izgrađene iz aktuelnog izvornog koda mogu ponovo da koriste obrađen upit ako je njegova kontrolna tačka još u RAM-u. Nijedan od dva ZIP paketa verzije 0.1.0 ne podržava ovu optimizaciju. [Šta ostaje posle prekida](docs/architecture_SR.md#šta-ostaje-posle-prekida)

### Šta smo probali i odbacili

| Ideja | Rezultat | Odluka |
|---|---|---|
| Nacrti tokena pomoću MTP-a | Ubrzanje 1,037×, cilj je bio 1,10× | Zatvoreno |
| Predviđanje ponavljanja iz istorije | 1,006× na fiksnom ulazu, 0,930× na skupu zadataka | Zatvoreno |
| Zamena eksperata posle dva tokena umesto četiri | Bez dobitka na 128K i 256K | Odbačeno |
| Učitavanje eksperata na zahtev u narednim koracima | 0,70 → 0,55 s na 128K, ali 4,9% sporije na 4K | Samo po izboru |

Ovi testovi su izvedeni pre prvog izdanja. [Svi eksperimenti](docs/experiments/README_SR.md)

## OpenCode

Sačuvajte ovu konfiguraciju kao `opencode.jsonc` u korenskom direktorijumu projekta ili dodajte parametre u postojeću konfiguraciju za OpenCode 2. Ako server koristi prozor od 256K tokena, postavite `context` na `262144`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwenstein/qwen4-local",
  "providers": {
    "qwenstein": {
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-local": {
          "name": "qwen4-local",
          "limit": { "context": 131072, "output": 4096 },
          "compatibility": { "maxTokensField": "max_tokens" },
          "body": {
            "temperature": 0,
            "chat_template_kwargs": { "enable_thinking": false }
          }
        }
      }
    }
  }
}
```

**Desktop** — u aplikaciji OpenCode Desktop otvorite direktorijum projekta sa datotekom `opencode.jsonc` i izaberite `qwen4-local`. Posle instalacije aplikacije komanda `opencode` možda neće biti dostupna u promenljivoj `PATH`. Konfiguraciju smo proverili u CLI programu.

**CLI** — pokrenite `opencode` u tom direktorijumu. Ako PowerShell ne pronađe komandu, navedite punu putanju do instaliranog CLI programa, na primer `& 'C:\Tools\OpenCode\opencode-cli.exe'`. Zamenite putanju iz primera svojom.

U ovom primeru rezonovanje je isključeno da bi 4096 izlaznih tokena ostalo za odgovore i pozive alata. [Kako uključiti rezonovanje](docs/running_SR.md#opencode-2--opencodejsonc)

## Drugi klijenti

Podesite osnovni URL na `http://127.0.0.1:8080/v1` i izaberite model `qwen4-local`. Proverite sledeća podešavanja:

- **`max_tokens`** podrazumevano iznosi 256 i obuhvata rezonovanje. Povećajte ga, jer odgovor inače može da se prekine pre vidljivog teksta.
- **`reasoning_effort`** je podrazumevano `high`. Dostupne vrednosti su `off`, `low`, `high` i `xhigh`.
- **Nema uzorkovanja.** Izostavite `temperature` ili ga postavite na `0`. Druge vrednosti vraćaju grešku.
- **Nepodržani parametri.** Server vraća grešku ako pošaljete `stop`, u parametru `response_format` navedete tip različit od `text` ili za `tool_choice` zadate vrednost različitu od `auto`. Nepoznata polja najvišeg nivoa, kao što su `seed` i `top_k`, server ignoriše.

## Qwenstein Live

Uključivanje telemetrije menja ključ keša na disku. Da biste sačuvali postojeći keš, pre pokretanja servera izvršite sledeće komande u njegovom PowerShell prozoru.

```powershell
$env:QWENSTEIN_ENGINE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'Qwenstein\prompt-cache-live'
$env:QWENSTEIN_ENGINE_TELEMETRY_PORT = '8788'
```

Za Live je potreban [izvorni kod](https://github.com/rislanov/qwenstein). Pokrenite server u istom prozoru. U drugom prozoru PowerShell-a iz korenskog direktorijuma repozitorijuma pokrenite `node tools/live/dashboard.mjs web --live` uz Node.js 20+ i otvorite [kontrolnu tablu](http://127.0.0.1:8787). [Uputstvo za terminal i pregledač](tools/live/README_SR.md)

Na slici su simulirani podaci. Za prikaz bez modela pokrenite `node tools/live/dashboard.mjs web`.

![Qwenstein Live prikazuje brzinu generisanja, zauzeće memorije i raspored eksperata](assets/qwenstein-live.png)

## Ograničenja

- Server podržava jednog lokalnog korisnika, tekstualne upite i dve navedene datoteke Unsloth UD-Q4_K_M.
- Server podrazumevano čuva keš upita u RAM-u i na disku. Iz identifikatora tokena u kešu može se rekonstruisati tekst upita. Ne delite datoteke keša. [Podešavanja keša](docs/running_SR.md)
- Kandidat za verziju 0.1.0 nije prošao proveru stabilnosti na test računaru. [Hardverske provere](tests/stand/README_SR.md)
- Sama brzina generisanja ne pokazuje koliko uspešno agent rešava zadatke. U [OpenCode testovima](bench/compare/README_SR.md) svaki od pet scenarija pokrenut je po pet puta na svakom pokretaču. Qwenstein i llama.cpp imali su po **15 uspešnih pokušaja od 25**. U svih deset pokušaja popravke repozitorijuma svaki pokretač je propustio posebno pravilo za `-1`.

## Dokumentacija i licenca

[Server i klijenti](docs/running_SR.md) · [Arhitektura](docs/architecture_SR.md) · [Obnavljanje KLD referenci](docs/restore_SR.md) · [Metodologija merenja](bench/README_SR.md) · [Istorija izmena](CHANGELOG_SR.md) · [Kako doprineti](CONTRIBUTING_SR.md)

Qwenstein se distribuira pod [licencom MIT](LICENSE). Inspiraciju su pružili Strata, llama.cpp i RustingStrata. [Licence komponenti i modela](THIRD_PARTY_SR.md)
