# <img src="assets/pixelstein.png" width="80" height="80" align="absmiddle" alt="" /> Qwenstein 0.1.0

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md) · [Uputstva](docs/README_SR.md)

**Pokrenite Qwen4-35B-A3B lokalno sa kontekstom od 256K na kartici GeForce RTX 40 sa 12 GB video-memorije.**

**Eksperimentalna verzija · Windows x64 · ZIP ili izvorni kod** · [MIT](LICENSE)

Qwenstein je lokalni server sa API-jem kompatibilnim sa OpenAI-jem za jednog agenta za programiranje. Qwen4-35B-A3B koristi arhitekturu mešavine eksperata (MoE). Za svaki token model bira nekoliko specijalizovanih neuronskih mreža koje se nazivaju eksperti. Qwenstein drži najčešće korišćene eksperte u video-memoriji i deli računanje između procesora i grafičke kartice.

| RTX 4070 Ti 12 GB · kontekst 256K | Tokena/s |
|---|---:|
| Obrada upita | **1 802** |
| Generisanje | **68,72** |

Merenje na razvojnoj verziji sa 258 048 ulaznih tokena, procesorom Core i5-14600KF i 64 GB DDR5 memorije. [Metod merenja](bench/README_SR.md)

[Brzi početak](#brzi-početak) · [Povezivanje sa OpenCode-om](#opencode) · [Ograničenja](#ograničenja)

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

## Zašto Qwenstein?

| Ukupno vreme, manje je bolje | Kontekst 256K, pet zahteva | Snimljene OpenCode sesije |
|---|---:|---:|
| **Qwenstein** | **136,23 s** | **33,06 s** |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 282,21 s | 58,92 s |
| [Strata](https://github.com/Niko1221/Strata) | 369,15 s | 35,31 s |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | 502,15 s | 43,52 s |

Razvojna verzija je merena na kartici RTX 4070 Ti 12 GB uz Core i5-14600KF i 64 GB DDR5 memorije. Test na 256K izveden je jednom. Za OpenCode je prikazana medijana tri ponavljanja. Podešavanja i odgovori pokretača su se razlikovali. [Svi rezultati, ograničenja i lokalni test na 4K](bench/README_SR.md)

U ponovljenim sesijama klijenta OpenCode, Qwenstein je imao najkraće ukupno vreme HTTP zahteva. Strata je ranije vraćala prvi deo odgovora posle poziva alata.

- **Ponovna upotreba prefiksa.** U testu na 128K uporedili smo dve verzije Qwensteina. Kada je server počeo da koristi keširani početak razgovora bez zaglavlja sesije, vreme do prvog sadržajnog SSE događaja u drugom odgovoru [palo je sa 49,5 na 0,2 s](docs/experiments/README_SR.md).
- **Strimovanje odgovora i pozivi alata.** Povežite OpenCode ili drugi klijent koji podržava OpenAI Chat Completions.
- **Praćenje rada uživo.** Pratite brzinu generisanja, zauzeće memorije i opterećenje GPU-a u [pregledaču ili terminalu](#qwenstein-live).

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
- Gore navedeni testovi brzine ne pokazuju koliko dobro agent rešava zadatke. U zasebnom [zadatku izmene repozitorijuma u klijentu OpenCode](bench/compare/README_SR.md) nijedan test nije dao ispravno rešenje. Pri 128K OpenCode je blokirao neočekivanu komandu i test je prekinut pre ocenjivanja. Pri 256K rešenje nije prošlo skrivene provere.

## Dokumentacija i licenca

[Server i klijenti](docs/running_SR.md) · [Arhitektura](docs/architecture_SR.md) · [Obnavljanje KLD referenci](docs/restore_SR.md) · [Metodologija merenja](bench/README_SR.md) · [Istorija izmena](CHANGELOG_SR.md) · [Kako doprineti](CONTRIBUTING_SR.md)

Qwenstein se distribuira pod [licencom MIT](LICENSE). Inspiraciju su pružili Strata, llama.cpp i RustingStrata. [Licence komponenti i modela](THIRD_PARTY_SR.md)
