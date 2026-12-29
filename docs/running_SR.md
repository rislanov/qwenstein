# Pokretanje lokalnog servera

[English](running.md) · [Русский](running_RU.md) · [Srpski](running_SR.md)

Posle [izgradnje](development_SR.md) i [obnove ulaza](model_SR.md) pokrenite iz korena repozitorijuma u PowerShell-u. Poslednji argument ograničava ulaz i odgovor zajedno (obično 4096–262144 ID-jeva, za eksperiment ispod tačno 524288).

```powershell
$model = '..\qwenstein-artifacts\252c8a4e'
$first = Join-Path $model 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $model 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
.\target\dist\bin\qwenstein.exe serve $first $second 8080 131072
```

U pregledaču otvorite ispisanu adresu koja se završava sa `/v1/models` i potražite `qwen4-local` ili proverite spisak u drugoj konzoli komandom `Invoke-RestMethod http://127.0.0.1:8080/v1/models`. Uskladite ograničenja klijenta sa kapacitetom servera.

Red `CPU placement` prikazuje grupu procesora u Windowsu, broj radnih niti, brojeve njihovih logičkih procesora i broj procesora upravljačke niti. U primarnoj grupi server poštuje masku afiniteta procesa i njegove podrazumevane skupove procesora. Bira po jednu radnu nit za svako fizičko jezgro najbrže dostupne klase. Ako postoji samo jedna klasa, u obzir dolaze sva jezgra. Za upravljačku nit server prvo bira sporije jezgro, zatim slobodno brzo jezgro, pa drugi logički procesor zauzetog jezgra (SMT). Ako nema slobodnog logičkog procesora, server ostavlja jedno jezgro za upravljanje. Posle promene afiniteta ponovo pokrenite server.

Referentni računar koristi Core i5-14600KF. Ostale konfiguracije i mali broj radnih niti su eksperimentalni. Na sporijem procesoru obrada dugog upita može prekoračiti vreme čekanja grafičke kartice. Posle smanjenja broja niti proverite da li dolazi do prekoračenja.

Napravite novu verziju u praznom direktorijumu. Za povratak sačuvajte prethodnu verziju i njena podešavanja.

## OpenCode 2 · `opencode.jsonc`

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

U ovom primeru model u svakom koraku bira najverovatniji token. Rezonovanje je isključeno, pa je svih 4096 izlaznih tokena dostupno za odgovor i pozive alata. Da biste uključili rezonovanje, uklonite `chat_template_kwargs` iz objekta `body` i ostavite `temperature` na `0`. Server podrazumevano koristi nivo `high`. Rezonovanje se uračunava u ograničenje `output`, pa ga povećajte ako se odgovori prekidaju. Uz `enable_thinking: false` nemojte postavljati `reasoning_effort` na `low`, `high` ili `xhigh`.

## Postavke i povratak

Postavite promenljive pre pokretanja. Na primer, `$env:QWENSTEIN_ENGINE_CACHE_DIR = '..\cache-check'` odvaja keš. Za veličinu koristite bajtove ili sufikse `M` i `G`. Za Live navedite zaseban port različit od nule u `QWENSTEIN_ENGINE_TELEMETRY_PORT`.

| Podešavanje | Podrazumevana vrednost | Kada ga promeniti i kako vratiti prethodno stanje |
|---|---|---|
| `serve SHARD1 SHARD2 PORT CONTEXT` | Obavezni argumenti | Navedite datoteke modela, lokalni port i ukupan kapacitet tokena. Uskladite ograničenja klijenata. |
| `--adapt 0` | Automatski raspored eksperata | Primenjuje statički raspored. Uklonite `--adapt 0` za automatski izbor. |
| `--cpu-workers N` | `auto` | Ograničava broj radnih niti procesora za `serve`, `bench` i `kld`. Navedite pozitivan ceo broj, na primer `--cpu-workers 4`. Za automatski izbor izostavite opciju ili navedite `auto`. |
| `QWEN_ON_DEMAND` | Isključeno | Postavite `1` za eksperimentalno učitavanje eksperata na zahtev pri nastavku sesije kada su ispunjeni uslovi. Uklonite promenljivu za povratak. |
| `QWENSTEIN_LIVE_HARDWARE` | Uključeno uz telemetriju uživo | Pre pokretanja postavite `0` da isključite zajedničko uzorkovanje podataka o CPU-u, GPU-u, PCIe vezi i disku na Windowsu. [Obuhvat merenja](../tools/live/README_SR.md#sistemski-brojači-windowsa) |
| `QWENSTEIN_ENGINE_GEOMETRY` | Automatski prema kartici i veličini konteksta | Koristite `floating` samo na karticama sa najmanje 12 GB, osim pri 512K. Opcije za testiranje su opisane ispod. |
| `QWENSTEIN_ENGINE_AUTO_VRAM` | Uključen za odgovarajuće konfiguracije sa 16 i 24 GB | Vrednost `0` vraća prethodne budžete, a `1` izričito uključuje režim. Uklonite promenljivu za automatski izbor. |
| `QWENSTEIN_ENGINE_PREFILL_RETRY` | Uključeno | Koristite `0` za dijagnostiku kašnjenja CPU zadatka bez ponavljanja bloka. Uklonite promenljivu za povratak. |
| `QWENSTEIN_ENGINE_BARE_BOOLEAN` | `1` | Za strogo tumačenje logičkih vrednosti u pozivima alata koristite `0`. Za kompatibilno tumačenje postavite `1`. |
| `QWENSTEIN_ENGINE_CACHE_RAM` | Najmanja vrednost između 16 GiB, 25% RAM-a i ukupnog RAM-a umanjenog za veličinu GGUF datoteka i 16 GiB. Ako je rezultat nula, keš aktivne sesije i zajedničkih prefiksa iznosi 512 MiB. | Prilagodite granicu dostupnom RAM-u ili unesite `0` za isključivanje. Uklonite promenljivu da vratite formulu. Pri nedostatku sistemske memorije server privremeno obustavlja ponovno korišćenje RAM keša. |
| `QWENSTEIN_ENGINE_CACHE_DISK` | Manja vrednost između 32 GiB i 10% slobodnog prostora na disku pri pokretanju | Zadajte granicu ili `0` da isključite keš na disku. Uklonite promenljivu za povratak. |
| `QWENSTEIN_ENGINE_CACHE_DIR` | `%LOCALAPPDATA%\Qwenstein\prompt-cache` | Za izolovana pokretanja odredite zaseban direktorijum. Uklonite promenljivu za povratak. |
| `QWENSTEIN_ENGINE_CACHE_IDLE_SAVE` | `0` | Uz keš na disku probajte `30` sekundi za čuvanje nakon neaktivnosti i učitavanje pri sledećem pokretanju. Postavite `0` da isključite obe funkcije. |
| `QWENSTEIN_ENGINE_AGENT_API` | `0` | Postavite `1` za eksperimentalne Responses i Messages ili `0` da ih isključite. |
| `QWENSTEIN_ENGINE_REPLAY_IDS` | Isključeno | Postavite `1` za beleženje heša generisanih identifikatora radi ponavljanja sesije. Uklonite promenljivu nakon snimanja. |
| `QWENSTEIN_ENGINE_PREFILL_CPU_TIME` | Isključeno | Postavite `1` za merenje CPU vremena tokom dijagnostike. Uklonite promenljivu pre merenja u produkciji. |

Sistem za izgradnju postavlja `QWENSTEIN_ENGINE_LIB_DIR` i `QWENSTEIN_GGML_LIB_DIR`.

### Eksperimentalni profil za 8 GB

Za RTX 30 (SM 8.6) ili RTX 40 (SM 8.9) sa 8 GB izgradite server iz izvornog koda. Ostavite promenljivu `QWENSTEIN_ENGINE_GEOMETRY` nepodešenu. Za 128K podesite server i klijent na `131072` tokena, uključujući šablon razgovora, opise alata i odgovor. Server pri pokretanju odbija veći prozor.

Posle pripreme CUDA bafera server prvo pokušava da koristi Primary. Ako nema dovoljno slobodne video-memorije ili provera pri dodeli memorije ne uspe, server pokušava da koristi Fallback. Oba režima zadržavaju traženu veličinu konteksta. Ako nema mesta ni za jedan, zatvorite druge aplikacije koje koriste GPU i ponovo pokrenite server. Komanda `info` očitava memoriju pre dodele bafera.

| `geometry.level` | Slobodna video-memorija posle pripreme | `prefill_chunk` pri 128K |
|---|---:|---:|
| `primary` | 6656 MiB | 4096 |
| `fallback` | 6144 MiB | 2048 |

Pri 64K oba režima koriste blokove od 4096 tokena. U zapisu `server policy` proverite da li je `geometry.profile` podešen na `8gb`. Izabrane parametre i razlog izbora prikazuju `geometry.level`, `geometry.reason`, `prefill_chunk` i `slots_per_pool`.

Testovi su izvedeni na RTX 4070 Ti sa 12 GB uz ograničen budžet memorije. Provera na fizičkim karticama sa 8 GB ostaje otvorena u [#32](https://github.com/rislanov/qwenstein/issues/32). Pri 4K u dijagnostičkom testu Quick režim Primary je imao 5550 od 5952 podudaranja za top-1, tri manje od minimuma. Oba režima su prošla dijagnostički test Full.

### Eksperimentalni kontekst od 512K

Izgradite izvršnu datoteku i DLL iz iste revizije izvornog koda. Potrebna je kartica SM86 ili SM89 sa najmanje 16 GB video-memorije. Pri 512K Auto VRAM je podrazumevano uključen na karticama sa 24 GB. Na karticama sa 16 GB budžet ostaje isti. Ova verzija ne podržava RTX 50.

Na kartici RTX 4070 Ti sa 12 GB server je [odbio pokretanje sa 512K, a zasebno ručno pokretanje sa 128K je uspelo](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8181282519). U [zasebnim testovima](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8189106035) bez učitavanja modela proverili smo mehanizam retke pažnje na poslednje četiri pozicije i obnovili 5760 MiB istorije na GPU-u. Rad modela sa punim kontekstom od 512K na karticama sa 16, 24 i 32 GB još nije proveren.

Ostavite `QWENSTEIN_ENGINE_GEOMETRY` nepodešenom. Koristite poseban direktorijum keša. Postavite poslednji argument servera i `limit.context` klijenta na tačno `524288`. Ako je `limit.output` podešen na `32768`, za ulaz ostaje 491.520 tokena uključujući šablon razgovora i opise alata. U punom snimku samo istorija KV i indeksa zauzima 5760 MiB. Za ponovno korišćenje celog snimka proverite ograničenje `QWENSTEIN_ENGINE_CACHE_RAM`.

Kada je automatsko proširenje budžeta isključeno, proverite da je `geometry.profile` jednak `512k`, a `geometry.level` jednak `primary` ili `fallback`. Posle pripreme CUDA okruženja potrebno je oko 14.585 MiB slobodne video-memorije za osnovni budžet ili 14.073 MiB za rezervni. Ako nema dovoljno memorije ni za jedan budžet, server odbija pokretanje. Ne smanjuje automatski veličinu konteksta. Uz priloženi profil server automatski bira raspored eksperata. Prilagođeni profil ili `--adapt 0` koristi statički raspored uz iste provere memorije. Ranije se pri ovoj veličini koristio neprovereni režim `floating`. Sada pri 512K server odbija `floating`, profile za 8 GB i pokretanje sa nedovoljno memorije. Za povratak vratite prethodni direktorijum keša i oba ograničenja, pa ponovo pokrenite server.

### Eksperimentalni automatski izbor budžeta video-memorije

Izgradite server iz izvornog koda. Na podržanim karticama SM86 i SM89 server automatski pokušava da zadrži više eksperata u video-memoriji za kontekste iz tabele. Koristite priloženi profil, ostavite `QWENSTEIN_ENGINE_GEOMETRY` nepodešenom i izostavite `--adapt 0`. Podesite istu veličinu konteksta na serveru i u klijentu. Kontekst od 512K i dalje birate ručno.

| Klasa kartice | Konteksti sa proširenim budžetom |
|---|---|
| 16 GB | 128K i 256K |
| 24 GB | 128K, 256K i 512K |

Za automatski izbor ukupna memorija koju prijavljuje CUDA može da odstupa najviše 256 MiB od 16 ili 24 GiB. Na ostalim karticama, uključujući one sa 8 i 12 GB, podrazumevane postavke ostaju iste. Vrednost `QWENSTEIN_ENGINE_AUTO_VRAM=1` omogućava korišćenje granica klase od 16 ili 24 GB i na podržanim karticama srednjeg ili većeg kapaciteta. Sve provere memorije ostaju na snazi.

Posle pripreme CUDA okruženja server bira fiksni budžet u koracima od 512 MiB i ponovo proverava slobodnu memoriju nakon alokacije. Ako nema dovoljno memorije, može da se vrati na prethodni budžet ili da odbije pokretanje. Veličina konteksta ostaje ista.

Kada je budžet proširen, u dnevniku servera `geometry.expanded` ima vrednost `true`, a `geometry.ranking` vrednost `embedded:expanded-v1.qprof`. Profil svih 10.240 eksperata ugrađen je u izvršnu datoteku. Prva 3642 zapisa zadržavaju prethodni redosled. Izbor proširenog profila ne zavisi od radnog direktorijuma. Za keš na disku zadržite izvorni `profiles/default.qprof` na njegovom mestu. Ako polje `geometry.expanded` nedostaje ili ima vrednost `false`, važi prethodni budžet. Polja `geometry.plan_id` i `geometry.reason` prikazuju plan i razlog izbora, `expert_budget_bytes` prikazuje budžet eksperata u bajtovima, a `geometry.initial_resident_experts` broj eksperata na GPU nakon rezervisanja mesta za adaptaciju.

Promena rasporeda može dovesti do pokretanja sa praznim kešom i promeniti generisane tokene. Pri [ponovnom izvođenju dugih sesija](https://github.com/rislanov/qwenstein/issues/35#issuecomment-8200320525) procenjen je udeo pogodaka pri statičkom rasporedu. Brzina i potrošnja memorije na fizičkim karticama sa 16 i 24 GB još nisu proverene.

Ako se server ne pokreće ili radi sporije, postavite `$env:QWENSTEIN_ENGINE_AUTO_VRAM = '0'` i ponovo ga pokrenite sa prethodnim budžetima. Za povratak na automatski izbor izvršite `Remove-Item Env:QWENSTEIN_ENGINE_AUTO_VRAM -ErrorAction SilentlyContinue` i ponovo pokrenite server.

### Provera na kartici sa najmanje 12 GB

Za proveru na većoj kartici pre pokretanja postavite `$env:QWENSTEIN_ENGINE_GEOMETRY = '8gb'`. Vrednost `8gb-fallback` bira manji budžet, a `fixed-4k` zadržava standardni budžet uz blokove od 4096 tokena. Koristite poseban direktorijum keša za svako pokretanje. Za povratak na automatski izbor uklonite promenljivu i ponovo pokrenite server.

Proverite `geometry.level`, `slots_per_pool` i `fitted` u zapisu `server policy`. Ako nema dovoljno memorije za osnovne skupove slotova, server pokušava sa manjim skupovima (`fallback`). Smanjenje konteksta samo po sebi ne uklanja prag slobodne video-memorije u režimu `fixed`. [Proverite dostupnu memoriju](#problemi-pri-pokretanju). Za automatski izbor režima `fitted` potrebni su priloženi profil i najmanje 700 MiB slobodne VRAM memorije posle učitavanja.

## Čuvanje zapisa keša na disku

**Pri pokretanju server briše nekompatibilne datoteke `.qwc` iz izabranog direktorijuma.** Za svaku konfiguraciju odredite poseban direktorijum pomoću `QWENSTEIN_ENGINE_CACHE_DIR`. Da biste sačuvali sesiju za dijagnostiku, zaustavite server i kopirajte direktorijum pre pokretanja sa drugim podešavanjima.

Ključ keša zavisi od builda (uključujući DLL pozadinskog modula), težina modela, profila, veličine konteksta, režima raspoređivanja eksperata i geometrije memorije. Čak i uz ista podešavanja, ako je dostupno manje video-memorije, server može da pređe sa `primary` na `fallback` i time promeni ključ.

Ključ keša zavisi od izabranog plana i redosleda eksperata. Vrednost `QWENSTEIN_ENGINE_AUTO_VRAM` ne ulazi u ključ, kao ni `QWENSTEIN_ENGINE_CACHE_*` i `QWENSTEIN_ENGINE_LIB_DIR`. Ostale promenljive `QWENSTEIN_ENGINE_*`, uključujući `QWENSTEIN_ENGINE_TELEMETRY_PORT` za Live, i dalje utiču na ključ.

Iz identifikatora tokena u kešu može se rekonstruisati tekst upita. Ne prilažite datoteke keša uz izveštaje o greškama. Da biste isključili keš na disku, pre pokretanja postavite `$env:QWENSTEIN_ENGINE_CACHE_DISK = '0'`. Postojeće datoteke ostaju na disku.

## Provera ponovnog pokretanja

Uz uključen disk pozovite alat, pritisnite Ctrl+C i sačekajte izlazak. Pokrenite isti build sa istim argumentima komande `serve`, profilom, direktorijumom keša i vrednostima promenljivih `QWENSTEIN_ENGINE_*`. Proverite da li se vrednosti `fitted`, `geometry.level`, `slots_per_pool` i `arena_bytes` u zapisu `server policy` podudaraju sa onima iz prethodnog pokretanja. Nastavite razgovor rezultatom alata. `X-Qwenstein-Session` je opcioni. Proverite `cache_source`, `cached_ids` i `new_ids` u `request timing`. Pri strimovanju `ttft_s` meri vreme do prvog sadržajnog događaja, a za JSON obuhvata ceo odgovor.

Pri odstupanju sačuvajte dnevnike i keš za dijagnostiku. Vratite poslednje proverene izvršne datoteke, DLL i profil sa novim direktorijumom keša. Ponovite proveru modela i ponovnog pokretanja.

## Problemi pri pokretanju

Pre preuzimanja modela pokrenite `.\target\dist\bin\qwenstein.exe info`. Prva dva reda imaju ovaj oblik.

```text
<GPU name> sm_89
<free> MiB free / <total> MiB total VRAM
```

Ako pokretanje ili prvi zahtev ne uspe, potražite celu poruku o grešci u konzoli servera.

| Simptom | Šta proveriti |
|---|---|
| Nedostaje DLL | Držite sve datoteke iz `target\dist\bin` zajedno. Proverite `CUDA_PATH` i ponovite [izgradnju](development_SR.md). |
| `Unsupported GPU`, `check CUDA device: backend status 3`, `open device arena: backend status 3` | Greška u radu sa CUDA okruženjem. Proverite drajver i pokrenite `info`. Očekujte `sm_89` za RTX 40 ili `sm_86` za RTX 30 u eksperimentalnoj verziji. Za ovu eksperimentalnu verziju iz izvornog koda potrebno je najmanje 8 GB, a za ranije ZIP pakete 12 GB. |
| `CPU pool needs at least two available logical processors` | Omogućite procesu da koristi najmanje dva logička procesora u primarnoj grupi. Proverite masku afiniteta i skupove procesora, pa ponovite komandu `info`. |
| `pin CPU worker` / `pin graph host outside the worker set` | Ako se afinitet promenio, ponovo pokrenite server. Izgradite izvršnu datoteku i DLL pozadinskog sistema zajedno. |
| `open device arena: backend status 2` | Dodela memorije nije uspela. Zatvorite druge programe koji koriste GPU i ponovo pokrenite `info`. Na karticama sa 12 GB cilj je oko 10 GiB slobodne memorije. Za 8 GB pogledajte profil iznad. |
| Prvo pokretanje deluje zaglavljeno | U ZIP paketu 0.1.0 provera posle reda `CPU placement` može da teče bez ispisa. U verzijama izgrađenim iz ovog koda terminal na stderr prikazuje broj bajtova za svaki deo. Preusmereni zapis prikazuje samo početak i rezultat ili pogodak u kešu. Sačekajte adresu servera. Ako se heš ne poklapa, [proverite datoteke](model_SR.md). |

**Samo za kartice sa najmanje 12 GB, osim pri 512K.** Da biste veličinu memorijskog prostora prilagodili slobodnoj video-memoriji, postavite `$env:QWENSTEIN_ENGINE_GEOMETRY = 'floating'` u prozoru PowerShell-a iz kog pokrećete server i ponovo pokrenite server. Ako i dalje nema dovoljno memorije, smanjite kontekst i uskladite ograničenje klijenta. Za povratak na automatski izbor uklonite `QWENSTEIN_ENGINE_GEOMETRY` i ponovo pokrenite server.
