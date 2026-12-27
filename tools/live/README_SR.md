# Qwenstein Live

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Pokrenite iz korena repozitorijuma uz Node.js 20+ bez dodatnih paketa. Podrazumevano se prikazuje demonstracija bez veze sa serverom. Režim Live samo čita podatke i zahteva izdanje Qwenstein sa podrškom za telemetriju.

## Režim Live na ciljnom računaru sa Windowsom

Pratite [uputstvo za izgradnju Qwenstein](../../README_SR.md#brzi-početak). Za Live koristite poseban direktorijum za keš na disku. Ako promenite port za telemetriju, server pri pokretanju može da obriše nekompatibilne zapise. [Podešavanja keša](../../docs/running_SR.md)

U PowerShell prozoru u kojem ćete pokrenuti server postavite obe promenljive pre pokretanja mehanizma.

```powershell
$env:QWENSTEIN_ENGINE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'Qwenstein\prompt-cache-live'
$env:QWENSTEIN_ENGINE_TELEMETRY_PORT = '8788'
.\target\dist\bin\qwenstein.exe serve SHARD1.gguf SHARD2.gguf 8080 131072
```

Pokrenite jedan klijent ili oba u zasebnim terminalima na istom računaru.

```powershell
node tools/live/dashboard.mjs cli --live
node tools/live/dashboard.mjs web --live
```

Otvorite [kontrolnu tablu](http://127.0.0.1:8787). Klijenti podrazumevano koriste port 8788 za telemetriju. Ako ga promenite, postavite istu promenljivu u svim terminalima. Ćaskanje, tabla i telemetrija zahtevaju različite portove. Neispravan ili zauzet port telemetrije sprečava pokretanje. Da biste isključili telemetriju, uklonite promenljivu komandom `Remove-Item Env:QWENSTEIN_ENGINE_TELEMETRY_PORT` i ponovo pokrenite mehanizam.

### Učestalost osvežavanja u režimu Live

Oba klijenta se podrazumevano osvežavaju jednom u sekundi. Pre pokretanja u terminalu klijenta postavite `QWENSTEIN_LIVE_HZ` na 1, 2 ili 5. Svaki klijent nezavisno određuje učestalost očitavanja i prikaza. Za promenu učestalosti u pregledaču ponovo pokrenite veb klijent i učitajte stranicu. Mehanizam može da nastavi rad.

```powershell
$env:QWENSTEIN_LIVE_HZ = '5'
node tools/live/dashboard.mjs web --live
```

Za terminal postavite istu promenljivu pre `node tools/live/dashboard.mjs cli --live`. Pri 1 Hz promena se može videti tek posle sekunde. Kratak zahtev može da se završi između očitavanja, a niz migracija prikazuje se sa manje detalja. Grafikoni u pregledaču i dalje pokrivaju 30 ili 60 sekundi. Svaka kolona u terminalu predstavlja jedno očitavanje.

### Telemetrija

Mehanizam obrađuje `GET /telemetry` preko lokalnog IPv4 interfejsa u zasebnoj niti. Veb server prosleđuje zahteve pregledača na tu putanju. Svaki lokalni proces može da čita snimak. Oba porta zadržite lokalno. Snimak sadrži zbirne brojače, trajanja, uzorak stanja eksperata i veličine alokacija. Izostavljeni su ulazni i generisani tekst, ID tokena, putanje i pristupni podaci. Klijenti očitavaju do 5 puta u sekundi. Pri prekidu veze brišu prikaz i pokušavaju ponovo bez prelaska na demo podatke. Pauza utiče samo na prikaz. Ako je uključeno smanjeno kretanje u pregledaču, simulacija se pri učitavanju pauzira. U režimu Live očitavanja se osvežavaju bez animacije prenosa.

### Tumačenje podataka uživo

- Request broji pokušaje generisanja na serveru. Idle prethodi prvom zahtevu. Complete i Failed čuvaju poslednji rezultat. Greške provere i prijema u keš pre generisanja ne pokreću praćenje.
- Prefix označava granicu obnovljenog konteksta. Input napreduje posle svakog uspešnog bloka. Brzina prefill je broj novih ID podeljen trajanjem faze prefill. TTFT meri obradu do izbora prvog ID (`first_token_s`). Vidljivi SSE događaj (`ttft_s`) može uslediti kasnije.
- Decode prikazuje prosečnu brzinu uspešnih pohlepnih koraka posle prvog ID do poslednjeg izbora uključivo. Prvi ID i završni unos samo za kontrolnu tačku su isključeni. Output tokom generisanja broji izabrane ID, a konačan broj daje parser odgovora. Neuspeli pokušaji ne ulaze u sačuvani kontekst.
- Hit je procenat ruta dekodiranja bez promašaja. Mapa pokriva L12–23, E00–47. Adaptivna politika ističe potražnju iz poslednjeg prozora od četiri tokena. Statički raspored ne prikazuje potražnju. Broj adaptivnih zamena može pasti pri vraćanju ili resetovanju. Mapa prikazuje objavljen raspored bez kopiranja u toku.
- Arena GPU, slobodna VRAM, memorija za KV i mesta za eksperte odnose se na pokretanje. RAM prati keš upita na granicama zahteva. Disk prikazuje veličine GGUF datoteka i ograničenje keša. Sistemski pokazatelji ispod mere aktivnost celog računara i ne izdvajaju prenose pojedinačnih eksperata.

### Migracije eksperata

Koristite usklađene verzije Qwenstein i table. U adaptivnom režimu oba klijenta čitaju postojeći snimak rasporeda. Opcione trojke `queued` i `promotion` označavaju sloj, dolazećeg i istisnutog eksperta. Monitor bira jednu zamenu po opaženom krugu, prvenstveno odredište na mapi. Ostala odredišta prikazuje samo po ID. Statički raspored nema migracije.

- **QUEUED** znači da je mehanizam zakazao kopiranje i još nije objavio raspored. Oznaka čeka kod RAM. Pri objavi istisnuti ekspert gubi mesto na GPU. To ne podrazumeva povratni prenos.
- **REPLAY** prikazuje objavljeni prenos RAM → VRAM tokom oko 0,8 s pri 5 Hz i jedne sekunde pri 1 ili 2 Hz. Položaj oznake odgovara vremenu reprodukcije. Mapa i brojači i dalje prikazuju poslednji snimak.
- **RESIDENT** označava odredište. **PUBLISHED** beleži raniji prenos kada novije zamene sprečavaju potvrdu smeštaja van mape. Animacija ne meri napredak, trajanje ni propusni opseg DMA.

Čak i pri 5 Hz klijent može propustiti stanja u redu i međukrugove. Od niza prenosa vidi se poslednji opaženi. Svako povezivanje postavlja početno stanje. Novi zahtevi, neuspeli potezi i opaženi padovi brojača brišu prethodnu reprodukciju. Za ukupan broj koristite brojač zamena.

### Sistemski brojači Windowsa

Izgradnja Qwenstein postavlja `qwenstein-host.exe` pored `qwenstein.exe`. Držite ih zajedno. Kada je telemetrija uključena, prvi lokalni zahtev table pokreće jedan pomoćni proces sa prioritetom ispod normalnog. Terminal i pregledač dele isti keširani uzorak. Proces čita Windows PDH i NVIDIA NVML bez stvaranja CUDA konteksta. Bez upita klijenata nema očitavanja. Pauza ne prekida upite. Zatvorite klijente da zaustavite prikupljanje.

Live klijenti traže nazive modela procesora i grafičke kartice putem zaglavlja `X-Qwenstein-Models: 1`. Opciona polja `host.cpuModel` i `host.gpuModel` sadrže samo nazive modela. PCI adresa ostaje u okviru pokretačkog programa i pomoćnog procesa. Ako naziv nije dostupan, ostaje opšta oznaka. Simulacija koristi primere hardvera.

- **CPU** pokazuje ukupno vreme zauzetosti procesora u Windowsu (`\\Processor(_Total)\\% Processor Time`). Vrednost može odstupati od opterećenja korigovanog prema frekvenciji u upravljaču zadacima. Podaci za **GPU** i **PCIe** odnose se na grafičku karticu koju koristi model. Pomoćni proces pri pokretanju jednom pronalazi uređaj u NVML-u na osnovu PCI adrese. Ako ga ne pronađe, ta očitavanja ostaju prazna.
- **PCIe RX / TX** prikazuje podatke koje GPU prima i šalje u MiB/s. Brzine se računaju prema [brojačima bajtova NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlFieldValueEnums.html) i njihovim vremenskim oznakama. Za 32-bitne brojače pomoćni program vrši dva očitavanja u razmaku od oko 20 ms i koristi stvarno proteklo vreme. Ako veza za to vreme može preneti 4 GiB ili je brzina iznad granice veze, ostaje praznina. Oznaka `20 ms` označava i par kratkih očitavanja i rezervno [kratko merenje protoka](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) koje može propustiti nalete saobraćaja.
- **Disk** prikazuje čitanje i pisanje u MiB/s za logički volumen prema slovu diska prvog dela modela. Obuhvata i druge procese na tom volumenu. Ne određuje fizički medij, ne prati tačke montiranja i ne sabira delove na različitim volumenima. Nema očitavanja za putanje bez lokalnog slova diska. Veb grafikoni sabiraju oba smera, dok se brojevi prikazuju odvojeno.

Sakupljač traži najviše jedno očitavanje u sekundi bez obzira na broj klijenata. [Brojačima brzine Windowsa](https://learn.microsoft.com/en-us/windows/win32/perfctrs/collecting-performance-data) trebaju dva uzorka. Crtica označava nedostajuću vrednost. Pregledač skriva sistemski panel ako nema uzorka ili je star tri sekunde. Ako se pomoćni proces ne pokrene ili se završi, podaci mehanizma i dalje pristižu. Posle popravke ponovo pokrenite server. Da isključite samo sistemske podatke, postavite `$env:QWENSTEIN_LIVE_HARDWARE = '0'` pre pokretanja servera. Uklonite promenljivu da ih vratite.

### Provera na ciljnom računaru

Pri [proveri na Windowsu](../../tests/live/README_SR.md) isprobajte oba klijenta posle ponovnog pokretanja servera. Prekinite zahtev sa strimingom pa ga ponovite. Proverite da li brojači zahteva i keša odgovaraju novoj sesiji.

Na računaru sa više grafičkih kartica pre pokretanja servera pomoću promenljive `CUDA_VISIBLE_DEVICES` izaberite podržanu karticu koja nije podrazumevana. Uporedite model sa izlazom komande `qwenstein info` u istom terminalu. Tokom izvršavanja uporedite opterećenje i PCIe saobraćaj sa očitavanjima NVIDIA alata za izabranu karticu, posebno ako su dve kartice istog modela.

Za proveru izdanja i dalje su potrebni popunjeni dugi konteksti, poređenje krugova na čekanju, objava, istiskivanja i vraćanja sa dnevnikom rasporeda i poređenje sistemskih očitavanja sa alatima Windows Performance Monitor i NVIDIA.

## Simulacija

```sh
node tools/live/dashboard.mjs cli
node tools/live/dashboard.mjs web
```

Za istovremeni rad koristite zasebne terminale. Otvorite [lokalnu tablu](http://127.0.0.1:8787) ili navedite drugi port posle `web`. Ctrl+C zaustavlja server. Server isporučuje priložene datoteke table iz memorije na lokalnom interfejsu. Posle izmene datoteka ponovo ga pokrenite.

## Komande terminala u demonstraciji

Koristite UTF-8 terminal sa 256 boja i najmanje 76 kolona × 24 reda. Za znakove neodređene širine izaberite uski prikaz da blokovi i strelice zauzmu po jednu kolonu.

| Taster | Prikaz ili radnja |
| --- | --- |
| 1 | Pulse prikazuje skorašnji protok, opterećenje GPU i CPU, memoriju i napredak |
| 2 | Expert map prikazuje uzorak slojeva L12–23 i eksperata E0–47 |
| 3 | Transfers prikazuje nivoe skladištenja, PCIe saobraćaj i simulirane komponente kašnjenja |
| 4 | Dock prikazuje primere zapisa dnevnika sa sažetim metrikama |
| Space | Pauza ili nastavak |
| Tab | Uključiti ili isključiti prikaz prefiksa, ulaza, izlaza i proteklog vremena |
| r | Ponovo početi od faze prefill u trenutnom prikazu |
| q ili Esc | Izlaz |

## Veb interfejs

Pritisnite Pause da pregledate kadar. Pređite pokazivačem preko grafikona protoka ili ćelije mape ili ih dodirnite za detalje. Možete birati između 30 i 60 sekundi. Samo u simulaciji Replay pokreće novi prefill i početni prikaz se otvara tokom dekodiranja. U režimu Live terminal takođe isključuje ponavljanje i zamenjuje simulirane panele hardvera i dnevnika podacima o zahtevima i alokacijama.

## Tumačenje demonstracije

Oba klijenta nezavisno reprodukuju isti deterministički trag na 5 Hz. Zahtev ponovo koristi 159.744 tokena i dodaje 4.096 tokom šest sekundi. Prvi izlazni token završava prefill. Pri dekodiranju prenos traje 16 taktova, zatim se četiri takta prikazuje završetak. Reprodukcija je namerno usporena radi preglednosti. Tek završen prenos menja raspored i istiskuje jedan stari unos. Ukupno 576 ćelija predstavlja uzorak i ne odražava geometriju modela. Stopa pogodaka i opterećenja su sintetički i nezavisni od izabranih ruta. Zauzeće SSD obuhvata datoteku modela i druge datoteke. Nemojte ga dodavati rezidentnoj memoriji kao dodatnu kopiju.

Pokrenite `node --test tools/live/source.test.mjs` za lokalnu proveru protokola i iscrtavanja. Pokrenite `node --test tools/live/live.test.mjs` za proveru promene faze, prenosa i rasporeda prikaza. Za ručnu proveru ponovite demonstraciju u oba klijenta, pauzirajte usred kopiranja, pregledajte ćeliju, nastavite i proverite odredište. Tokom pauze promenite veličinu terminala i pregledača. Ove provere ne potvrđuju brzinu ni ispravnost zaključivanja.
