# Kako Qwenstein obrađuje dug razgovor

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

Agent za programiranje pokreće test i šalje nekoliko redova rezultata zajedno sa celom istorijom razgovora. Dva pitanja su važna za vreme odziva. Koliki deo razgovora server mora ponovo da obradi? Koliko podataka treba preneti između CPU-a i GPU-a za svaki novi token?

Qwenstein opslužuje jednog lokalnog agenta na Windowsu x64. Zahtevi se obrađuju redom, pa radno stanje sesije može ostati na GPU-u između dva koraka razgovora. Ciljna konfiguracija je Qwen4-35B-A3B sa prozorom od 256K na grafičkoj kartici sa 12 GB memorije i procesoru sa AVX2. Ovaj vodič opisuje trenutni izvorni kod. Ostale memorijske konfiguracije i eksperimentalni režimi opisani su u [uputstvu za pokretanje](running_SR.md).

**Za ponovnu upotrebu prefiksa tokeni i stanje modela moraju se podudarati na istoj granici.** U [sintetičkom testu na 256K](../README_SR.md) server je ponovo iskoristio 261 743 tokena i obradio 52 nova. Kontrolna tačka čuva stanje na određenoj poziciji u nizu tokena. Posle obnove server obrađuje sve posle te pozicije, čak i deo teksta koji se još podudara. Zbog izmene na početku razgovora ponekad mora da ponovi gotovo celu obradu.

[Memorija](#šta-staje-u-memoriju) · [Tok zahteva](#od-rezultata-alata-do-sledećeg-odgovora) · [CPU i GPU](#zašto-se-obrada-upita-razlikuje-od-generisanja) · [Raspored](#kako-se-raspored-eksperata-prilagođava) · [Oporavak](#šta-ostaje-posle-prekida)

## Šta staje u memoriju

Jedan slot u video-memoriji sadrži težine jednog eksperta u jednom sloju. Za smeštaj svih eksperata koje ruter može da izabere trebalo bi 19 216 MiB na GPU-u. Za jedan token u svakom sloju potrebno je samo nekoliko eksperata. Qwenstein čuva izvorne kvantovane težine u radnoj memoriji računara, a preostalu video-memoriju koristi za odabrane eksperte.

```mermaid
flowchart TB
    files["Dve GGUF datoteke"] --> host
    subgraph ram["Radna memorija · RAM"]
        host["Mapirane težine i niz eksperata"]
        points["Kontrolne tačke upita"]
    end
    subgraph gpu["Video-memorija · VRAM"]
        weights["Težine gustih slojeva i slotovi za eksperte"]
        state["Stanje i kontrolna tačka na GPU-u"]
    end
    host -->|učitavanje težina| weights
    points <-->|čuvanje i obnova| state
    disk["Keš na disku"] <--> points
```

Pri pokretanju [CUDA kod za dodelu memorije](../native/cuda/src/ctx.cu) uzima u obzir težine gustih slojeva, istoriju, radne bafere, kontrolne tačke i rezervu. Pomoću [profila rasporeda](../src/model/placement.rs) bira eksperte koji staju u preostali prostor. Veći prozor može ostaviti manje slotova. Ako nijedan podržani plan ne staje u memoriju, pokretanje se prekida. [Mapirane datoteke](../src/model/gguf.rs) i [niz eksperata u RAM-u](../src/engine/arena.rs) moraju ostati dostupni dok ih nativni kod koristi preko pokazivača.

### Šta se menja sa svakim tokenom

[Prolaz kroz model](../native/cuda/src/forward.cu) obuhvata deset grupa od po četiri sloja. Posle tri rekurentna sloja u svakoj grupi sledi sloj retke pažnje. Svaki sloj koristi i mešavinu eksperata.

| Komponenta | Obrada jednog tokena | Šta treba sačuvati za nastavak |
|---|---|---|
| [GDN](../native/cuda/src/gdn.cu) · rekurentno ažuriranje sa kontrolom protoka | Objedinjuje novi ulaz i podatke o ranijim tokenima u stanju fiksne veličine. | Aktivne matrice, kružni bafer konvolucije i kursor. Vraćanje brojača tokena unazad ne poništava izmene matrica. |
| [QSA](../native/cuda/src/qsa_attn.cu) · retka pažnja | Indeks bira do 512 grupa od po četiri pozicije. Pažnja obuhvata i poslednju nepotpunu grupu. | Ključeve i vrednosti (KV), indeks i njegov nedovršeni deo. Izbor ograničava broj pročitanih redova, dok sačuvana istorija raste sa prozorom. |
| [PLE](../src/model/ple_hash.rs) · dodatni vektorski zapis za sloj | U drugom sloju (indeks 1) tekući identifikator tokena i do dva prethodna određuju redove tabele za [lokalni kontekst](../native/cuda/src/k_embed.cu). | Prethodne identifikatore i kratku istoriju konvolucije. |
| [MoE](../native/cuda/src/moe_route.cu) · mešavina eksperata | Ruter u preciznosti FP32 bira 8 od 256 eksperata i računa njihove koeficijente. Rezultatu doprinosi i zajednički ekspert. | Za prilagodljiv raspored potrebni su brojači potražnje, ocene i zapisi o izvršenim zamenama i zamenama na čekanju. |

Pri prozoru od 256K (262 144 pozicije) samo KV zauzima **2 720 MiB** (`262144 × 10880` bajtova). Indeks, rekurentno stanje i radni baferi zahtevaju dodatni prostor. Računica je u [opisu tenzora](kernels_SR.md). I uz retku pažnju treba obezbediti memoriju za istoriju celog prozora.

## Od rezultata alata do sledećeg odgovora

[Server pisan u Rustu](../src/server/server.rs) prima lokalne HTTP zahteve. [Kod protokola](../src/protocol) pretvara poruke i definicije alata u niz tokena. Šablon, kontrolni tokeni i odgovor ulaze u ukupan kapacitet. Dok se odgovor šalje u delovima, parser razdvaja rezonovanje, argumente alata i vidljivi tekst.

```mermaid
flowchart TB
    request["Poruke i alati"] --> ids["Šablon i tokenizacija"]
    ids --> match{"Odgovara li kontrolna tačka?"}
    match -->|Da| restore["Obnovi prefiks"]
    match -->|Ne| reset["Počni od nule"]
    restore -->|Sačuvano predviđanje| decode
    restore -->|Novi tokeni| prefill["Obradi preostale tokene"]
    reset --> prefill
    prefill --> decode["Generiši i šalji odgovor"]
    decode -->|Greška u računanju| recover["Obnovi stanje ili ponovi računanje ako je moguće"]
    decode -->|Uspeh| commit["Sačuvaj korak ako je keš uključen"]
    decode -->|Prekid| rollback["Vrati stanje i zadrži tačku za ponavljanje ako je moguće"]
```

Uobičajeno `begin` proverava [prefikse u kešu](../src/cache) prema stvarnim identifikatorima tokena, uz granice šablona i pravila sesije. Aktivno stanje GPU-a, zapisi u RAM-u i kompatibilni zapisi na disku mogu dati različite početne pozicije. Kontrolna tačka tekućeg razgovora može se osloniti na redove KV-a i indeksa koji su još na GPU-u. Za povratak na drugi razgovor nekad treba kopirati istoriju nazad. [Keš na disku](running_SR.md) proverava kompatibilnost sa konkretnom izgradnjom programa, modelom i planom memorije. Iz sačuvanih identifikatora može se otkriti tekst upita.

[Sesija u Rustu](../src/engine/engine.rs) upravlja životnim vekom nativnog konteksta. [Kod za generisanje](../src/engine/generation.rs) poziva CUDA funkcije preko [C interfejsa](../src/engine/ffi.rs) da obradi ostatak upita i dobije prvo predviđanje. [API za razgovor](../src/server/chat_wire.rs) podržava samo pohlepno generisanje. Svaki [korak dekodiranja](../src/server/chat_http.rs) bira token sa najvišom ocenom i vraća ga na ulaz dok se ne ispuni uslov zaustavljanja ili ne dostigne ograničenje odgovora. Pri tačnom ponavljanju prekinutog zahteva može se odmah iskoristiti sačuvano predviđanje.

## Zašto se obrada upita razlikuje od generisanja

**Prefill** obrađuje već poznate identifikatore. U dugom segmentu isti ekspert može biti potreban za mnogo tokena. [Planer grupne obrade](../native/cuda/src/moe_sort.cu) grupiše redove po ekspertu. Ako su težine u video-memoriji, računa GPU. Ako nisu, u podrazumevanom režimu grupne obrade CPU dobija do 16 redova **po ekspertu u tom segmentu**. Iznad tog praga težine se prenose na GPU i trošak prenosa deli se na više redova. [Kratki nastavci](../src/engine/generation.rs) sa manje od 64 tokena preskaču grupnu obradu.

Grupna obrada može [privremeno zauzeti deo prostora za eksperte](../native/cuda/src/weights.cu). Privremena tabela slotova isključuje potisnute težine. Pre nastavka generisanja mehanizam vraća pogođene težine i izvornu tabelu. Zato dug nastavak može zahtevati prenos težina čak i kad je prefiks u kešu. U primeru sa 52 tokena koristi se obrada kratkog nastavka.

**Decode** koristi prethodno predviđanje da generiše sledeći token. Za jedan red teško je opravdati cenu prenosa težina. GPU obrađuje eksperte u video-memoriji. Kada izabrani ekspert nije tamo, obično ga obrađuje CPU. Izuzetak za potisnute težine opisan je u nastavku. GPU šalje sažet zadatak preko zajedničke mapirane memorije. Dijagram pokazuje koje operacije mogu da se preklapaju. Razmaci između strelica ne predstavljaju trajanje.

```mermaid
sequenceDiagram
    participant G as GPU
    participant J as Zajednički zadatak
    participant C as Niti CPU-a
    G->>J: ID eksperata, koeficijenti i ulaz
    G->>J: Signal sa brojem zadatka
    par Na GPU-u
        G->>G: Eksperti GPU-a
    and Na CPU-u
        C->>J: Čitanje zadatka
        C->>C: Eksperti CPU-a
        C->>J: Rezultat i signal završetka
    end
    J-->>G: Isti broj zadatka
    G->>G: Sabiranje
```

[CUDA kod](../native/cuda/src/doorbell.cu) obezbeđuje da podaci budu vidljivi pre objave broja zadatka. [AVX2 niti](../src/cpu/cpu_pool.rs) po završetku vraćaju isti broj. Pre [sabiranja](../native/cuda/src/moe_shared.cu) GPU čeka samo onaj deo posla CPU-a koji se nije preklopio sa njegovim radom. Prekoračenje vremena čekanja smatra se greškom. Zakasneli zadatak mora da se završi pre ponovne upotrebe bafera.

## Kako se raspored eksperata prilagođava

Ruter bira **koji su eksperti potrebni modelu**. Pravila rasporeda određuju **čije težine zauzimaju video-memoriju**. Planer određuje **gde se računa** svaki doprinos. Ove odluke mogu se razlikovati i za istog eksperta.

```mermaid
flowchart TB
    counts["Potražnja za četiri generisana tokena"] --> rank["Ažuriraj ocene potražnje"]
    rank --> test{"Postoji li zamena?"}
    test -->|Ne| keep["Zadrži postojeće slotove"]
    test -->|Da| copy["Kopiraj u rezervne slotove"]
    copy --> wait["Sačekaj kopiranje na granici"]
    wait --> publish["Aktiviraj novu tabelu slotova"]
```

Sa priloženim profilom server automatski pokušava da uključi prilagodljiv raspored fitted A2 za prozore od 4K do 256K i eksperimentalni prozor od 512K. Opcija [`--adapt 0`](running_SR.md) uključuje statički raspored.

[Krug A2](../src/engine/adapt.rs) obuhvata četiri generisana tokena. U svakom krugu smanjuje se uticaj ranijih podataka. Za zamenu tokom generisanja mora postojati potražnja za kandidatom u dva uzastopna kruga. Razlika u ocenama mora biti veća od 0,5 u korist kandidata. U svakom krugu planira se do osam zamena u celom modelu, prema broju odgovarajućih rezervnih slotova. Stara tabela ostaje dostupna tokom kopiranja. [CUDA događaji](../native/cuda/src/weights.cu) određuju redosled aktiviranja i štite slotove od preranog upisa.

Premeštanje eksperta ne treba da menja odgovor. Zbir brojeva sa pokretnim zarezom zavisi od redosleda sabiranja, a CPU i GPU kerneli mogu različito da zaokružuju. Zato režim [fitted A2](../src/engine/generation.rs) odvojeno čuva dve stvari.

- **Referentni plan** se određuje pri pokretanju, kada se profil prilagođava raspoloživoj video-memoriji, pre izdvajanja rezervnih slotova. On svakog eksperta dodeljuje zbiru CPU-a ili zbiru GPU-a i ne menja se tokom sesije.
- **Trenutni slotovi** pokazuju čije su težine sada u video-memoriji. Zamene menjaju samo njih. U ovom režimu zavise samo od podataka iz generisanja.

Razmotrimo [korak dekodiranja jednog tokena](../native/cuda/src/moe.cuh) (`k == 1`). Pretpostavimo da su težine eksperta iz zbira CPU-a premeštene u video-memoriju. GPU obavlja računanje za tog eksperta [kernelom koji prati aritmetiku CPU-a](../native/cuda/src/moe_hits.cu), a rezultat i dalje ulazi u zbir CPU-a. Moguć je i obrnut slučaj, kada ekspert iz zbira GPU-a izgubi slot. GPU tada čita njegove težine preko mapirane memorije računara. [Kod za sabiranje](../native/cuda/src/moe_shared.cu) uvek sabira dva zbira istim redosledom. To važi za zamene unutar sesije. Drugačiji početni plan i dalje može da promeni odgovor.

U [eksperimentu sa ograničenjem zamena](experiments/README_SR.md) u jednom paru merenja bilo je manje promašaja, a generisanje je bilo sporije. Sam broj promašaja nije dovoljan za zaključak o ubrzanju.

<a id="ponavljanje-otkazanog-zahteva"></a>

## Šta ostaje posle prekida

Slanje tokena klijentu i potvrda razgovora odvojeni su događaji. Kada je keš uključen, `finish` čuva završen korak. Pri prekidu veze klijent već može videti tekst dok se server vraća na prethodno potvrđeno stanje. Prekinuti odgovor ne ulazi automatski u istoriju. Brzo ponavljanje opisano u nastavku dostupno je u trenutnom izvornom kodu. Nema ga u ZIP izdanjima verzije 0.1.0.

| Događaj | Šta sledeći zahtev može ponovo da koristi |
|---|---|
| Završen korak ili izmenjen upit | Uobičajeno traženje prefiksa. Posle izmene može odgovarati ranija kontrolna tačka na granici segmenta. |
| Prekid posle početka strimovanja ili pri završnom upisu na kojem server proverava vezu | Pri pohlepnom dekodiranju sa uključenim kontrolnim tačkama u RAM-u mogu ostati tačka na kraju upita, prvo predviđanje i postojeće međutačke segmenata. Ako je posle poslednje upotrebljive granice ostalo manje od 1 024 tokena ili su tačke u RAM-u isključene, brzo ponavljanje nije dostupno. |
| Odmah ponovljen isti zahtev | Moraju se podudarati svi identifikatori tokena, granice šablona i vlasnik sesije, uključujući slučaj bez vlasnika. Ako je stanje kompatibilno, generisanje počinje sačuvanim predviđanjem. Posle uspešnog ponavljanja naredna izmena može da koristi sačuvane međutačke. |
| Drugi zahtev, nekompatibilan režim ili izbacivanje iz keša | Tačke za ponavljanje ulaze u ograničenje RAM-a i zavise od istorije KV-a i indeksa na GPU-u. Prestaju da važe pre nego što drugi zahtev prepiše tu istoriju. Uobičajeno traženje prefiksa nastavlja se bez sačuvanog predviđanja. |

Ako se prekid prvobitnog zahteva otkrije pre prvog događaja u toku, ne nastaje tačka za ponavljanje. Sledeća pretraga troši sačuvanu tačku čak i ako nema podudaranja. Ako se prekine i tačno ponovljen zahtev, server može pod istim uslovima da sačuva novu tačku.

[Mehanizam ponavljanja](../src/cache/prompt_cache_ram.rs) čuva privremeno stanje odvojeno od potvrđenog koraka. Pri grešci u računanju mehanizam može da [obnovi kontrolnu tačku](../native/cuda/src/checkpoint.cu) ili [ponovi obradu proverenih identifikatora](../src/engine/generation.rs). Pre nastavka rada pozicija, istorija KV-a i indeksa, stanja GDN i PLE i raspored eksperata moraju odgovarati istom prefiksu. Ako obnova ne uspe, nepotpuni prefiks se ne sme potvrditi.

## Gde proveriti izmenu

| Šta se menja | Gde proveriti |
|---|---|
| Format upita ili strimovanje | [Testovi protokola](../src/protocol/tests.rs) i [provere upisa HTTP odgovora](../src/server/chat_http.rs) |
| Rutiranje, preciznost ili raspored | [Poređenja za MoE](../src/engine/tests/c5_tests.rs) i [numeričke tolerancije](numerics_SR.md) |
| Predaja posla CPU-u ili ponovna upotreba memorije | [Testovi zadataka CPU-a](../src/engine/tests/c6_tests.rs) i [provere vraćanja stanja](../src/engine/tests/c7_tests.rs) |
| Podudaranje prefiksa ili otkazivanje | [Testovi ponavljanja i grešaka](../src/engine/tests/cancel_replay.rs) i [provere keša na disku](../src/cache/prompt_cache_disk_tests.rs) |

[Izbor testova](../tests/README_SR.md) opisuje zahteve za hardver. Poređenja performansi se nalaze u [uputstvu za merenja](../bench/README_SR.md).
