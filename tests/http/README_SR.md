# Provera HTTP-a

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Lokalni testovi proveravaju HTTP format, tok odgovora, otkazivanje, oporavak i odgovore na greške. Za GPU koristite izolovanu verziju i proverene datoteke modela. Postavite `$BuildHash` na SHA-256 datoteke build.json.

~~~powershell
python -B -m unittest discover -s tests/http
python -I -B tests/http/http_suite.py ..\http --inputs-root .. --build-manifest ..\build-test\build.json --build-sha256 $BuildHash --source-sha (git rev-parse HEAD) --seconds 900
~~~

Za unapred utvrđen zahtev reserve_vials navedite zajedno `--tool-request FILE --tool-sha256 HASH`. Bez njega taj slučaj dobija oznaku `not_run`. Ubrizgavanje grešaka zahteva spoljni alat.

## Redosled argumenata alata

Za [proveru prikaza](../../src/protocol/tests/tool_order.rs) sa sintetičkim podacima koristite Rust. Za [kontrolne primere klijenta](../../bench/compare/test_tool_order.py) potrebni su Python 3.12 i Node.js 20+.

~~~sh
cargo test --locked --lib synthetic_tool_arguments -- --nocapture
python -I -B -m unittest discover -s bench/compare -p test_tool_order.py
~~~

Rust test poredi običan i strimovani odgovor, zatim menja samo poslednji poziv u odgovoru sa jednim ili dva poziva. Ispisuje dužinu zajedničkog prefiksa generisane istorije i sledećeg upita, indeks prve razlike počev od nule ili `null`. Lokalni tokenizator radi sa bajtovima. Za tokene modela postavite `QWENSTEIN_MODEL_DIR` na direktorijum sa proverenim delovima GGUF modela i pokrenite `cargo test --locked --lib pinned_tool_arguments -- --ignored --nocapture`. Isti tokeni mogu prikriti promenjen tip JSON vrednosti ili ponovljen ključ.

Za proveru pravog klijenta pokrenite `python -I -B bench/compare/tool_order.py --opencode PATH_TO_EXECUTABLE --v1` sa OpenCode 1.x. Za konfiguraciju OpenCode 2 izostavite `--v1`. Lokalni SSE server šalje jedan ili dva sintetička poziva `read`, sa novom oznakom u svakoj datoteci. Skripta poredi argumente u sledećem zahtevu sa poslatim argumentima, ispisuje heš izvršne datoteke i briše privremeni projekat i zapise. Neuspešna provera ne daje zaključak o redosledu. Za drugi poziv `number_normalized` znači da je `3.0` postalo `3` uz isti redosled ključeva.

Obe provere ostavljaju otvoreno pitanje ponovne upotrebe keša. Na testnoj mašini za svaki primer uporedite granicu sačuvanog konteksta, broj keširanih i ponovo obrađenih tokena, vreme do prvog tokena, ukupno kašnjenje, logite i potvrđeno stanje sa ponavljanjem od početka.

### Zapažanja na referentnom računaru

OpenCode 2.7.0 (SHA-256 `c5b30f63511b44e04f3d1c4a5474ee03133e2549047032f932d9e7cb4f121522`) koristi `read.path`, a verzija 1.x koristi `read.filePath`. Sa sintetičkim SSE provajderom klijent je zadržao redosled ključeva i promenio drugi limit sa 3.0 na 3. Zasebna [HTTP merenja](tool-order.csv) koristila su Qwenstein `6a952a3b3044a395194240a3e886b664844dac9a`, fiksirane GGUF datoteke, jednu RTX 4070 Ti, podrazumevani raspored i pohlepno dekodiranje bez rezonovanja i keša na disku. Za svaku varijantu pokrenut je novi server. Obični i strimovani zahtevi na 4K koristili su jedan ili dva paralelna poziva sa decimalnim limitom i celobrojnim pomakom. Prvi strimovani zahtev mogao je koristiti zajednički prefiks. Svaki red predstavlja jedno merenje. Prazna polja označavaju nedostupne ili neprimenljive podatke. Razlike u odnosu na neizmenjeni prikaz sledećeg zahteva broje se od nule.

Za HTTP pratite redosled CSV po varijanti (JSON sa jednim i dva poziva, pa SSE sa jednim i dva ako postoje). Pošaljite prve dve poruke iz base i tools, pa dodajte stvarni odgovor asistenta i rezultat ORCHID za svaki poziv. Primenite navedene argumente ili obrnite pozive za `swap`. Ograničenja su 200 pa 16 tokena, sa usage za SSE i novim ključem X-Qwenstein-Session po redu. Za `other` promenite ključ pre nastavka. Za `unknown` zamenite ID poslednjeg rezultata nepoznatim. Pre nastavka sa istim ključem, `stale` šalje samo korisničku poruku „Say OK.” (četiri tokena), a `interrupt` prekida tok sa jedinom porukom „Repeat blue 200 times separated by spaces.” (64 tokena) posle prvog dela teksta i čeka 300 ms.

Na 4K originalni zapis i promene razmaka zahtevali su 15 ili 24 tokena van keša. Obrnuti redosled argumenata poslednjeg poziva zahtevao je 55 ili 113, a kraći decimalni zapis 53 ili 111. Za jedan poziv prva razlika bila je na poziciji 3305 (9226 → 3075) odnosno 3309 (13 → 198). Ceo ulaz nije ponovo obrađen. Na 128K rezultati za jedan poziv su 15, 55 i 53. Na 256K model je već dao ceo broj. Obrnuti redosled zahtevao je 53 umesto 15. Pojedinačna merenja ne dokazuju ubrzanje.

Četiri nepoznata ID-a dala su HTTP 400. Preostalih 48 nastavaka na 4K vratilo je očekivani kod. Provera prekida otkazuje zaseban tekstualni tok pre nastavka. Rust test obuhvata nedovršen poziv. Duplirani ključevi i broj u tekstu mogu dati isti prikaz. Ponovna upotreba drugog prefiksa na osnovu ID-a ili sortiranog JSON-a mogla bi izgubiti izmene. Server i dalje zahteva podudaranje tokena.

[Ulazi](tool-replay.json) sadrže izvorne pozive i vraćene argumente. Sistemskom tekstu dodajte `capacity - 1024` ponavljanja niza ` x`. U CSV datoteci `saved` označava sačuvanu dužinu istorije, a `common` tačan zajednički prefiks sa sledećim zahtevom. Prva razlika je prazna za potpuno poklapanje. Od tokena van keša, `replayed = common - cached` su već bili u istom prefiksu. Preostali `novel = prompt - common` počinju izmenom ili novim zahtevom. Obrnuti redosled sa jednim pozivom na 4K ponavlja 11 tokena i obrađuje 44 iza zajedničkog prefiksa. Na 256K TTFT je porastao sa 0,173 na 0,527 s. Obični odgovori nemaju zasebno vreme do prvog vidljivog tokena.

Pokrenite test ispod iz korena repozitorijuma uz Windows testnu verziju, propisane QWEN_SHARD1 i QWEN_SHARD2 i slobodan GPU. Polje witness povezuje CSV sa [rezultatima](tool-state.json). Test `cbee87a` pravi tri nove sesije za svaku istoriju i granicu (11 na 4K, tri na 128K i dve na 256K). Proverava pohlepno generisanje istorije i vraćanje aktivne tačke ili tačke iz RAM-a. Nezavisna kontrola računa iste tokene od nule sa istom podelom prefill i decode bez vraćanja stanja. Poredi prvo predviđanje i četiri koraka sa istim ulazima, uključujući dijagnostički korak iza odgovora. Sva četiri puna vektora logita i ID stručnjaka poklopila su se bit po bit. Posle upita i posle četiri koraka poklopili su se potvrđeni tokeni, KV, rekurentno stanje, obnovljeni kursori, brojači rutiranja, dnevnik i politika adaptacije. Izuzeti su radni brojači i privremena polja kursora. Promene sesija i prekid se proveravaju odvojeno preko HTTP-a.

Treća sesija obrađuje ceo zahtev od nule u uobičajenim hladnim paketima. Raniji odgovor asistenta sada ulazi u prefill. Stanje se razlikuje već posle upita, a rute tokom dekodiranja se razlikuju iako je top‑1 uvek isti. Trojke `cold_rows` sadrže KL nad celim rečnikom (kontrola ‖ hladni prolaz) u natima, razliku dva vodeća logita kontrole i poklapanje top‑1. Za 64 reda srednji KL je 0,001322, a maksimum 0,02851. Ova merenja ne uvode novu toleranciju. Kontrola sa istim redosledom računanja odvaja efekat obrade u paketima bez izmene prikaza ili keša.

~~~powershell
& "$Build/bin/qwenstein-tests.exe" --ignored --nocapture --test-threads=1 tool_cache_replay
~~~
