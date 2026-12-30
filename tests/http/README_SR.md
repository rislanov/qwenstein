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

OpenCode 2.7.0 koristi `read.path`, a verzija 1.x koristi `read.filePath`. Sa sintetičkim SSE provajderom klijent je zadržao redosled ključeva i promenio drugi limit sa 3.0 na 3. Zasebna [HTTP merenja](tool-order.csv) koristila su Qwenstein `88dca06477cb1ab5f0ad5b0e7fb732953a79a4a4`, fiksirane GGUF datoteke, jednu RTX 4070 Ti, podrazumevani raspored i pohlepno dekodiranje bez rezonovanja i keša na disku. Za svaku varijantu pokrenut je novi server. Obični i strimovani zahtevi na 4K koristili su jedan ili dva paralelna poziva sa decimalnim limitom i celobrojnim pomakom. Prvi strimovani zahtev mogao je koristiti zajednički prefiks. Svaki red predstavlja jedno merenje. Prazna polja označavaju nedostupne ili neprimenljive podatke. Razlike u odnosu na neizmenjeni prikaz sledećeg zahteva broje se od nule.

Na 4K originalni zapis i promene razmaka zahtevali su 15 ili 24 nova tokena. Obrnuti redosled argumenata poslednjeg poziva zahtevao je 55 ili 113, a kraći decimalni zapis 53 ili 111. Za jedan poziv prva razlika bila je na poziciji 3305 (9226 → 3075) odnosno 3309 (13 → 198). Ceo ulaz nije ponovo obrađen. Na 128K rezultati za jedan poziv su 15, 55 i 53. Na 256K model je već dao ceo broj. Obrnuti redosled zahtevao je 53 umesto 15. Pojedinačna merenja ne dokazuju ubrzanje.

Četiri nepoznata ID-a dala su HTTP 400. Preostalih 48 nastavaka na 4K vratilo je očekivani kod. Provera prekida otkazuje zaseban tekstualni tok pre nastavka. Rust test obuhvata nedovršen poziv. Duplirani ključevi i broj u tekstu mogu dati isti prikaz. Ponovna upotreba drugog prefiksa na osnovu ID-a ili sortiranog JSON-a mogla bi izgubiti izmene. Server i dalje zahteva podudaranje tokena.

Zasebna dijagnostika obuhvatila je 11 kombinacija tokena i granica keša na 4K, tri na 128K i dve na 256K. Nakon obrade prefiksa sačuvana je kontrolna tačka i obrađen sufiks, a zatim je posle vraćanja ponovljen isti redosled. Četiri naredna puna vektora logita, KV istorija, rekurentno stanje, brojači rutiranja, dnevnik adaptacije i obnovljena polja kursora poklopili su se bit po bit. Promenili su se interni brojači poslova, prefill obrade i trenutnih promašaja. Provera je ograničena na kontrolne tačke i isti redosled računanja. Ne obuhvata svaku HTTP sesiju. Privatna dijagnostika nije deo komandi za rad van mreže.

Polje `new` u CSV datoteci broji sve ulazne tokene izvan keša. Potpuno ponavljanje sa praznim kešom ostaje neprovereno za pojedinačne HTTP slučajeve.
