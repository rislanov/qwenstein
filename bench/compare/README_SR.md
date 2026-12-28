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

Objavite samo tri proverene datoteke izveštaja. Zadržite `private/`, konfiguraciju i rezultate otkazivanja na računaru. Uračunajte svaki pokušaj, uključujući pokretanje i gašenje servera, proveru i neuspehe. Bez rešenja vreme po ispravci nije definisano. Nepotpune serije nemaju zbirne stope. Greške alata obuhvataju neuspešne provere koje je prijavio klijent. Kašnjenje posle alata meri se od prijema zahteva do prvog teksta ili poziva alata. Nedostupni brojači imaju oznaku `n/a`. Za ponovo obrađene tokene potreban je izričit `usage.prompt_tokens_details.replayed_tokens`. Bez broja generisanih tokena nema potvrde uspeha. Vreme ponavljanja HTTP zahteva vodite posebno.

Za zasebnu [dijagnostiku otkazivanja](https://github.com/rislanov/qwenstein/issues/12) na pokrenutom serveru komanda prekida tok nakon prvog vidljivog teksta i ponavlja isti zahtev. U `retry.json` i dnevnicima servera proverite otkazivanje i vraćanje stanja. Ponovite sa 262144 u novom direktorijumu. Ovo je samo provera prenosa.

~~~sh
python -I -B bench/compare/patches.py cancel ../retry --port 8080 --capacity 131072
~~~

## Provere bez mreže

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Zadatak za OpenCode u repozitorijumu

Agent je trebalo da ispravi dodelu memorijskih stranica u datoteci `solution.py` na osnovu pravila iz različitih delova duge istorije projekta. Trebalo je da reprodukuje grešku, izmeni samo tu datoteku i ponovi proveru. Pri 128K OpenCode je blokirao neočekivanu komandu pre ocenjivanja. Pri 256K predloženo rešenje nije prošlo skrivene testove. U [rezultatima merenja](../README_SR.md) vreme ponavljanja snimljenih sesija mereno je zasebno.

Gornji testovi bez mreže koriste probni klijent. Za pokretanje [scenarija](live.py) sa klijentom OpenCode prosledite putanju do izvršne datoteke kao `opencode=...` funkcijama `preflight` i `run`. Ako putanja nije navedena ili ne vodi do datoteke, obe funkcije vraćaju `UNSUPPORTED`. Funkcija `preflight` proverava klijent uz simulaciju provajdera. Samo `run` prosleđuje zahteve lokalnom serveru.
