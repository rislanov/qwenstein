# Regresiona provera Qwenstein u klijentu OpenCode

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

[Dijagnostika Quick](../quick.py) koristi modul za pokretanje lokalnog servera. Ovde su i provere ponavljanja zahteva, trajanja, rasporeda i poziva alata. Prethodni snimci, registracije verzija i postupak bodovanja čuvaju se odvojeno.

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Zadatak za OpenCode u repozitorijumu

Agent je trebalo da ispravi dodelu memorijskih stranica u datoteci `solution.py` na osnovu pravila iz različitih delova duge istorije projekta. Trebalo je da reprodukuje grešku, izmeni samo tu datoteku i ponovi proveru. Pri 128K OpenCode je blokirao neočekivanu komandu pre ocenjivanja. Pri 256K predloženo rešenje nije prošlo skrivene testove. U [rezultatima merenja](../README_SR.md) vreme ponavljanja snimljenih sesija mereno je zasebno.

Gornji testovi bez mreže koriste probni klijent. Za pokretanje [scenarija](live.py) sa klijentom OpenCode prosledite putanju do izvršne datoteke kao `opencode=...` funkcijama `preflight` i `run`. Ako putanja nije navedena ili ne vodi do datoteke, obe funkcije vraćaju `UNSUPPORTED`. Funkcija `preflight` proverava klijent uz simulaciju provajdera. Samo `run` prosleđuje zahteve lokalnom serveru.
