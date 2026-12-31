# Tok zahteva kroz Qwenstein

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

1. Lokalni [HTTP server](../src/server/server.rs) za jednog korisnika na Windows-u prima zahteve preko povratne adrese. [Kod protokola](../src/protocol) formira ulaz modela iz poruka i alata. Kapacitet obuhvata šablon, kontrolne tokene i odgovor. U toku odgovora razdvojite zaključivanje, argumente alata i vidljiv tekst.
2. [Keš](../src/cache) poredi prefikse tokena. Vratite samo kompatibilno stanje i prosledite preostale ID-jeve u [prefill](../native/cuda/src/prefill.cu). Pri ponavljanju i obnovi uskladite potvrđenu poziciju sa KV, retkim indeksom, rekurentnim stanjem i istorijom PLE.
3. [Generisanje](../src/engine/generation.rs) upravlja [prolazom CUDA](../native/cuda/src/forward.cu). U svakoj od deset grupa posle tri GDN bloka sledi QSA. Blok 1 pri brojanju od nule koristi i PLE. FP32 ruter bira eksperte nezavisno od [rasporeda](../src/engine/adapt.rs). CPU i GPU obrađuju svoje delove, uz zajedničkog eksperta.

Zadržite mapirane težine dok ih izvorni pokazivači koriste. Sačekajte završetak rada CUDA pre ponovne upotrebe slotova ili objave prenetih težina. Pri grešci vratite usklađenu kontrolnu tačku ili ponovite obradu proverenih ID-jeva. Ne potvrđujte nepotpun prefiks.

## Ponavljanje otkazanog zahteva

Ako je slanje toka već počelo ili server otkrije prekid veze pri završnom upisu koji proverava, sledeći zahtev može ponovo da koristi ulaz pri pohlepnom dekodiranju. Kada su uključene kontrolne tačke u RAM-u, server može da sačuva tačku na kraju ulaza, prvo predviđanje i postojeće međutačke ako posle poslednje upotrebljive granice ostanu najmanje 1.024 identifikatora tokena. Server se vraća na prethodno potvrđeno stanje. Prekinuti odgovor ne ulazi u istoriju.

Moraju se poklapati svi identifikatori tokena, granice šablona i vlasnik sesije, uključujući slučaj bez vlasnika. Server obrađuje zahteve redom. Tačke zavise od istorije KV i indeksa u memoriji i uklanjaju se pre nego što je drugi zahtev prepiše. Uračunate su u ograničenje RAM-a i mogu biti odbačene kada nema dovoljno memorije. Posle izmene, u nekompatibilnom režimu ili kada tačka nedostaje, važi uobičajena pretraga prefiksa bez sačuvanog predviđanja. Posle uspešnog ponavljanja naredna izmena može da koristi sačuvane međutačke. Za ponavljanje završenog zahteva važe uobičajena pravila.
