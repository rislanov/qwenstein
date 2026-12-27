# Tok zahteva kroz Qwenstein

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

1. Lokalni [HTTP server](../src/server/server.rs) za jednog korisnika na Windows-u prima zahteve preko povratne adrese. [Kod protokola](../src/protocol) formira ulaz modela iz poruka i alata. Kapacitet obuhvata šablon, kontrolne tokene i odgovor. U toku odgovora razdvojite zaključivanje, argumente alata i vidljiv tekst.
2. [Keš](../src/cache) poredi prefikse tokena. Vratite samo kompatibilno stanje i prosledite preostale ID-jeve u [prefill](../native/cuda/src/prefill.cu). Pri ponavljanju i obnovi uskladite potvrđenu poziciju sa KV, retkim indeksom, rekurentnim stanjem i istorijom PLE.
3. [Generisanje](../src/engine/generation.rs) upravlja [prolazom CUDA](../native/cuda/src/forward.cu). U svakoj od deset grupa posle tri GDN bloka sledi QSA. Blok 1 pri brojanju od nule koristi i PLE. FP32 ruter bira eksperte nezavisno od [rasporeda](../src/engine/adapt.rs). CPU i GPU obrađuju svoje delove, uz zajedničkog eksperta.

Zadržite mapirane težine dok ih izvorni pokazivači koriste. Sačekajte završetak rada CUDA pre ponovne upotrebe slotova ili objave prenetih težina. Pri grešci vratite usklađenu kontrolnu tačku ili ponovite obradu proverenih ID-jeva. Ne potvrđujte nepotpun prefiks.
