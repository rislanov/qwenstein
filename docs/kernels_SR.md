# Raspored tenzora i stanja

[English](kernels.md) · [Русский](kernels_RU.md) · [Srpski](kernels_SR.md)

[Dimenzije GGUF](../src/model/plan.rs) počinju neprekidnom osom. Gate i up imaju oblik `[2048, 512, 256]`, a down `[512, 2048, 256]`. Poslednja osa bira eksperta. Pri raspoređivanju na CPU/GPU očuvajte izvorne blokove.

| Sloj (0–39) | Gate, up | Down |
| --- | --- | --- |
| 0–7 | IQ4_XS | Q5_K |
| 8–31 | Q4_K | Q5_K |
| 32–39 | Q5_K | Q6_K |

- [QSA](../native/cuda/src/qsa.cuh) koristi 16 glava upita i 2 KV glave širine 256. Svaka Q8_0 glava sadrži osam blokova od 34 bajta. Za K i V u deset slojeva treba `2 × 10 × 2 × 8 × 34 = 10880` bajtova po tokenu bez indeksa. FP16 indeks grupiše po četiri tokena. Do 512 grupa uz ostatak do tri tokena staje u 2051 red.
- [GDN](../native/cuda/src/gdn.cuh) čuva rekurentne matrice FP32 `[30, 32, 128, 128]` i kružni bafer konvolucije `[30, 3, 8192]`. Na granicama segmenata sačuvajte aktivnu banku, bafer i kursor.
- [Embedding](../src/model/plan.rs) · Q5_K `[2048, 248320]` · PLE IQ4_NL `[128, 160003584]` · output Q8_0 `[2048, 248320]`.
