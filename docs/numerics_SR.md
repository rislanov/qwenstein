# Numeričke provere

[English](numerics.md) · [Русский](numerics_RU.md) · [Srpski](numerics_SR.md)

Zahtevajte tačno poklapanje ID-jeva tokena, raspakovanih celih brojeva, kopija bez gubitaka i determinističke obnove pri istom redosledu izvršavanja. Odbacite NaN i beskonačne rezultate. Uz poređenja sa pokretnim zarezom sačuvajte referencu, preciznost, ulaz i redosled redukcije. Pragovi važe samo za navedene testove.

- [GDN](../src/engine/tests/c3_tests.rs) · `cosine >= 0.9999`, `rel_chunk <= 1.5 * rel_scalar + 1e-6`, `state_rel <= 1e-3`, `next_cosine >= 0.9999`, `next_rel <= 1e-3`, `ring_exact == cursor_exact == 1`.
- [QSA](../src/engine/tests/c4_tests.rs) dopušta razliku samo blizu praga izbora. Razmak između mesta 512 i 513 i odstupanje svake izmenjene grupe od ocene na mestu 512 moraju biti manji od `1e-4 * abs(sorted[511])`.
- [MoE](../src/engine/tests/c5_tests.rs) zahteva jedinstvene eksperte. Za iste skupove uporedite težine prema ID-ju. Razlika skupova zahteva `0 <= boundary_gap < 1e-4`. Za [jedan promašaj](../src/engine/tests/c6_tests.rs) važi `relL2 <= 1e-4`.

Za završnu proveru kvaliteta prijavite KL(referenca‖kandidat) nad celim rečnikom, rep raspodele, slaganje top-1 po razlici vodećih referentnih ocena i greške alata. Pri odstupanju sačuvajte [referentne heševe](../tests/regression/reference.json). Pronađite prvu različitu poziciju pre razmatranja promene reference.
