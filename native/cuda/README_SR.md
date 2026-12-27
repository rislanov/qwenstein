# CUDA pozadina i testni projektor

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

U ovom direktorijumu se gradi `qwenstein_backend.dll` za SM 8.9. Pratite [vodič za Windows](../../docs/development_SR.md) da biste izgradili mehanizam za inferenciju i pokrenuli Level 0.

Test `mmvq_matches_ggml_cuda` na [nivou 2](../../tests/stand/README_SR.md) poredi rezultate biblioteke sa rezultatima zasebnog referentnog projektora `qwenstein_cuda.dll`. Datoteka `qwenstein_cuda.dll` je deo kompleta za testiranje na referentnom računaru. Server možete da izgradite i pokrenete bez nje.
