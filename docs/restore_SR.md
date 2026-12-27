# Obnavljanje referentnih ulaza

[English](restore.md) · [Русский](restore_RU.md) · [Srpski](restore_SR.md)

[Level 0](../tests/README_SR.md) se pokreće bez obnavljanja ulaza. Za server i [ugrađenu proveru na 4K](../bench/README_SR.md) [pripremite dve GGUF datoteke](model_SR.md).

## CPU reference u Git repozitorijumu

Čist klon pod nazivom `qwenstein` sadrži [20 QKL2 datoteka](../tests/quality/kld/ref_cpu) ukupne veličine 67 415 280 bajtova. Stavite obe [GGUF datoteke](model_SR.md) u `..\qwenstein-artifacts\252c8a4e` i pokrenite komandu iz korena repozitorijuma uz Python 3.12. Za ove reference nisu potrebni kompajler ni llama.cpp.

```powershell
python -I -B scripts/restore.py --kld --offline
```

Skripta kopira reference koje nedostaju u `..\qwenstein-artifacts\ref_cpu` i proverava veličine i SHA-256 prema [inputs.lock.json](../inputs.lock.json). Zaustavlja se ako se podaci razlikuju i ne prepisuje postojeće datoteke. Komanda `python -I -B scripts/restore.py --regression` koristi tri reference iz istog skupa za Quick KLD i priprema G9 i tokenizator. Zavisnosti tokenizatora mogu zahtevati mrežu.

Ako imate lokalnu kopiju, navedite direktorijum koji sadrži `ref_cpu` pomoću `--cache $Cache`. Skripta prvo proverava taj direktorijum, a zatim datoteke u klonu.

Samo ako reference nedostaju u svim izvorima, skripta gradi `qw_ref_capture` uz [fiksiranu verziju llama.cpp](development_SR.md) preko `LLAMA_SRC` ili `--llama-source`. Drugi CPU ili kompajler može dati drugačije bajtove. Generisane datoteke moraju imati iste heševe.

[Obnova korpusa](../tests/quality/kld/README_SR.md) · [Poređenje verzija](development_SR.md)
