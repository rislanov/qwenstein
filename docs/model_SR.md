# Ulazni podaci modela

[English](model.md) · [Русский](model_RU.md) · [Srpski](model_SR.md)

Koristite oba dela modela Qwen4-35B-A3B UD-Q4_K_M iz Unsloth revizije `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`. [Manifest](../inputs.lock.json) navodi imena, veličine, SHA-256 i izvore delova i referentnih podataka. Sam naziv modela ne garantuje kompatibilnost.

## Načini preuzimanja

### Windows verzije iz trenutnog izvornog koda

U raspakovanom ZIP direktorijumu pokrenite sledeću komandu iz Windows komandne linije ili u PowerShell-u 5.1 ili novijem. Objavljeni ZIP 0.1.0 nema ovu komandu.

```powershell
.\qwenstein.exe download-model
```

Podrazumevani direktorijum je `..\qwenstein-artifacts\252c8a4e` u odnosu na radni direktorijum. Za drugu lokaciju umesto toga pokrenite `.\qwenstein.exe download-model --model-dir "D:\Models\Qwen 4"`. Izaberite svoj direktorijum sa pravom upisa. Prvo proverite putanju. Program preuzima datoteke koje nedostaju.

Za HTTPS prenos program koristi sistemski `curl.exe` iz Windowsa. Ponovite istu komandu da nastavite preuzimanje datoteke `.part`. Pre preimenovanja program proverava veličinu i SHA-256 obe datoteke. Ne prepisuje postojeće datoteke. Ako se heš ne poklapa, premestite navedenu datoteku pre novog pokušaja. Ovo važi i za oštećenu datoteku `.part` pune veličine koju nastavak preuzimanja ne može da popravi. Nastavite samo ako je izlazni kod 0. Napredak se prikazuje na stderr. Postavite `$modelDir` na putanju ispisanu na stdout. Ako već imate obe datoteke, preskočite ovaj korak i prosledite ih direktno komandi `serve`.

### PowerShell skripta

Pokrenite [download-model.ps1](../scripts/download-model.ps1) iz raspakovanog ZIP direktorijuma ili korenskog direktorijuma repozitorijuma u PowerShell-u 7.4+. Skripta koristi `curl.exe` i podrazumevano čuva datoteke u `..\qwenstein-artifacts\252c8a4e`. Za drugi direktorijum, uključujući onaj sa već preuzetim datotekama, navedite `-ModelDir`.

```powershell
$modelDir = .\scripts\download-model.ps1 -ModelDir 'D:\Models\Qwen4'
```

Ponovite komandu da nastavite preuzimanje datoteke `.gguf.part`. Pre preimenovanja skripta proverava veličinu i SHA-256 svake datoteke. Postojeće GGUF datoteke proverava bez ponovnog preuzimanja. Ako provera ne uspe, premestite navedenu datoteku u drugi direktorijum i ponovite komandu. Posle uspešne provere koristite `$modelDir` u [komandi za pokretanje servera](../README_SR.md#brzi-početak). Pri ručnom preuzimanju sačuvajte izvorna imena.

Ako već imate obe datoteke, postavite `$modelDir = 'D:\Models\Qwen4'` direktno i preskočite skriptu. Server proverava obe datoteke kada nema odgovarajućeg zapisa u kešu. Skripta ih uvek proverava. U objavljenom ZIP paketu 0.1.0 skripta i server nezavisno proveravaju datoteke. Server može da izračuna heševe obe datoteke bez prikaza napretka.

**Trenutni izvorni kod.** U ZIP paketu napravljenom iz ovog koda server može da koristi rezultat skripte pod istim nalogom na lokalnom NTFS disku. Samostalna skripta, uključujući slučaj kada nedostaje biblioteka za pokretanje, ne upisuje zapis. Posle nadogradnje stari zapisi zahtevaju jednu potpunu proveru. Ograničite pristup kešu na pouzdane korisnike. Ako su datoteke zauzete, zatvorite programe koji ih menjaju i pokušajte ponovo. Ako brisanje starog zapisa ne uspe, ispravite dozvole i ponovite proveru pre pokretanja servera.

[Prvi deo · 23,7 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [Drugi deo · 11,5 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) · [Kontrolne sume SHA-256](../inputs.lock.json)

## Preuzimanje i provera pomoću Pythona

Server, ugrađeni test brzine i test okruženje koriste isti par GGUF datoteka. Komanda za Python 3.12 preuzima samo datoteke koje nedostaju i proverava obe SHA-256 vrednosti. Za proveru bez mreže izostavite `--fetch`. Python alat ne nastavlja prekinuto preuzimanje. Za svaku datoteku dozvoljena su najviše četiri sata.

```powershell
python -I -B bench/quick.py prepare --fetch --model-dir ..\qwenstein-artifacts\252c8a4e
```

Ako već imate model, prosledite njegov direktorijum kroz `--model-dir` i koristite iste putanje za server. Za registrovane testove premestite datoteke u navedeni direktorijum pre [obnavljanja referentnih podataka](restore_SR.md).

[Plan::read](../src/model/plan.rs) proverava imena, tipove i dimenzije tenzora. Sačuvajte izvorni tokenizator, šablon razgovora i [profil rasporeda](../profiles/default.qprof) uz verziju programa. Promena tokenizatora može promeniti podudaranje prefiksa i heš vrednosti ID-jeva čak i za isti prikazani tekst.
