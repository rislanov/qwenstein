# Komponente i podaci trećih strana

[English](THIRD_PARTY.md) · [Русский](THIRD_PARTY_RU.md) · [Srpski](THIRD_PARTY_SR.md)

Qwenstein © 2026 Rustam Islanov · [MIT](LICENSE)

MIT licenca važi za Qwenstein. Za težine modela, spoljne alate i NVIDIA biblioteke u ZIP paketu za Windows važe posebni uslovi. Sačuvajte licence i obaveštenja o autorskim pravima uz paket.

ZIP sadrži `GGML-LICENSE.txt`, `GGML-CUDA-MIT.txt`, `ARM-LICENSE.txt` i direktorijum `licenses/` sa obaveštenjima za Rust, uključujući `COPYRIGHT-library.html`. Relativne veze vode do [izvornog koda](https://github.com/rislanov/qwenstein/tree/v0.1.0).

## Izvorne biblioteke

- [llama.cpp aa16847d7c49c1094d076dc8e1cdd2413b485a98](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/LICENSE) · [GGML MIT](licenses/GGML-MIT.txt) © 2023–2026 The ggml authors. [AVX2](native/ggml/CMakeLists.txt) povezuje neizmenjene biblioteke GGML base i CPU. Sačuvajte obaveštenja za povezani kod, [kvantizaciju](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/arch/x86/quants.c), skalarne proizvode QSA i [komparator rutera](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/ops.cpp).
- [CUDA NOTICE](native/third_party/ggml-cuda/NOTICE) navodi izvorne putanje i SHA-256 neizmenjenih GGML datoteka. Priložite [MIT](native/third_party/ggml-cuda/LICENSE) uz izvorni kod i jezgra MMVQ, MMQ, vektora tokena, PLE, HC i eksperata u `qwenstein_backend.dll`.
- [`row_device.cuh`](native/cuda/staged_experts/row_device.cuh) · CUDA funkcija `hc_pinned_exp` koristi skalarne operacije za aproksimaciju eksponencijalne funkcije iz GGML-a. [GGML SiLU](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/vec.h) koristi [Arm aproksimaciju eksponencijalne funkcije](https://android.googlesource.com/platform/external/arm-optimized-routines/+/89ca9c3629eb6a62c28918db929a6fe80b141825/math/v_expf.c) na `89ca9c36`. Sačuvajte [Arm Limited © 1999–2019 MIT](licenses/ARM-LICENSE.txt) uz GGML.
- ZIP za Windows sadrži `cudart64_13.dll` isključivo za upotrebu u okviru Qwensteina. Za ovu biblioteku važe [uslovi NVIDIA SDK i dodatak za CUDA 13.1](https://docs.nvidia.com/cuda/archive/13.1.0/eula/index.html). Pogledajte `cuda_cudart-LICENSE.txt` u arhivi. Nemojte distribuirati biblioteku zasebno. NVIDIA drajver i NVML dolaze sa sistema korisnika. Za izgradnju su potrebna zaglavlja cuBLAS, a za referentni test FP64 biblioteke iz razvojnog paketa.

## Rust

[Cargo.lock](Cargo.lock) beleži verzije i kontrolne sume. Sačuvajte izlaz `cargo tree --locked --features runtime --target x86_64-pc-windows-msvc -e normal`. Uz binarne datoteke priložite izabranu licencu i autorska prava svakog uključenog paketa. Spisak ispod koristi MIT gde je dostupan.

- [memmap2 0.9.12](https://crates.io/crates/memmap2/0.9.12) · Yevhenii Reizner, Dan Burkert · `LICENSE-MIT`
- [sha2 0.10.9](https://crates.io/crates/sha2/0.10.9) · RustCrypto Developers · `LICENSE-MIT` · `block-buffer`, `cfg-if`, `cpufeatures`, `crypto-common`, `digest`, `generic-array`, `typenum`
- [tiktoken-rs 0.12.1](https://github.com/zurawiki/tiktoken-rs/blob/72a5a800651a1cea1ad609292446ba02c80e3bcd/LICENSE) · `72a5a800651a1cea1ad609292446ba02c80e3bcd` · Roger Zurawicki MIT + [OpenAI tiktoken 0.11.0 MIT](https://github.com/openai/tiktoken/blob/0.11.0/LICENSE)
- [serde_json 1.0.157](https://crates.io/crates/serde_json/1.0.157) · MIT
- [tiny_http 0.12.0](https://crates.io/crates/tiny_http/0.12.0) · HTTP · MIT · `ascii`, `chunked_transfer`, `httpdate`, `log`
- `foldhash 0.2.0` · Zlib
- `version_check` · MIT (izgradnja) · `libc 0.2.191` · MIT (druge platforme)

## Modeli, testni podaci i etaloni

- [Qwen4 e45bb952](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/LICENSE) i [Unsloth GGUF 252c8a4e](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/LICENSE) · [Apache-2.0](licenses/Qwen4-Apache-2.0.txt). Korisnik obezbeđuje GGUF težine, rečnik i vodič za alate. [Obrazac tokenizacije](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/tokenization_qwen4.py) i primer prate Qwen4. [Testovi protokola](tests/fixtures/qwen4-protocol/README_SR.md) koriste zvanične Python datoteke i rečnik kao spoljne etalone. Zabeležite reviziju, heševe i uslove svakog tokenizatora, šablona, dodatne datoteke i adaptera.

- [GGUF čitač](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/gguf-py/LICENSE) · Georgi Gerganov © 2023 MIT. Spoljni etalon. [Testni projektor](native/cuda/README_SR.md) povezuje deljene GGML CUDA i base odvojeno od statičke CPU base. Držite verzije odvojeno do objedinjavanja i provere distribucije.
- Datoteka [`fixture_4k.json`](tests/fixtures/fixture_4k.json) sadrži 3.584 identifikatora tokena iz zahteva za pregled izvornog koda projekta [llama.cpp aa16847d](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98) (`src/models/qwen4exp.cpp` i `ggml/src/ggml.c`, [GGML MIT](licenses/GGML-MIT.txt)). Datoteka [`fixture2100-ids.json`](tests/fixtures/fixture2100-ids.json) sadrži prvih 2.100 identifikatora iz tog zahteva.
- [Korpus KLD](tests/quality/kld/README_SR.md) sadrži početke datoteka llama.cpp, ID primera razgovora Qwen4 i originalne tekstove na engleskom i ruskom. Uz korpus priložite [GGML MIT](licenses/GGML-MIT.txt), a uz distribuirani spoljni etalon licencu MIT za `vendor/nlohmann/json.hpp` (Niels Lohmann © 2013–2025).
- U [20 datoteka QKL2](tests/quality/kld/ref_cpu) nalaze se referentne raspodele za ovaj korpus. Izračunali smo ih na procesoru pomoću programa [qw_ref_capture](tests/quality/kld/ref_capture.cpp), biblioteke llama.cpp `aa16847d` i težina Unsloth Qwen4-35B-A3B UD-Q4_K_M iz revizije `252c8a4e`. Pogledajte [heševe datoteka](inputs.lock.json) i [uputstvo za obnovu](docs/restore_SR.md).
- [Heševi ulaza](inputs.lock.json) identifikuju testne artefakte. Pre deljenja zasebno proverite uslove za svaki repozitorijum zadataka, skup podataka, upit, generisani primer, alat i binarnu datoteku. Navedite autore izveštaja i metode merenja.
