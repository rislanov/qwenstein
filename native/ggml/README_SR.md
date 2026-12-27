# Qwenstein AVX2 jezgra za redove

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Izgradite omotač iz čiste kopije `llama.cpp` na reviziji `aa16847d7c49c1094d076dc8e1cdd2413b485a98`. On povezuje GGML CPU i base biblioteke (MIT) sa AVX2, FMA, F16C i BMI. Na Windowsu pokrenite komande iz korena Qwenstein projekta u razvojnoj konzoli Visual Studio x64 sa CMake i Ninja u PATH.

```powershell
cmake -S native/ggml -B target/ggml-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_SOURCE=C:/path/to/llama.cpp
cmake --build target/ggml-cpu --target qwenstein_ggml
$env:QWENSTEIN_GGML_LIB_DIR = (Resolve-Path target/ggml-cpu/lib).Path
$env:Path = "$env:QWENSTEIN_GGML_LIB_DIR;$env:Path"
cargo test --locked --features ggml-cpu
```

Obična Cargo izgradnja ne zahteva izvornu biblioteku. Uz ovu opciju Rust pozajmljuje bajtove težina i kodira aktivaciju jednom za svaki kompatibilan par širine i formata. GGML AVX2 koder za Q8_0 pri jednakoj udaljenosti zaokružuje na parni broj. Q8_K koristi fiksirane GGML funkcije i inicijalizuje zbirove za nulte blokove.

Omotač izlaže GGML CPU funkcije za prolaz unapred — SiLU, SwiGLU, softmax i skalarne proizvode fiksne širine F32 i F16 sa F32. Softmax sabira eksponencijale u FP64 i množi recipročnom vrednošću u FP32. Rust proverava mogućnosti CPU-a pre poziva.

## Merenja sa fiksiranim težinama

Instalirajte Python 3.11 ili noviji i NumPy. Postavite putanje i sačuvajte prvi i poslednji red svakog tipa i sve tri usmerene projekcije bloka 0. Skripta proverava pune heševe oba dela i koristi gguf-py dekvantizaciju iz iste kopije. Sačuvajte nizove lokalno sa rezultatima.

```powershell
$env:QWENSTEIN_SHARD_1 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$env:QWENSTEIN_SHARD_2 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
$env:QWENSTEIN_ROW_ORACLE = 'C:/path/to/m2-row-evidence'
python native/ggml/capture_rows.py C:/path/to/llama.cpp $env:QWENSTEIN_SHARD_1 $env:QWENSTEIN_SHARD_2 $env:QWENSTEIN_ROW_ORACLE
cargo test --release --locked --features ggml-cpu pinned_rows_match_gguf_py_and_scalar -- --ignored --nocapture
```
