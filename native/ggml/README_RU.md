# Ядра AVX2 для строк Qwenstein

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Соберите обёртку из чистой копии `llama.cpp` на коммите `aa16847d7c49c1094d076dc8e1cdd2413b485a98`. Она объединяет библиотеки GGML CPU и base (MIT) с AVX2, FMA, F16C и BMI. В Windows запустите команды из корня Qwenstein в консоли разработчика Visual Studio x64 с CMake и Ninja в PATH.

```powershell
cmake -S native/ggml -B target/ggml-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_SOURCE=C:/path/to/llama.cpp
cmake --build target/ggml-cpu --target qwenstein_ggml
$env:QWENSTEIN_GGML_LIB_DIR = (Resolve-Path target/ggml-cpu/lib).Path
$env:Path = "$env:QWENSTEIN_GGML_LIB_DIR;$env:Path"
cargo test --locked --features ggml-cpu
```

Обычная сборка Cargo не требует нативной библиотеки. С этой опцией Rust заимствует байты весов и кодирует активацию один раз для каждой совместимой пары ширины и формата. Кодировщик GGML AVX2 для Q8_0 округляет к ближайшему чётному при равенстве расстояний. Q8_K использует закреплённые функции GGML и инициализирует суммы нулевых блоков.

Обёртка предоставляет операции GGML CPU для прямого прохода — SiLU, SwiGLU, softmax и скалярные произведения фиксированной ширины F32 и F16 на F32. Softmax суммирует экспоненты в FP64 и умножает на обратную сумму в FP32. Rust проверяет возможности CPU до вызова.

## Замеры на закреплённых весах

Установите Python 3.11 или новее и NumPy. Задайте пути и сохраните первую и последнюю строки каждого типа и всех трёх маршрутизируемых проекций блока 0. Скрипт проверяет полные хеши обеих частей и использует деквантизацию gguf-py из той же копии. Храните массивы локально с результатами.

```powershell
$env:QWENSTEIN_SHARD_1 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$env:QWENSTEIN_SHARD_2 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
$env:QWENSTEIN_ROW_ORACLE = 'C:/path/to/m2-row-evidence'
python native/ggml/capture_rows.py C:/path/to/llama.cpp $env:QWENSTEIN_SHARD_1 $env:QWENSTEIN_SHARD_2 $env:QWENSTEIN_ROW_ORACLE
cargo test --release --locked --features ggml-cpu pinned_rows_match_gguf_py_and_scalar -- --ignored --nocapture
```
