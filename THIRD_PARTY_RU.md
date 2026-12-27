# Сторонние компоненты и данные

[English](THIRD_PARTY.md) · [Русский](THIRD_PARTY_RU.md) · [Srpski](THIRD_PARTY_SR.md)

Qwenstein © 2026 Rustam Islanov · [MIT](LICENSE)

Лицензия MIT распространяется на Qwenstein. Для весов модели, сторонних инструментов и библиотек NVIDIA в ZIP для Windows действуют отдельные условия. Сохраняйте лицензии и уведомления об авторских правах вместе с пакетом.

В ZIP находятся `GGML-LICENSE.txt`, `GGML-CUDA-MIT.txt`, `ARM-LICENSE.txt` и каталог `licenses/` с уведомлениями Rust, включая `COPYRIGHT-library.html`. Относительные ссылки ведут в [дерево исходников](https://github.com/rislanov/qwenstein/tree/v0.1.0).

## Нативные библиотеки

- [llama.cpp aa16847d7c49c1094d076dc8e1cdd2413b485a98](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/LICENSE) · [GGML MIT](licenses/GGML-MIT.txt) © 2023–2026 The ggml authors. [AVX2](native/ggml/CMakeLists.txt) связывает неизменённые библиотеки GGML base и CPU. Сохраняйте уведомления для связанного кода, [квантования](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/arch/x86/quants.c), скалярных произведений QSA и [компаратора маршрутизатора](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/ops.cpp).
- [CUDA NOTICE](native/third_party/ggml-cuda/NOTICE) содержит исходные пути и SHA-256 неизменённых файлов GGML. Сохраняйте [MIT](native/third_party/ggml-cuda/LICENSE) с исходниками и ядрами MMVQ, MMQ, эмбеддингов, PLE, HC и экспертов в `qwenstein_backend.dll`.
- [`row_device.cuh`](native/cuda/staged_experts/row_device.cuh) · Функция `hc_pinned_exp` на CUDA воспроизводит аппроксимацию экспоненты из GGML с помощью скалярных операций. [GGML SiLU](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/vec.h) использует [аппроксимацию экспоненты Arm](https://android.googlesource.com/platform/external/arm-optimized-routines/+/89ca9c3629eb6a62c28918db929a6fe80b141825/math/v_expf.c) на `89ca9c36`. Сохраняйте [Arm Limited © 1999–2019 MIT](licenses/ARM-LICENSE.txt) вместе с GGML.
- Архив для Windows включает `cudart64_13.dll` только для использования в составе Qwenstein. На эту библиотеку распространяются [условия NVIDIA SDK и дополнение CUDA 13.1](https://docs.nvidia.com/cuda/archive/13.1.0/eula/index.html). См. `cuda_cudart-LICENSE.txt` в архиве. Не распространяйте библиотеку отдельно. Драйвер NVIDIA и NVML используются из системы. Для сборки нужны заголовки cuBLAS, а для тестового оракула FP64 — библиотеки из комплекта разработки.

## Rust

[Cargo.lock](Cargo.lock) фиксирует версии и контрольные суммы. Сохраните вывод `cargo tree --locked --features runtime --target x86_64-pc-windows-msvc -e normal`. С бинарными файлами поставляйте выбранную лицензию и уведомление об авторских правах каждого включённого пакета. Ниже выбрана лицензия MIT там, где она доступна.

- [memmap2 0.9.12](https://crates.io/crates/memmap2/0.9.12) · Yevhenii Reizner, Dan Burkert · `LICENSE-MIT`
- [sha2 0.10.9](https://crates.io/crates/sha2/0.10.9) · RustCrypto Developers · `LICENSE-MIT` · `block-buffer`, `cfg-if`, `cpufeatures`, `crypto-common`, `digest`, `generic-array`, `typenum`
- [tiktoken-rs 0.12.1](https://github.com/zurawiki/tiktoken-rs/blob/72a5a800651a1cea1ad609292446ba02c80e3bcd/LICENSE) · `72a5a800651a1cea1ad609292446ba02c80e3bcd` · Roger Zurawicki MIT + [OpenAI tiktoken 0.11.0 MIT](https://github.com/openai/tiktoken/blob/0.11.0/LICENSE)
- [serde_json 1.0.157](https://crates.io/crates/serde_json/1.0.157) · MIT
- [tiny_http 0.12.0](https://crates.io/crates/tiny_http/0.12.0) · HTTP · MIT · `ascii`, `chunked_transfer`, `httpdate`, `log`
- `foldhash 0.2.0` · Zlib
- `version_check` · MIT (сборка) · `libc 0.2.191` · MIT (другие платформы)

## Модели, тестовые данные и эталоны

- [Qwen4 e45bb952](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/LICENSE) и [Unsloth GGUF 252c8a4e](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/LICENSE) · [Apache-2.0](licenses/Qwen4-Apache-2.0.txt). Пользователь предоставляет веса GGUF, словарь и руководство по инструментам. [Шаблон токенизации](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/tokenization_qwen4.py) и пример следуют Qwen4. Для [тестов протокола](tests/fixtures/qwen4-protocol/README_RU.md) внешним эталоном служат официальные файлы Python и словаря. Фиксируйте ревизии, хеши и условия каждого токенизатора, шаблона, дополнительного файла и адаптера.

- [Считыватель GGUF](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/gguf-py/LICENSE) · Georgi Gerganov © 2023 MIT. Внешний эталон. [Тестовый проектор](native/cuda/README_RU.md) связывает динамические GGML CUDA и base отдельно от статической CPU base. До объединения и проверки поставки держите сборки раздельно.
- В [`fixture_4k.json`](tests/fixtures/fixture_4k.json) записаны 3 584 токена запроса на проверку кода из исходников [llama.cpp aa16847d](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98) (`src/models/qwen4exp.cpp` и `ggml/src/ggml.c`, [GGML MIT](licenses/GGML-MIT.txt)). Файл [`fixture2100-ids.json`](tests/fixtures/fixture2100-ids.json) содержит первые 2 100 токенов этого запроса.
- [Корпус KLD](tests/quality/kld/README_RU.md) содержит начала файлов llama.cpp, ID тестовых диалогов Qwen4 и авторские тексты на английском и русском. С корпусом поставляйте [GGML MIT](licenses/GGML-MIT.txt), с бинарным внешним эталоном — MIT для `vendor/nlohmann/json.hpp` (Niels Lohmann © 2013–2025).
- В [20 файлах QKL2](tests/quality/kld/ref_cpu) хранятся эталонные распределения для этого корпуса. Мы рассчитали их на CPU с помощью [qw_ref_capture](tests/quality/kld/ref_capture.cpp), llama.cpp `aa16847d` и весов Unsloth Qwen4-35B-A3B UD-Q4_K_M ревизии `252c8a4e`. См. [хеши файлов](inputs.lock.json) и [инструкцию по восстановлению](docs/restore_RU.md).
- [Хеши входов](inputs.lock.json) определяют тестовые артефакты. Перед передачей отдельно проверьте условия каждого репозитория задач, набора данных, промпта, сгенерированного примера, инструмента и бинарного файла. Указывайте авторство отчётов и методику измерений.
