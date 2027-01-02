# Сборка и проверка на Windows

[English](development.md) · [Русский](development_RU.md) · [Srpski](development_SR.md)

Начните с [офлайн-тестов](../tests/README_RU.md) или соберите движок из исходников для [встроенного бенча на 4K](../bench/README_RU.md).

Запустите PowerShell 7.4+ в среде разработчика MSVC x64 с Ninja, CMake 3.22+, Rust, Python 3.12 и CUDA Toolkit 13.x начиная с 13.1 (`CUDA_PATH`). Сборка тестов записывает сведения о драйвере NVIDIA через `nvidia-smi` и также требует Node.js 20+. Укажите в `LLAMA_SRC` чистую копию llama.cpp на коммите `aa16847d7c49c1094d076dc8e1cdd2413b485a98`. Работайте из корня репозитория.

Используйте `git clone`, чтобы при сборке определился коммит исходников. Если собираете из ZIP без метаданных Git, до запуска `build.ps1` задайте в этом окне PowerShell переменную `QWENSTEIN_BUILD_COMMIT`. Укажите полный SHA коммита (40 знаков), из которого получен ZIP. Без него сервер выведет `disk cache requires the source commit at build time` и продолжит работу без дискового кеша. Для тестовых скриптов нужна чистая рабочая копия Git.

Запустите `pwsh` из **x64 Native Tools Command Prompt for Visual Studio**, чтобы унаследовать окружение MSVC и Windows SDK. Замените пути в примере на каталоги установленных инструментов. Настройки действуют только в текущей оболочке и её дочерних процессах.

```powershell
$env:CUDA_PATH = 'C:\path\to\CUDA\v13.1'
$env:PATH = "$HOME\.cargo\bin;C:\path\to\cmake\bin;C:\path\to\ninja;$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:PATH"
Get-Command cl, cmake, ninja, cargo, nvcc, python, node
$env:LLAMA_SRC = 'C:\path\to\llama.cpp'
.\scripts\build.ps1 -LlamaSource $env:LLAMA_SRC
```

[Сборка](../scripts/build.ps1) объединяет AVX2 GGML, CUDA и `cargo build --locked --release --features runtime`. Сохраните каталог `target/dist/bin` вместе с DLL и лицензионными уведомлениями. Для отката оставьте `profiles/default.qprof` и предыдущую проверенную сборку.

Для диагностики расхождений при выполнении графов CUDA запустите `bench` или `kld` с `QWENSTEIN_ENGINE_EAGER=1`. Перед замерами уберите переменную. Прогрев с `QWEN_ON_DEMAND=1` включается отдельно.

## Level 0 в Windows

Соберите тесты из чистой копии репозитория и запустите Level 0 с новыми каталогами вывода. Нужны инструменты нативной сборки. Модель и данные стенда не требуются.

```powershell
.\scripts\build-test.ps1 -LlamaSource $env:LLAMA_SRC -OutputDirectory ..\build-test
.\scripts\test.ps1 -Level 0 -BuildDirectory ..\build-test -OutputDirectory ..\level-0
```

## Регрессия

[Подготовить входные данные](restore_RU.md)

Даже для предварительной проверки нужны два разных SHA коммитов. Если в репозитории есть только начальный коммит 0.1.0, используйте его как контрольный, когда появится следующая ревизия.

Освободите GPU и 20 ГиБ на диске. В отдельном каталоге соберите контрольную версию из другого коммита с тем же профилем. В `$ControlManifest` укажите путь к её `build.json`, а в `$ControlSha` — полный SHA контрольного коммита.

~~~powershell
python -I -B tests/regression/run.py ..\regression --inputs-root .. --build-manifest ..\build-test\build.json --source-sha (git rev-parse HEAD) --control-manifest $ControlManifest --control-sha $ControlSha --preflight
~~~

Команда выше проверяет входные данные и обе сборки без инференса. Для полного прогона уберите `--preflight`.

Сначала [сценарий](../tests/regression/run.py) сверяет хеши результатов контрольной сборки на 64K, 128K и 256K с [reference.json](../tests/regression/reference.json). Проверяемая сборка должна воспроизвести те же хеши и эталонный хеш Quick KLD. Сценарий также проверяет HTTP и восстановление после перезапуска.

Для каждого размера контекста [валидатор](../tests/regression/validate.py) ожидает столько же слотов для экспертов в каждом пуле, сколько на эталонном стенде. Ошибка `Control digest differs` означает, что контрольная сборка не прошла проверку до запуска проверяемой сборки. Сверьте контрольную ревизию, входные данные и профиль с эталонной конфигурацией. Храните `run.json`, `results.json` и журналы вместе с SHA проверяемой сборки вне Git.

## ZIP для Windows

В **Actions → Windows x64 build → Run workflow** выберите ветку. В артефакте на семь дней сохраняются ZIP, `SHA256SUMS` и `contents.json`. Выпуск не создаётся. По умолчанию сборка идёт без кеша. Если включить кеш в публичном репозитории, он сохранит только загрузки Cargo. В нативном кеше лежат отдельные библиотеки NVIDIA, поэтому он доступен только локально и в приватных репозиториях.

Для локальной упаковки используйте чистый клон Git, новую оболочку x64 Native Tools и доверенный кеш вне клона. Первый скрипт скачает и проверит компоненты CUDA 13.1.0 вместе с лицензиями. Выбирайте новые каталоги вывода. При точном попадании в кеш пропустите подготовку и уберите `-LlamaSource` и `-CudaToolkit`. До распаковки сверьте хеш ZIP с `SHA256SUMS`. Требования к запуску указаны в `START.txt`.

~~~powershell
./scripts/prepare-cuda.ps1 -OutputDirectory ../cuda
./scripts/build.ps1 -LlamaSource $env:LLAMA_SRC -CudaToolkit ../cuda -NativeCache ../native-cache -OutputDirectory ../dist -Jobs 2
./scripts/package-windows.ps1 -Bin ../dist/bin -BuildManifest ../dist/package-inputs.json -OutputDirectory ../package
~~~
