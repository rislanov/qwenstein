# Регрессионная проверка Qwenstein в OpenCode

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Для [диагностики Quick](../quick.py) используется модуль запуска локального сервера. Здесь также собраны проверки повторных запросов, таймингов, расписания и вызовов инструментов. Записи прежних прогонов, регистрации сборок и сценарий подсчёта результатов хранятся отдельно.

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Задача OpenCode на работу с репозиторием

Агенту нужно было исправить распределение страниц памяти в `solution.py` по правилам, разбросанным по длинной истории проекта. Требовалось воспроизвести ошибку, изменить только этот файл и повторить проверку. На 128K OpenCode заблокировал неожиданную команду до начала оценки. На 256K предложенное исправление не прошло скрытые тесты. В [бенчмарках](../README_RU.md) время повтора записанных сессий измеряли отдельно.

В офлайн-тестах выше используется тестовый клиент. Для запуска [сценария](live.py) с OpenCode передайте путь к исполняемому файлу через `opencode=...` в обе функции, `preflight` и `run`. Если путь не указан или не ведёт к файлу, обе функции возвращают `UNSUPPORTED`. Функция `preflight` проверяет клиент с имитацией провайдера. Только `run` пересылает запросы локальному серверу.

## Дополнительные проверки Strata

Проверки рассчитаны на Windows x64 с одной RTX 4070 Ti 12 ГБ. Запускайте движки по очереди. По указанным ревизиям исходников сверены параметры запуска. Для каждой проверенной ёмкости приведены [единичные наблюдения](strata-sample.csv).

Соберите [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/6204c2edd0159ebd983fb3fbc692f23f9556945d) с CUDA или подготовьте исполняемый файл, виртуальное окружение Python для Windows, каталог токенизатора Qwen4, trunk, pack и профиль экспертов по инструкции [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) для GGUF. Используйте оба исходных файла весов из каталога модели для подготовки файлов Strata. Сервер Strata запускается с `--engine strata --offline`, кешем KV INT8 и отключённой спекулятивной генерацией. Для RustingStrata используются `serve --gpu --kv q8 --mtp 0`. Оставьте настройки выбранного движка. Для реального запуска нужна команда генерации из [#26](https://github.com/rislanov/qwenstein/issues/26). Укажите абсолютные пути вне Git и соответствующий JSON для холодного и тёплого запросов. Для другого размера измените и ёмкость, и файл.

~~~powershell
$root = (Resolve-Path ..\external).Path
python -I -B bench/public_bench.py fixtures "$root\fixtures"
$cfg = @{
    engine = "rustingstrata"
    revision = "6204c2edd0159ebd983fb3fbc692f23f9556945d"
    exe = "$root\rust-bin\rustingstrata.exe"
    capacity = 4096
    fixture = "$root\fixtures\4096.json"
    model_dir = "$root\model"
}
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\rust.json"
$cfg += @{
    python = "$root\venv\Scripts\python.exe"
    server = "$root\Strata\terminal\serve\server.py"
    trunk = "$root\trunk40.gguf"
    pack = "$root\pack-trunk40"
    profile = "$root\expert-profile.bin"
    tokenizer = "$root\tokenizer"
}
$cfg.engine = "strata"
$cfg.revision = "464a7bde8c67caf98a65a971fa8bc9856720941c"
$cfg.exe = "$root\strata-bin\strata.exe"
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 "$root\strata.json"
python -I -B bench/compare/strata.py pin "$root\rust.json" "$root\rust.pin"
python -I -B bench/compare/strata.py run "$root\rust.pin" "PASTE_PIN_SHA256" "$root\rust-run-1" --timeout 900
~~~

Замените `PASTE_PIN_SHA256` хешем, который напечатает `pin`. Для Strata используйте `strata.json`, `strata.pin` и новый каталог результатов. Проверьте точную команду и хеши в локальном файле pin. Сохраните его хеш отдельно. При изменениях создайте новый pin. Каждый запуск создаёт новый сервер с отдельным домашним каталогом и общим кешем для двух запросов. По умолчанию на запуск и на выполнение запросов отводится по 600 секунд.

Храните pin и каталог запуска локально. Для публикации подготовлены `probe.json`, `manifest.json`, `attempts.jsonl` и `attempts.csv`. Последние два используют колонки #26, общий статус запуска и null для неизвестных метрик. Отдельная схема исключает смешивание с Qwenstein. Минимум для входа и тёплого кеша равен ёмкости минус 768. RustingStrata готов после записи `loaded qwen4-local` по окончании компиляции ядер. Проверьте код завершения и `probe.json`. Новые запуски используют общую с Quick блокировку, отклоняют загрузку GPU выше 10% при старте и отмечают результаты с ошибками сбора сведений о модулях как неполные. Образец получен до этих проверок. Пропущенный счётчик остаётся null. Ненулевой код означает ошибку или неполные данные, в том числе при отсутствии однозначных сведений о GPU и завершении процессов на нём. Локально сравните `private-gpus.json` между движками и отдельно проверьте размещение и свободную видеопамять. Перед [парным сравнением](https://github.com/rislanov/qwenstein/issues/27) на стенде подтвердите происхождение подготовленных весов, токенизатор, последовательность входных токенов и формат KV. Результаты этих проверок исключены из расчёта ускорения.

На стенде использованы CUDA 13.1, SM 89, Python 3.12, один обработчик и таймаут 900 с. Выполните команды сборки в соответствующих репозиториях. Для Strata использованы равномерный профиль 40 × 256, токенизатор из первой части и выделенный trunk с упаковкой `--compat-bf16`. При конвертации округлены 302 тензора. Равенство весов и KV не доказано. Хеш DLL из каталога не охватывает все модули, загруженные через PATH.

Поместите рядом с каждым EXE две указанные DLL. В `$first` укажите первую закреплённую часть GGUF. Выполните команды Strata из её репозитория.

~~~powershell
# RustingStrata: nvrtc-builtins64_131.dll, nvrtc64_130_0.dll
cargo build --locked --release --bin rustingstrata
# Strata: cublas64_13.dll, cublasLt64_13.dll
cmake -S engine -B ../stbuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite
cmake --build ../stbuild --target strata
python -m venv "$root\venv"
$py = "$root\venv\Scripts\python.exe"
& $py -m pip install -r terminal/requirements.txt
& $py terminal/tools/strata_tokenizer.py --gguf $first --out "$root"
& $py terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$root\expert-profile.bin"
& $py terminal/tools/qwen4_split_gguf.py --gguf $first --out "$root\trunk40.gguf"
& $py terminal/tools/iq_pack.py --gguf "$root\trunk40.gguf" --out "$root\pack-trunk40" --compat-bf16
~~~
