# Регрессионная проверка Qwenstein в OpenCode

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Для [диагностики Quick](../quick.py) используется модуль запуска локального сервера. Здесь также собраны проверки повторных запросов, таймингов, расписания и вызовов инструментов. Записи прежних прогонов, регистрации сборок и сценарий подсчёта результатов хранятся отдельно.

## Проверенные исправления в час

Запускайте команды из корня репозитория с Python 3.12. Первая команда проверяет заведомо правильные и ошибочные исправления в новых папках. Время в демонстрации условное. Вторая команда заново создаёт `summary.md` без сети из `manifest.json` и `attempts.jsonl`.

~~~sh
python -I -B bench/compare/patches.py demo ../controls
python -I -B bench/compare/patches.py report ../controls
~~~

Для реальных запусков создайте локальный `../engines.json` с абсолютными путями к проверенным файлам. Замените текст в угловых скобках и проверьте обе команды на одной видеокарте. Сохраните подстановки в фигурных скобках. Зафиксируйте сопоставимые сборки, модель, формат KV и размещение по [#27](https://github.com/rislanov/qwenstein/issues/27). Параметры примера нужно проверить на стенде.

~~~json
{
  "repeats": 2,
  "opencode": "<OpenCode>",
  "gguf": ["<shard1>", "<shard2>"],
  "qwenstein": ["<Qwenstein>", "serve", "{first}", "{second}", "{port}", "{capacity}"],
  "llama.cpp": ["<llama-server>", "--host", "127.0.0.1", "--port", "{port}", "--alias", "qwen4-local", "--model", "{first}", "--ctx-size", "{capacity}", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
}
~~~

Используйте OpenCode 2 с `--standalone run`. Версия 1.19.6 не проходит предварительную проверку. Перед регистрацией проверьте клиент на имитации провайдера. Используйте новые папки за пределами репозитория.

~~~sh
python -I -B bench/compare/patches.py preflight ../client --config ../engines.json
python -I -B bench/compare/patches.py register ../trials --config ../engines.json
python -I -B bench/compare/patches.py run ../trials --config ../engines.json
python -I -B bench/compare/patches.py report ../trials
~~~

Регистрация фиксирует хеши файлов, лимиты и порядок. При каждом повторе порядок движков меняется на обратный. Каждая попытка получает новый сервер, изолированный клиент и рабочую папку. Используйте отдельный стенд. Права на файлы и ограничения проверяющего скрипта Python не обеспечивают изоляцию на уровне ОС. Клиент должен воспроизвести ошибку, изменить разрешённые файлы, пройти открытые тесты и продолжить работу после ответа инструмента. Скрытые тесты запускаются отдельно. Задания охватывают модульный тест, журнал сборки, правку двух файлов и созданную программой историю с правилами в начале, середине и конце. В [задаче на работу с репозиторием](https://github.com/rislanov/qwenstein/issues/13) 128K и 256K обозначают ёмкость. Проверяйте фактические размеры запросов отдельно.

Схема 1. Публикуйте только три файла отчёта после проверки. Оставьте `private/`, конфигурацию и результаты отмены на стенде. Учитываются все попытки, включая запуск и остановку сервера, проверку и неудачи. При нуле решений время на одно исправление не определено. У неполных серий нет итоговых показателей скорости. Задержка после инструмента отсчитывается от получения запроса до первого текста или вызова инструмента. Пропущенные счётчики отмечаются `n/a`. Для повторно обработанных токенов нужен явный `usage.prompt_tokens_details.replayed_tokens`. Без числа сгенерированных токенов успех не засчитывается. Время повтора HTTP учитывайте отдельно.

Для отдельной [диагностики отмены](https://github.com/rislanov/qwenstein/issues/12) на работающем сервере команда закрывает поток после первого видимого текста и повторяет тот же запрос. Проверьте по `retry.json` и журналам сервера, произошли ли отмена и восстановление. Повторите с 262144 в новой папке. Это проверка только транспорта.

~~~sh
python -I -B bench/compare/patches.py cancel ../retry --port 8080 --capacity 131072
~~~

### Изолированная серия Windows (схема 2)

Qwenstein `cb66a18ba2ba4e66b9e9491c90e527d0b60f2145` · llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` · OpenCode 2.7.0 · RTX 4070 Ti 12 GB · Q8_0 · AB BA AB BA AB.

На отдельном стенде с WSL2 и свободным именем дистрибутива выполните команды из корня репозитория. Сборщик проверяет оба архива. Сверьте версии со [списком пакетов](patch-current/packages.txt), зеркала Alpine обновляются. Перед каждой попыткой проверяется клиент, создаются временный каталог и отдельные пространства процессов, монтирования и сети. У непривилегированного процесса нет дисков Windows и interop. Локальный прокси обслуживает только API модели. В рабочую папку попадают публичные файлы и конфигурация клиента. Изолируйте и сам стенд.

~~~powershell
curl.exe -fLsS -o ../alpine.tar.gz https://dl-cdn.alpinelinux.org/alpine/v3.22/releases/x86_64/alpine-minirootfs-3.22.8-x86_64.tar.gz
curl.exe -fLsS -o ../oc.tar.gz https://github.com/anomalyco/opencode/releases/download/v2.7.0/opencode-linux-x64-musl.tar.gz
python -I -B bench/compare/wsl/rootfs.py ../alpine.tar.gz ../oc.tar.gz ../rootfs.tar
wsl --import QwensteinBench29 ../wsl29 ../rootfs.tar --version 2
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk add --no-cache python3 bash libstdc++ libgcc util-linux iproute2 ca-certificates git && opencode --version && python --version'
wsl -d QwensteinBench29 --cd / -- /bin/sh -c 'apk info -v | sort'
(Resolve-Path bench/compare/wsl/bridge.py).Path
~~~

В поле `opencode` укажите полученный абсолютный путь, задайте пять повторов и добавьте `"-lv", "4"` к аргументам llama.cpp с одним слотом. Выполните preflight, register и run. Регистрация фиксирует запускатель, клиент и исходники. Команда `python -I -B bench/compare/patches.py export ../trials` повторяет автоматический экспорт. Проверьте каждый файл перед публикацией. При остановке сохраняется частичный отчёт, экспорт пропускается. Для проверки достаточно публичных данных.

~~~powershell
Copy-Item -Recurse bench/compare/patch-current ../copy29
python -I -B bench/compare/patches.py report ../copy29
python -I -B bench/compare/patches.py regrade ../copy29
(Get-FileHash ../copy29/summary.md).Hash -eq (Get-FileHash bench/compare/patch-current/summary.md).Hash
~~~

Хеш патча вычисляется по компактному JSON с отсортированными именами разрешённых файлов и SHA-256 исходных байтов UTF-8. Повторная оценка проверяет комплектность и запускает скрытые проверки в новых каталогах. Подписи встроенной истории явно помечены как часть текста. Права сохранены. [Наблюдения GPU](patch-current/checks.csv) связывают процессы серверов с одной картой с интервалом 2 с. При [отмене](patch-current/cancel.json) после первого видимого текста все четыре повтора с тем же телом на обоих движках и глубинах прошли отдельно от зачёта.

[Все 50 патчей](patch-current/summary.md) дошли до проверки. Оба движка решили по 15/25. В десяти длинных задачах у каждого упущено особое правило для −1. Резерв учтён во всех десяти патчах Qwenstein и ни в одном из десяти патчей llama.cpp. Все четыре повтора после отмены достигли лимита в 512 токенов. Это проверка транспорта. Отказов доступа, ошибок инструментов и таймаутов нет. С учётом неудач Qwenstein дал 36,91 проверенного патча в час, llama.cpp 14,28. Стоимость относится к конкретной конфигурации. Шесть флагов strict со значением false отображаются по-разному. Длина первых запросов с историей составила 89 541/176 917 и 89 511/176 887 токенов соответственно. [Фиксированные повторы](../README_RU.md) приведены отдельно.

Прямого счётчика повторного вычисления нет. После холодного старта каждое из 205 продолжений использовало весь вычисленный префикс, поэтому повторно вычислено ноль токенов. У Qwenstein сверены ID запросов и сумма длины промпта и шагов decode. У llama.cpp с одним слотом сверены начало и завершение задач, последний сгенерированный токен ещё не вычислен в кеше. При меньшем совпадении или нехватке данных результат неизвестен. Uncached равен разности prompt и cached. Для p95 после инструментов используется округление ранга вверх.

### Предыдущая серия Windows (схема 1)

[50 живых попыток](patch-sample/summary.md) проведены на одной RTX 4070 Ti 12 ГБ с закреплёнными GGUF, KV Q8_0 и пятью повторами (AB BA AB BA AB). Каждый движок пять раз решил каждую из трёх коротких задач. На задаче с историей нет проверенных исправлений. У Qwenstein на 128K были запреты разрешений, на 256K провалились скрытые тесты. У llama.cpp запреты возникали на обеих глубинах. Даже если видимый тест позже прошёл, запрещённое действие может нарушить протокол. Прерывания по разрешениям и бюджету остаются в знаменателе. Ошибки инструментов считаются по событиям клиента. Падение теста может быть завершённым действием shell. Число инструментов проверяется по истории и при оценке. Прокси проверяет бюджет генерации перед отправкой и требует нулевую температуру и отключённые рассуждения.

При неизменном запросе Qwenstein сохранил шесть полей strict со значением false, а llama.cpp их опустил. Первый вход с историей составил 89514/176890 и 89484/176860 токенов соответственно. Стоимость относится к собственной конфигурации движка. Парного вывода о скорости и явного счётчика replay нет. В первой остановленной серии (три записи без оценки и четвёртая попытка в процессе) Windows отклоняла абсолютные пути Linux. Для полной серии повторили регистрацию с тем же порядком и бюджетами. Для оценки запускатель преобразовывал в относительные пути только точный каталог гостевого проекта и известные файлы.

Ниже указаны исходные ревизии и хеши. Хеш OpenCode в регистрации относится к частному запускателю. Он выполнял OpenCode 2.7.0 без привилегий в отдельных пространствах монтирования, PID и сети WSL2, без дисков Windows, с временным проектом и локальной пересылкой HTTP. Запускатель внешний. Для повторения отчёта скопируйте manifest.json и attempts.jsonl из patch-sample в новый каталог и передайте его команде report.

- Qwenstein `2acda54d26c417f44aaa28ce2bb5970cc5d33176`
- llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98` (CUDA SM 89, `-lv 4`)
- OpenCode linux-x64-musl SHA-256 `a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544`

Повторите скрытую проверку 35 патчей по шести уникальным наборам из `patch-sample/candidates.json`. До скрытой проверки не дошли 15 попыток с запретами. Отдельно проверенные патчи воспроизводят оценки. В записях попыток нет хешей патчей для подтверждения побайтового совпадения.

~~~sh
python -I -B -m unittest discover -s bench/compare -p test_patches.py -k regrade_sample
~~~

## Офлайн-тесты

~~~sh
python -B -m unittest discover -s bench/compare
~~~

## Задача OpenCode на работу с репозиторием

Агенту нужно было исправить распределение страниц памяти в `solution.py` по правилам, разбросанным по длинной истории проекта. Требовалось воспроизвести ошибку, изменить только этот файл и повторить проверку. На 128K OpenCode заблокировал неожиданную команду до начала оценки. На 256K предложенное исправление не прошло скрытые тесты. В [бенчмарках](../README_RU.md) время повтора записанных сессий измеряли отдельно.

В офлайн-тестах выше используется тестовый клиент. Для запуска [сценария](live.py) с OpenCode передайте путь к исполняемому файлу через `opencode=...` в обе функции, `preflight` и `run`. Если путь не указан или не ведёт к файлу, обе функции возвращают `UNSUPPORTED`. Функция `preflight` проверяет клиент с имитацией провайдера. Только `run` пересылает запросы локальному серверу.

## Дополнительные проверки Strata

Проверки рассчитаны на Windows x64 с одной RTX 4070 Ti 12 ГБ. Запускайте движки по очереди. По указанным ревизиям исходников сверены параметры запуска. Для каждой проверенной ёмкости приведены [единичные наблюдения](strata-sample.csv).

Соберите [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/6204c2edd0159ebd983fb3fbc692f23f9556945d) с CUDA или подготовьте исполняемый файл, виртуальное окружение Python для Windows, каталог токенизатора Qwen4, trunk, pack и профиль экспертов по инструкции [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) для GGUF. Используйте оба исходных файла весов из каталога модели для подготовки файлов Strata. Сервер Strata запускается с `--engine strata --offline`, кешем KV INT8 и отключённым MTP. Для RustingStrata используются `serve --gpu --kv q8 --mtp 0`. Оставьте настройки выбранного движка. Для реального запуска нужна команда генерации из [#26](https://github.com/rislanov/qwenstein/issues/26). Укажите абсолютные пути вне Git и соответствующий JSON для холодного и тёплого запросов. Для другого размера измените и ёмкость, и файл.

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

## Парное сравнение на трёх глубинах

Воспроизведите [измерения декабря 2026 года](strata-pairs/summary.md) из публичных данных. Укажите в `$root` существующий родительский каталог вне Git.

~~~powershell
python -I -B bench/compare/strata_report.py bench/compare/strata-pairs "$root/offline-report"
~~~

Для новой серии нужны оба шаблона 4096 выше, те же ревизии и абсолютный путь `$Build` к результату scripts/build-test.ps1. Референсная сборка Qwenstein — `09325df`. Запускайте из корня репозитория, сохраните хеш регистрации отдельно. Рабочий каталог приватный. Перед публикацией проверьте содержимое подкаталога public.

~~~powershell
$wire = "$root/wire"
python -I -B bench/compare/strata_pairs.py wire $wire
$env:QWEN_SHARD1,$env:QWEN_SHARD2 = (Get-ChildItem "$root/model/*.gguf" | Sort-Object Name).FullName
# Use separate clean source trees for the two offline probes.
$rust = "$root/RustingStrata"
$q = "$root/q-source"
$revision = (Get-Content "$Build/build.json" -Raw | ConvertFrom-Json).source_sha
git worktree add --detach $q $revision
New-Item -ItemType Directory -Force "$q/examples", "$rust/examples" | Out-Null
Copy-Item bench/compare/qwenstein_ids.rs "$q/examples/"
Copy-Item bench/compare/rusting_ids.rs "$rust/examples/"
cargo run --locked --release --manifest-path "$q/Cargo.toml" --example qwenstein_ids -- $wire
cargo run --locked --release --manifest-path "$rust/Cargo.toml" --example rusting_ids -- $wire
# Use the compiled kernel cache from the pinned RustingStrata probe above.
$cubin = (Get-Item "$root/rust-run-1/server-home/rusting_strata/*.cubin").FullName
@{build=$Build; model_dir="$root/model"; wire=$wire; cubin=$cubin
  rustingstrata="$root/rust.pin"; strata="$root/strata.pin"} |
    ConvertTo-Json | Set-Content -Encoding utf8 "$root/config.json"
$runner = "bench/compare/strata_pairs.py"
$hash = python -I -B $runner register "$root/series" --config "$root/config.json"
$hash
python -I -B $runner run "$root/series" --config "$root/config.json" --sha256 $hash
python -I -B bench/compare/strata_report.py "$root/series/public" "$root/new-report"
~~~

[Манифест](strata-pairs/manifest.json) фиксирует порядок и хеши сборок до испытаний. Три движка работают по очереди на одной GPU. На каждой глубине у каждого движка отдельный исключённый прогрев и три пары A/A, затем по шесть чередующихся пар AB/BA для каждого сравнения. Каждый запуск получает новый процесс и домашний каталог. Сначала холодный ответ на 64 токена, затем продолжение после инструмента с лимитом 16. Температура нулевая, рассуждения выключены. Клиент SSE общий. Штатные рендереры сверяют полные входные ID в u32 little-endian. Для Strata вызывается /tokenize на работающем сервере. Идентификатор GPU остаётся локально. Проверяются готовность, модули при старте, процессы задания и освобождение GPU. Запуск учитывается отдельно. RAM и VRAM измеряются на всём компьютере каждые 500 мс, короткие пики можно пропустить.

В [таблице](strata-pairs/pairs.csv) приведены отношения B/A для времени до DONE, до первого видимого текста и оценки скорости потока (выход минус один, делённый на интервал между первой и последней порциями текста). Основная метрика — полное время холодного запроса. Внутренние счётчики движков имеют разные границы, отношения для них не вычисляются. Отсутствующие поля недоступны. Ошибки или нестабильность размещения внутри конфигурации исключают отношение. Замен нет. При шести независимых непрерывных наблюдениях интервал от минимума до максимума покрывает медиану с вероятностью 96,875%. Последовательные измерения могут зависеть друг от друга, интервал описательный. Он должен полностью выйти за худшую симметричную полосу шума A/A обоих движков при совпадающем направлении для обоих порядков. Иначе результат неопределённый.

Qwenstein автоматически подбирал потоки CPU и пулы. RustingStrata использовал 14 потоков и 3469/2669/1848 экспертов GPU. У обоих Q8_0 с группами по 32. На 128K и 256K RustingStrata затратил меньше времени на холодный запрос. Для 4K и всех скоростей потока вывод неопределённый. На тёплом запросе RustingStrata учёл на один кешированный ID больше и на один выходной токен меньше. У Strata на GPU 0 размещение автоматическое, число слотов неизвестно, группы KV INT8 по 64 значения. Упаковка округляет веса, при `--spec 2` отмечены черновые токены даже с выключенным MTP. Поэтому исключены отношения тёплых запросов RustingStrata и все отношения Strata. Все 270 ответов верны. Отдельно проверяются [стабильность повторов](https://github.com/rislanov/qwenstein/issues/12), [качество живых задач](https://github.com/rislanov/qwenstein/issues/13) и [профилирование](https://github.com/rislanov/qwenstein/issues/19).
