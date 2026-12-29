# <img src="assets/pixelstein.png" width="80" height="80" align="absmiddle" alt="" /> Qwenstein 0.1.0

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md) · [Руководства](docs/README_RU.md)

**Запускайте Qwen4-35B-A3B локально с контекстом 256K на GeForce RTX 40 с 12 ГБ видеопамяти.**

**Экспериментальная версия · Windows x64 · ZIP или исходники** · [MIT](LICENSE)

Qwenstein — локальный сервер с OpenAI-совместимым API для одного агента, который пишет код. Qwen4-35B-A3B использует архитектуру «смесь экспертов» (MoE). Для каждого токена модель выбирает несколько специализированных нейросетей — экспертов. Qwenstein держит самых востребованных экспертов в видеопамяти и распределяет вычисления между CPU и GPU.

| RTX 4070 Ti 12 ГБ · контекст 256K | Токенов/с |
|---|---:|
| Обработка промпта | **1 802** |
| Генерация | **68,72** |

Замер на предварительной сборке с 258 048 входными токенами, Core i5-14600KF и 64 ГБ DDR5. [Методика измерений](bench/README_RU.md)

[Быстрый старт](#быстрый-старт) · [Подключение OpenCode](#opencode) · [Ограничения](#ограничения)

## Заработает ли на моём компьютере?

| Компонент | Что нужно |
|---|---|
| ОС | Windows x64 |
| Видеокарта | **Выпущенные ZIP** · RTX 40 (Ada) или экспериментальная поддержка RTX 30 (Ampere). Нужно от 12 ГБ видеопамяти. После инициализации CUDA должно оставаться около 10 ГиБ свободной видеопамяти. RTX 50 не поддерживается. |
| Процессор | x86-64 с AVX2, FMA, F16C, BMI1 и BMI2. Процессу нужны хотя бы два логических процессора в основной группе Windows. |
| Оперативная память | Проверяли только с 64 ГБ. Кэш промптов может занять до 16 ГиБ оперативной памяти. |
| Диск | 35,2 ГБ для модели плюс место для сборки. Лимит дискового кэша — 32 ГиБ или 10% свободного места при запуске, в зависимости от того, что меньше. |

**Экспериментальная поддержка RTX 30 и 40 с 8 ГБ.** Соберите сервер из исходников по инструкции ниже. На сервере и в клиенте задайте лимит `131072` токена (128K вместе с ответом). Сервер сам выберет Primary или Fallback. Испытания проходили на карте с 12 ГБ при ограниченном бюджете памяти. [Настройка и ограничения](docs/running_RU.md#настройки-и-откат)

По умолчанию кэш хранится в `%LOCALAPPDATA%\Qwenstein\prompt-cache`. [Как изменить лимиты или отключить кэш](docs/running_RU.md#настройки-и-откат)

## Чем полезен Qwenstein?

| Общее время, меньше — лучше | Контекст 256K, пять запросов | Записанные сессии OpenCode |
|---|---:|---:|
| **Qwenstein** | **136,23 с** | **33,06 с** |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 282,21 с | 58,92 с |
| [Strata](https://github.com/Niko1221/Strata) | 369,15 с | 35,31 с |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | 502,15 с | 43,52 с |

Измеряли предварительную сборку на RTX 4070 Ti 12 ГБ, Core i5-14600KF и 64 ГБ DDR5. Тест на 256K провели один раз. Для OpenCode указана медиана трёх повторов. Настройки и ответы движков различались. [Все результаты, ограничения и локальный тест на 4K](bench/README_RU.md)

В повторах сессий OpenCode у Qwenstein было наименьшее суммарное время HTTP-запросов. Strata быстрее возвращала первый фрагмент ответа после вызова инструмента.

- **Повторное использование префикса.** В тесте на 128K сравнили две версии Qwenstein. Когда движок научился брать начало диалога из кэша без заголовка сессии, время до первого содержательного события SSE на втором ходу [сократилось с 49,5 до 0,2 с](docs/experiments/README_RU.md).
- **Потоковые ответы и вызовы инструментов.** Подключите OpenCode или другой клиент с поддержкой OpenAI Chat Completions.
- **Мониторинг.** Следите за скоростью генерации, расходом памяти и загрузкой GPU в [браузере или терминале](#qwenstein-live).

## Быстрый старт

### 1. Установите Qwenstein

Для **ZIP под Windows** установите [Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) и драйвер NVIDIA с поддержкой CUDA 13.1 и NVML. CUDA Toolkit не нужен.

Для следующих шагов нужен **PowerShell 7.4 или новее**. Проверьте версию командой `$PSVersionTable.PSVersion`. Если у вас более старая версия, например 5.1, выполните `winget install --id Microsoft.PowerShell --source winget` или скачайте [установщик Microsoft](https://learn.microsoft.com/powershell/scripting/install/install-powershell-on-windows). Откройте новый терминал, запустите `pwsh` и снова проверьте версию.

**Тестируете RTX 30?** Вместо v0.1.0 скачайте [экспериментальный ZIP](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0-sm86.1) и его `SHA256SUMS`. Имена файлов совпадают. Проверка на физических RTX 30 ещё впереди. Поделитесь результатами в [#11](https://github.com/rislanov/qwenstein/issues/11).

**Для RTX 40** можно выбрать [v0.1.0](https://github.com/rislanov/qwenstein/releases/tag/v0.1.0) или попробовать экспериментальную сборку.

Сохраните `qwenstein-0.1.0-windows-x64-cuda13.zip` и `SHA256SUMS` из одного выпуска в пустую папку. Оставьте исходные имена обоих файлов. Если браузер добавил `(1)`, уберите этот суффикс. Выполните команды в этой папке.

```powershell
$ErrorActionPreference = 'Stop'
$zip = 'qwenstein-0.1.0-windows-x64-cuda13.zip'
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ((Get-Content .\SHA256SUMS -Raw).Trim() -ne "$hash  $zip") { throw 'ZIP checksum mismatch' }
if (Test-Path .\qwenstein-0.1.0) { throw 'Choose an empty directory' }
Expand-Archive -LiteralPath $zip -DestinationPath .\qwenstein-0.1.0
Set-Location .\qwenstein-0.1.0
$exe = '.\qwenstein.exe'
```

<details>
<summary>Сборка из исходников</summary>

Установите Git, CMake 3.22+, Ninja, Python 3.12, Rust stable (MSVC), CUDA Toolkit 13.x начиная с 13.1 и Visual Studio с инструментами сборки C++. Запустите PowerShell 7.4+ (`pwsh`) из **x64 Native Tools Command Prompt for Visual Studio**, проверьте, что задана переменная `CUDA_PATH`, и перейдите в пустую папку. Для сборки GGML нужна указанная ниже ревизия llama.cpp. [Подробнее о сборке](docs/development_RU.md)

```powershell
git clone https://github.com/rislanov/qwenstein.git
cd qwenstein
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout --detach aa16847d7c49c1094d076dc8e1cdd2413b485a98
.\scripts\build.ps1 -LlamaSource ..\llama.cpp
$exe = '.\target\dist\bin\qwenstein.exe'
```

</details>

Проверьте видеокарту и свободную видеопамять.

```powershell
& $exe info
```

Проверьте, что в выводе есть `sm_89` (RTX 40) или `sm_86` (экспериментальная сборка для RTX 30) и строка `CPU placement`. На карте с 12 ГБ должно быть свободно около 10 ГиБ (10 240 МиБ). По умолчанию сервер использует по одному рабочему потоку на каждое доступное быстрое физическое ядро и оставляет отдельный логический процессор для управления. Чтобы ограничить пул четырьмя потоками, добавьте `--cpu-workers 4` к команде `serve`. [Проблемы при запуске](docs/running_RU.md#проблемы-при-запуске)

### 2. Укажите папку с моделью и запустите сервер

В том же окне PowerShell **выберите один вариант** для двух файлов Unsloth UD-Q4_K_M.

**Оба файла уже есть.** Подставьте путь к папке с ними. Имена должны совпадать с указанными ниже в команде запуска. Скрипт загрузки не нужен. Сервер сам проверит файлы при первом запуске.

```powershell
$modelDir = 'D:\Models\Qwen4'
```

**Собрали из текущих исходников?** Запустите `& $exe download-model` из корня репозитория или распакованной папки ZIP. Программа скачает недостающие файлы в `..\qwenstein-artifacts\252c8a4e` через системный `curl.exe` без скрипта PowerShell. После успешного завершения запишите выведенный путь в `$modelDir`. [Выбор папки и докачка](docs/model_RU.md)

**Загрузка через ZIP 0.1.0 или дополнительный скрипт PowerShell.** Из распакованной папки или корня репозитория запустите скрипт. Он скачает 35,2 ГБ через `curl.exe` и сверит SHA-256 обоих файлов с [inputs.lock.json](inputs.lock.json). При обрыве повторите команду для докачки.

```powershell
$modelDir = .\scripts\download-model.ps1
```

Чтобы проверить файлы в своей папке и **скачать недостающие**, используйте вместо команды выше `$modelDir = .\scripts\download-model.ps1 -ModelDir 'D:\Models\Qwen4'`. Опечатка в пути или переименованный файл могут привести к повторной загрузке. Если Windows блокирует скрипт, используйте [прямые ссылки или Python](docs/model_RU.md), затем укажите папку как в первом варианте.

Запустите сервер в том же окне.

```powershell
$first  = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
& $exe serve $first $second 8080 131072
```

Последний аргумент ограничивает суммарную длину промпта и ответа. Для 128K укажите `131072`. Для 256K (`262144`) нужна карта с видеопамятью от 12 ГБ.

**[Экспериментальное окно 512K](docs/running_RU.md#экспериментальное-окно-512k).** Соберите сервер из исходников и задайте `524288` на сервере и в клиенте. Нужна карта SM86 или SM89 с видеопамятью от 16 ГБ. Работу модели с полным контекстом 512K пока не проверяли.

**[Экспериментальный автовыбор бюджета VRAM · 16/24 ГБ](docs/running_RU.md#экспериментальный-автовыбор-бюджета-vram).** В сборках из исходников Auto VRAM включён по умолчанию для указанных в руководстве размеров контекста. Для отключения перед запуском задайте `$env:QWENSTEIN_ENGINE_AUTO_VRAM = '0'`. Проверки на физических картах с 16 и 24 ГБ ещё впереди.

В опубликованном ZIP 0.1.0 после `CPU placement` возможна пауза без вывода. Сервер проверяет файлы независимо от скрипта загрузки. Сборки из этих исходников показывают ход проверки SHA-256 или попадание в кэш. В ZIP, собранном из этих исходников, сервер может использовать результат скрипта для неизменённых файлов на локальном NTFS под той же учётной записью.

### 3. Отправьте первый запрос

Дождитесь, пока сервер выведет адрес. В текущих сборках это полная [ссылка на список моделей](http://127.0.0.1:8080/v1/models). Откройте её в браузере и найдите `qwen4-local`. Если вы используете ZIP 0.1.0, добавьте `/v1/models` к адресу из консоли. По адресу `/` сервер возвращает HTTP 404.

Во втором окне PowerShell эта команда тоже должна вывести `qwen4-local`.

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/v1/models).data.id
```

Попросите модель написать функцию на Python.

```powershell
$body = @{
    model = 'qwen4-local'
    messages = @(@{ role = 'user'; content = 'Write a Python function that adds two integers.' })
    max_tokens = 1024
    reasoning_effort = 'off'
} | ConvertTo-Json -Depth 5

$url = 'http://127.0.0.1:8080/v1/chat/completions'
$reply = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

## OpenCode

Сохраните конфигурацию в файле `opencode.jsonc` в корне своего проекта или добавьте эти параметры в существующую конфигурацию OpenCode 2. Если сервер запущен с окном 256K, укажите `262144` в поле `context`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwenstein/qwen4-local",
  "providers": {
    "qwenstein": {
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-local": {
          "name": "qwen4-local",
          "limit": { "context": 131072, "output": 4096 },
          "compatibility": { "maxTokensField": "max_tokens" },
          "body": {
            "temperature": 0,
            "chat_template_kwargs": { "enable_thinking": false }
          }
        }
      }
    }
  }
}
```

**Desktop** — откройте в OpenCode Desktop папку проекта с файлом `opencode.jsonc` и выберите `qwen4-local`. После установки Desktop команда `opencode` может быть недоступна в `PATH`. Мы проверили конфигурацию через CLI.

**CLI** — запустите `opencode` в этой папке. Если PowerShell не находит команду, укажите полный путь к установленному CLI, например `& 'C:\Tools\OpenCode\opencode-cli.exe'`. Замените путь на свой.

В примере рассуждения отключены, чтобы оставить 4096 выходных токенов для ответов и вызовов инструментов. [Как включить рассуждения](docs/running_RU.md#opencode-2--opencodejsonc)

## Другие клиенты

Укажите базовый URL `http://127.0.0.1:8080/v1` и модель `qwen4-local`. Проверьте настройки:

- **`max_tokens`** по умолчанию равен 256 и включает рассуждения. Увеличьте его, иначе ответ может оборваться до видимого текста.
- **`reasoning_effort`** по умолчанию равен `high`. Доступны `off`, `low`, `high` и `xhigh`.
- **Сэмплирования нет.** Не передавайте `temperature` или задайте `0`. Другие значения вернут ошибку.
- **Неподдерживаемые параметры.** Сервер возвращает ошибку, если передать `stop`, указать в `response_format` тип, отличный от `text`, или задать для `tool_choice` значение, отличное от `auto`. Неизвестные поля верхнего уровня, например `seed` и `top_k`, сервер игнорирует.

## Qwenstein Live

Включение телеметрии меняет ключ дискового кэша. Чтобы сохранить прежний кэш, перед запуском сервера выполните в его окне PowerShell следующие команды.

```powershell
$env:QWENSTEIN_ENGINE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'Qwenstein\prompt-cache-live'
$env:QWENSTEIN_ENGINE_TELEMETRY_PORT = '8788'
```

Для Live нужны [исходники](https://github.com/rislanov/qwenstein). Запустите сервер в том же окне. Во втором окне PowerShell из корня репозитория запустите `node tools/live/dashboard.mjs web --live` с Node.js 20+ и откройте [панель мониторинга](http://127.0.0.1:8787). [Инструкция для терминала и браузера](tools/live/README_RU.md)

На снимке показаны демонстрационные данные. Чтобы открыть панель без модели, запустите `node tools/live/dashboard.mjs web`.

![Qwenstein Live показывает скорость генерации, расход памяти и размещение экспертов](assets/qwenstein-live.png)

## Ограничения

- Сервер рассчитан на одного локального пользователя, текстовые запросы и два указанных файла Unsloth UD-Q4_K_M.
- По умолчанию сервер хранит кэш промптов в оперативной памяти и на диске. По ID токенов в кэше можно восстановить текст запроса. Не передавайте файлы кэша другим людям. [Настройки кэша](docs/running_RU.md)
- Кандидат 0.1.0 не прошёл проверку стабильности на стенде. [Проверки на стенде](tests/stand/README_RU.md)
- Тесты скорости выше не показывают, насколько хорошо агент решает задачи. В отдельной [задаче на изменение репозитория в OpenCode](bench/compare/README_RU.md) ни один запуск не дал рабочего решения. При 128K OpenCode заблокировал неожиданную команду, и запуск прервался до оценки. При 256K решение не прошло скрытые тесты.

## Документация и лицензия

[Сервер и клиенты](docs/running_RU.md) · [Архитектура](docs/architecture_RU.md) · [Восстановление эталонов KLD](docs/restore_RU.md) · [Методика бенчмарков](bench/README_RU.md) · [История изменений](CHANGELOG_RU.md) · [Как участвовать](CONTRIBUTING_RU.md)

Qwenstein распространяется по [лицензии MIT](LICENSE). Источники вдохновения — Strata, llama.cpp и RustingStrata. [Лицензии компонентов и модели](THIRD_PARTY_RU.md)
