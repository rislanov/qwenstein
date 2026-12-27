# Full KLD

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Для воспроизведения 45 056 токенов нужны Python 3.12, `tiktoken==0.11.0`, llama.cpp на `aa16847d7c49c1094d076dc8e1cdd2413b485a98` и каталог с `tokenization_qwen4.py` и `tiktoken.model` из [реестра](../../../inputs.lock.json). Скрипт проверяет оба хеша и побайтно сравнивает результат.

~~~sh
python -I -B tests/quality/kld/rebuild.py --llama LLAMA_DIR --oracle ORACLE_DIR
~~~

[Генератор](rebuild.py) берёт по 4 096 токенов исходного кода (CRLF), циклически переставляет четыре диалога и берёт по 1 024 токена авторских текстов (LF). Смешанные последовательности состоят из отрезков кода и диалогов. После пропуска первых 64 токенов каждого примера Quick оценивает 5 952 позиции, Full — 43 776.

[Подготовить эталоны CPU](../../../docs/restore_RU.md)

На одной машине выполните для каждой сборки `preflight`, `run` и `audit` в этом порядке. Для каждого `run` укажите новый каталог, а для `audit` — каталог соответствующего прогона. В шаблонах ниже подставьте путь к манифесту сборки, его SHA-256 и полный SHA коммита исходников (`FULL_SHA`).

1. **Контроль.** В `CONTROL_SHA` укажите ревизию независимой контрольной сборки. Подставьте тот же SHA в `FULL_SHA` и добавьте `--record-control` ко всем трём командам.
2. **Проверка.** До замеров кандидата проверьте ревизию, входные данные и метрики контроля. На эталонном стенде сравните mean, p99 и top-1 со значениями `baseline` без округления в [thresholds.json](thresholds.json). Разберите расхождения до утверждения SHA-256 контрольного файла `receipt.json`. Скрипт проверяет отклонения от базовых значений с учётом допусков.
3. **Кандидат.** Оставьте `CONTROL_SHA` прежним. В `FULL_SHA` укажите другой коммит, из которого собран кандидат. Во всех трёх командах замените `--record-control` на `--control REF_DIR/receipt.json --control-sha256 APPROVED_HASH`. Сохраните файлы контрольного прогона рядом с его отчётом.

Скрипт использует указанные вами ревизию контроля и хеш отчёта. У кандидата и контроля должны точно совпасть число позиций, mean, p99, p999 и top-1.

~~~text
python -I -B tests/quality/kld/full_kld.py preflight --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA
python -I -B tests/quality/kld/full_kld.py run --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR --timeout-s SECONDS
python -I -B tests/quality/kld/full_kld.py audit --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR
~~~

## Калибровка на эталонной системе

| 4K | Mean KLD | p99 | p999 | Top-1 |
|---|---:|---:|---:|---:|
| [llama.cpp N0](n0.json) | 0.06955378 | 1.40328826 | 4.24590695 | 0.93784265 |
| Qwenstein Quick | 0.05626396 | 1.10772081 | 3.60411519 | 0.94052419 |
| [Qwenstein Full](thresholds.json) | 0.06580164 | 1.26188537 | 4.16425219 | 0.94113213 |
