# Восстановление эталонных данных

[English](restore.md) · [Русский](restore_RU.md) · [Srpski](restore_SR.md)

Для [Level 0](../tests/README_RU.md) ничего восстанавливать не нужно. Для сервера и [встроенной проверки на 4K](../bench/README_RU.md) [подготовьте два файла GGUF](model_RU.md).

## Эталоны CPU в Git

В чистом клоне с именем `qwenstein` уже есть [20 файлов QKL2](../tests/quality/kld/ref_cpu) общим размером 67 415 280 байт. Поместите обе [части GGUF](model_RU.md) в `..\qwenstein-artifacts\252c8a4e` и выполните команду из корня репозитория с Python 3.12. Для готовых эталонов компилятор и llama.cpp не нужны.

```powershell
python -I -B scripts/restore.py --kld --offline
```

Скрипт копирует недостающие эталоны в `..\qwenstein-artifacts\ref_cpu` и сверяет размеры и SHA-256 с [inputs.lock.json](../inputs.lock.json). При несовпадении он останавливается. Существующие файлы не перезаписывает. Команда `python -I -B scripts/restore.py --regression` берёт три эталона из того же набора для Quick KLD и дополнительно готовит G9 и токенизатор. Для зависимостей токенизатора может понадобиться сеть.

Если у вас уже есть локальная копия, укажите через `--cache $Cache` каталог, содержащий `ref_cpu`. Скрипт проверит его перед поиском файлов в клоне.

Только если эталонов нет ни в одном источнике, скрипт собирает `qw_ref_capture` с [закреплённой версией llama.cpp](development_RU.md) из `LLAMA_SRC` или `--llama-source`. Другой CPU или компилятор может дать другие байты. Для сгенерированных файлов действуют те же проверки хешей.

[Воспроизведение корпуса](../tests/quality/kld/README_RU.md) · [Сравнение сборок](development_RU.md)
