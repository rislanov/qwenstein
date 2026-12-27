# Проверка Live

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Запустите автономные проверки потока и отмены. Затем можно проверить стабильность Windows-сборки в течение часа. Нужны новый каталог результатов и SHA-256 файла build.json.

~~~powershell
python -B -m unittest discover -s tests/live
python -I -B tests/soak/short.py --workspace .. --source . --build ..\build-test\build.json --out ..\soak --sha (git rev-parse HEAD) --build-sha256 $BuildHash --seconds 3600
~~~

Для длительных сеансов восстановите входы регрессии. См. `python -I -B tests/live/night_sessions.py --help`. Для [ночного анализа](../soak/night.py) нужны отдельные контрольные выборки. Приёмка в браузере и терминале требует внешних записей.
