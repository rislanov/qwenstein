# Проверка HTTP

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Автономные тесты проверяют формат HTTP, стриминг, отмену, восстановление и ответы при сбоях. Для прогона на GPU подготовьте отдельную сборку и проверенные файлы модели. В `$BuildHash` укажите SHA-256 файла build.json.

~~~powershell
python -B -m unittest discover -s tests/http
python -I -B tests/http/http_suite.py ..\http --inputs-root .. --build-manifest ..\build-test\build.json --build-sha256 $BuildHash --source-sha (git rev-parse HEAD) --seconds 900
~~~

Для зафиксированного запроса reserve_vials передайте вместе `--tool-request FILE --tool-sha256 HASH`. Без него этот сценарий получает отметку `not_run`. Для внедрения сбоев нужна внешняя обвязка.
