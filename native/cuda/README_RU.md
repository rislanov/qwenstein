# Бэкенд CUDA и тестовый проектор

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Здесь собирается `qwenstein_backend.dll` для SM 8.9. Сборка движка и запуск Level 0 описаны в [руководстве для Windows](../../docs/development_RU.md).

Тест `mmvq_matches_ggml_cuda` [уровня 2](../../tests/stand/README_RU.md) сравнивает бэкенд с отдельным эталонным проектором `qwenstein_cuda.dll`. Эта библиотека входит в комплект стендовых тестов. Собрать и запустить сервер можно без неё.
