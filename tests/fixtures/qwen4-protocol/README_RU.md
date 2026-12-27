# Тестовые данные токенизатора и выходного протокола Qwen4

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

В `fixtures.json` записаны ID официального токенизатора для девяти текстовых запросов и результаты разбора ответа с двумя вызовами и восьми граничных случаев официальным парсером. Потоковые тесты подают по одному ID, включая разрывы UTF-8 между токенами. Итоговый текст, рассуждения, аргументы инструментов, ID вызовов и расход токенов сверяются с обычным ответом. Тесты Rust требуют оба закреплённых GGUF и не выполняют вычисления с весами.

```powershell
$env:QWENSTEIN_MODEL_DIR = 'PATH_TO_PINNED_GGUF_PAIR'
cargo test --locked protocol::tests -- --include-ignored
```

Для воспроизведения скачайте `tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model`, `tokenizer_config.json` из [репозитория Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d). Генератор проверяет четыре хеша до импорта. Версии эталонного запуска — Python 3.12.8, transformers 4.48.1, tokenizers 0.21.0, tiktoken 0.11.0, blobfile 3.0.0, lxml 5.4.0, pycryptodomex 3.23.0. Установите зависимости в активную среду или подкаталог `deps` рядом с файлами.

```powershell
$env:QWENSTEIN_M3_ORACLE = 'PATH_TO_OFFICIAL_QWEN4_TOKENIZER_FILES'
python -B tests/fixtures/qwen4-protocol/generate.py |
    Set-Content -Encoding utf8NoBOM tests/fixtures/qwen4-protocol/fixtures.json
```

Исходный кодировщик Python и словарь остаются внешними. Движок получает словарь и фиксированные инструкции для инструментов из GGUF. Первый тест воспроизводит [пример из README Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/README-tokenizer.md).
