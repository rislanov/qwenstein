# Реестр тестов

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Уровень 0 сверяет найденные тесты с [manifest.csv](manifest.csv). Укажите модуль Python и идентификатор unittest, модуль Node и заголовок TAP или цель Cargo и точное имя libtest. Включите также игнорируемые и необязательные тесты Rust. Остальные обязательные уровни запускайте отдельно по [инструкции стенда](../stand/README_RU.md).

Для отдельной проверки в Windows настройте окружение нативной сборки, Python 3.12 и Node.js 20+. Запускайте из корня репозитория с новым соседним каталогом для каждой сборки. Вместе с `--rust` передайте текущий JSONL от Cargo. Опускайте `--run-rust` только для просмотра списков без запуска тестов Rust.

Сначала выполните [сборку релиза для Windows](../../docs/development_RU.md) с выходным каталогом по умолчанию.

~~~powershell
$bin = (Resolve-Path target/dist/bin).Path
$env:QWENSTEIN_GGML_LIB_DIR = $bin
$env:QWENSTEIN_ENGINE_LIB_DIR = $bin
$env:PATH = "$bin;$env:PATH"
python -I -B tests/inventory/check.py --offline ../proof/offline
cargo test --locked --release --features runtime --all-targets --no-run --message-format=json-render-diagnostics > ../proof/build.jsonl
python -I -B tests/inventory/check.py --rust ../proof/rust --build ../proof/build.jsonl --run-rust
~~~

В [списке селекторов](../selectors/cases.json) хранятся имена и уровни тестов. Пути к закрытым данным и планы запусков хранятся отдельно.
