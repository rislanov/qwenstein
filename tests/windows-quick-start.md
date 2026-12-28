# Windows ZIP · [#5](https://github.com/rislanov/qwenstein/issues/5) · [#24](https://github.com/rislanov/qwenstein/issues/24)

## English

This is a manual compatibility check. The optional [PowerShell script](../scripts/download-model.ps1) still requires PowerShell 7.4+. Use a verified ZIP built from current sources with `download-model`. The published 0.1.0 ZIP lacks this command.

1. Meet the [Windows runtime requirements](../README.md#quick-start). Extract to a path with spaces. Open a regular console there, without elevation or policy changes. Paste the commands below interactively. Run once in `powershell.exe -NoProfile` (5.1, no `pwsh` on PATH), then in `pwsh -NoProfile` (7.4+). Record shell, Windows and curl versions.
2. With both files already present, try the short command below with your own paths. It needs neither curl nor network access. Use the default host arena. The server verifies the files or reuses a matching record. A missing file or a corrupt copy must fail before readiness.
3. Stop the server and run the test block below with the same two existing files. Use an offline test environment. Expect the absolute directory on stdout and verification on stderr. Check that neither file changes. The command must succeed without invoking curl.
4. After each successful start, wait for the server URL. Run the API checks in a second console using the same shell version. Expect `qwen4-local` and the Cyrillic word `Привет`. An ASCII-only reply does not confirm UTF-8 decoding. Stop the server with Ctrl+C.
5. Run Windows Level 0 for transfer and failure cases. The loopback test uses six bytes. The native downloader test uses synthetic files, including a corrupt part, in a separate directory. Do not use real weights for these cases.

## Русский

Это ручная проверка совместимости. Для [скрипта из пакета](../scripts/download-model.ps1) по-прежнему нужен PowerShell 7.4+. Возьмите проверенный ZIP из текущих исходников с командой `download-model`. В опубликованном ZIP 0.1.0 этой команды нет.

1. Проверьте [требования для Windows](../README_RU.md). Распакуйте ZIP в папку с пробелами в пути. Откройте там обычную консоль без повышения прав и изменения политики выполнения. Вставляйте команды прямо в консоль. Сначала проверьте `powershell.exe -NoProfile` (5.1, без `pwsh` в PATH), затем `pwsh -NoProfile` (7.4+). Запишите версии оболочки, Windows и curl.
2. Если оба файла уже есть, подставьте свои пути в короткую команду ниже. Для неё не нужны curl и сеть. Оставьте режим host arena по умолчанию. Сервер проверит файлы или использует подходящую запись о проверке. Если файл отсутствует или копия повреждена, сервер не должен перейти в состояние готовности.
3. Остановите сервер и выполните тестовый блок ниже с теми же двумя готовыми файлами. Используйте тестовую среду без доступа к внешней сети. В stdout ожидается абсолютный путь к каталогу, в stderr — ход проверки. Убедитесь, что оба файла остались без изменений. Команда должна завершиться успешно без вызова curl.
4. После каждого успешного запуска дождитесь адреса сервера. Проверьте API во второй консоли с той же версией PowerShell. Ожидаются `qwen4-local` и слово `Привет` на кириллице. По ответу только из символов ASCII нельзя проверить декодирование UTF-8. Остановите сервер сочетанием Ctrl+C.
5. Запустите Windows Level 0 для проверки передачи и ошибок. Локальный сервер отдаёт шесть байтов. Тест встроенного загрузчика использует синтетические файлы в отдельной папке, включая повреждённую часть. Не используйте в этих тестах настоящие веса.

## Srpski

Ovo je ručna provera kompatibilnosti. [Skripta iz paketa](../scripts/download-model.ps1) i dalje zahteva PowerShell 7.4+. Koristite provereni ZIP iz trenutnog izvornog koda sa komandom `download-model`. Objavljeni ZIP 0.1.0 nema ovu komandu.

1. Proverite [zahteve za Windows](../README_SR.md). Raspakujte ZIP u direktorijum sa razmacima u putanji. Otvorite običnu konzolu u njemu bez administratorskih prava i promene pravila izvršavanja. Nalepite komande direktno u konzolu. Prvo proverite `powershell.exe -NoProfile` (5.1, bez `pwsh` u PATH), zatim `pwsh -NoProfile` (7.4+). Zabeležite verzije ljuske, Windowsa i curl-a.
2. Ako već imate obe datoteke, unesite svoje putanje u kratku komandu ispod. Nisu potrebni curl ni mreža. Zadržite podrazumevani režim host arena. Server proverava datoteke ili koristi odgovarajući zapis o proveri. Ako datoteka nedostaje ili je kopija oštećena, server ne sme postati spreman za rad.
3. Zaustavite server i pokrenite probni blok ispod sa iste dve postojeće datoteke. Koristite probno okruženje bez pristupa spoljnoj mreži. Očekujte apsolutnu putanju direktorijuma na stdout i tok provere na stderr. Proverite da su obe datoteke ostale nepromenjene. Komanda mora da uspe bez pozivanja curl-a.
4. Posle svakog uspešnog pokretanja sačekajte adresu servera. Proverite API u drugoj konzoli sa istom verzijom PowerShell-a. Očekuju se `qwen4-local` i reč `Привет` na ćirilici. Odgovor koji sadrži samo ASCII znakove ne potvrđuje ispravno dekodiranje UTF-8. Zaustavite server sa Ctrl+C.
5. Pokrenite Windows Level 0 za proveru prenosa i grešaka. Lokalni server šalje šest bajtova. Test ugrađenog programa za preuzimanje koristi sintetičke datoteke u posebnom direktorijumu, uključujući oštećen deo. Za ove provere nemojte koristiti stvarne težine.

## Existing files · Готовые файлы · Postojeće datoteke

```powershell
.\qwenstein.exe serve 'D:\Models\Qwen 4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' 'D:\Models\Qwen 4\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf' 8080 131072
```

## Test block · Тестовый блок · Probni blok

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $modelDir = 'D:\Models\Qwen 4'
    $first = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
    $second = Join-Path $modelDir 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
    if (![IO.File]::Exists($first) -or ![IO.File]::Exists($second)) {
        throw 'Both existing files are required for the offline check'
    }
    .\qwenstein.exe download-model --model-dir $modelDir
    if ($LASTEXITCODE -ne 0) { throw "Verification failed ($LASTEXITCODE)" }
    .\qwenstein.exe serve $first $second 8080 131072
    if ($LASTEXITCODE -ne 0) { throw "Server exited ($LASTEXITCODE)" }
}
```

## API · PowerShell

```powershell
& {
    $ErrorActionPreference = 'Stop'
    (Invoke-RestMethod http://127.0.0.1:8080/v1/models).data.id
    $body = '{"model":"qwen4-local","messages":[{"role":"user","content":"Reply with exactly this word: \u041f\u0440\u0438\u0432\u0435\u0442"}],"reasoning_effort":"off","max_tokens":128}'
    $response = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
    ([Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray()) | ConvertFrom-Json).choices[0].message.content
}
```
