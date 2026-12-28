# Windows ZIP · [#5](https://github.com/rislanov/qwenstein/issues/5)

## English

This is a manual compatibility check. Windows PowerShell 5.1 support is unverified. The [packaged downloader](../scripts/download-model.ps1) still requires PowerShell 7.4+. Use a verified ZIP built from current sources with `verify-model`. The published 0.1.0 ZIP lacks this command.

1. Meet the [Windows runtime requirements](../README.md#quick-start). Extract to a path with spaces. Open a regular console there, without elevation or policy changes. Paste the commands below interactively. Run once in `powershell.exe -NoProfile` (5.1, no `pwsh` on PATH), then in `pwsh -NoProfile` (7.4+). Record shell, Windows and curl versions.
2. With both files already present, try the short command below with your own paths. It needs neither curl nor network access. Use the default host arena. The server verifies the files or reuses a matching record. A missing file or a corrupt copy must fail before readiness.
3. In the test block, set `$modelDir` to the absolute folder path without a trailing slash. Try `existing` with the same files. Then set `$mode = 'download'` and use a new empty private folder with spaces, no links or other writers. Allow 35.2 GB **in addition to the originals**, HTTPS and `curl.exe`. Interrupt the second transfer with Ctrl+C. Repeat the block. Check that curl resumes the second file and skips the complete first part. Both hashes must pass before promotion. Repeat with one final file and a partial sibling.
4. After each successful start, wait for the server URL. Run the API checks in a second console using the same shell version. Expect `qwen4-local` and the Cyrillic word `Привет`. An ASCII-only reply does not confirm UTF-8 decoding. Stop the server with Ctrl+C.
5. In `download` mode, use disposable copies only. A wrong hash in `inputs.lock.json` must stop the run before transfer. Restore the lock. Replace a downloaded file with a corrupt, full-size `.part` and leave its final name absent. Expect a SHA-256 error without promotion or server startup. Reuse the test space for the next shell. Keep the originals intact.

## Русский

Это ручная проверка совместимости. Поддержка Windows PowerShell 5.1 пока не подтверждена. Для [скрипта из пакета](../scripts/download-model.ps1) по-прежнему нужен PowerShell 7.4+. Возьмите проверенный ZIP из текущих исходников с командой `verify-model`. В опубликованном ZIP 0.1.0 этой команды нет.

1. Проверьте [требования для Windows](../README_RU.md). Распакуйте ZIP в папку с пробелами в пути. Откройте там обычную консоль без повышения прав и изменения политики выполнения. Вставляйте команды прямо в консоль. Сначала проверьте `powershell.exe -NoProfile` (5.1, без `pwsh` в PATH), затем `pwsh -NoProfile` (7.4+). Запишите версии оболочки, Windows и curl.
2. Если оба файла уже есть, подставьте свои пути в короткую команду ниже. Для неё не нужны curl и сеть. Оставьте режим host arena по умолчанию. Сервер проверит файлы или использует подходящую запись о проверке. Если файл отсутствует или копия повреждена, сервер не должен перейти в состояние готовности.
3. В тестовом блоке укажите в `$modelDir` полный путь к папке без завершающего слеша. Проверьте `existing` с теми же файлами. Затем задайте `$mode = 'download'` и выберите новую пустую папку с пробелами в пути, без ссылок и других процессов записи. Нужны HTTPS, `curl.exe` и 35,2 ГБ **сверх места под оригиналы**. Прервите загрузку второй части сочетанием Ctrl+C. Повторите блок. Убедитесь, что curl докачивает вторую часть и пропускает готовую первую. Переименование допустимо только после проверки обоих хешей. Повторите с одним готовым файлом и одной недогруженной частью.
4. После каждого успешного запуска дождитесь адреса сервера. Проверьте API во второй консоли с той же версией PowerShell. Ожидаются `qwen4-local` и слово `Привет` на кириллице. По ответу только из символов ASCII нельзя проверить декодирование UTF-8. Остановите сервер сочетанием Ctrl+C.
5. В режиме `download` работайте только с тестовыми копиями. Неверный хеш в `inputs.lock.json` должен остановить процесс до загрузки. Восстановите файл фиксации. Замените один скачанный файл повреждённым `.part` правильного размера, не оставляя файла с итоговым именем. Ожидается ошибка SHA-256 без переименования и запуска сервера. Для следующей оболочки используйте то же место на диске. Сохраните оригиналы.

## Srpski

Ovo je ručna provera kompatibilnosti. Podrška za Windows PowerShell 5.1 još nije potvrđena. [Skripta iz paketa](../scripts/download-model.ps1) i dalje zahteva PowerShell 7.4+. Koristite provereni ZIP iz trenutnog izvornog koda sa komandom `verify-model`. Objavljeni ZIP 0.1.0 nema ovu komandu.

1. Proverite [zahteve za Windows](../README_SR.md). Raspakujte ZIP u direktorijum sa razmacima u putanji. Otvorite običnu konzolu u njemu bez administratorskih prava i promene pravila izvršavanja. Nalepite komande direktno u konzolu. Prvo proverite `powershell.exe -NoProfile` (5.1, bez `pwsh` u PATH), zatim `pwsh -NoProfile` (7.4+). Zabeležite verzije ljuske, Windowsa i curl-a.
2. Ako već imate obe datoteke, unesite svoje putanje u kratku komandu ispod. Nisu potrebni curl ni mreža. Zadržite podrazumevani režim host arena. Server proverava datoteke ili koristi odgovarajući zapis o proveri. Ako datoteka nedostaje ili je kopija oštećena, server ne sme postati spreman za rad.
3. U probnom bloku unesite u `$modelDir` apsolutnu putanju direktorijuma bez završne kose crte. Proverite `existing` sa istim datotekama. Zatim postavite `$mode = 'download'` i izaberite nov prazan privatni direktorijum sa razmacima u putanji, bez veza i drugih procesa koji pišu u njega. Potrebni su HTTPS, `curl.exe` i 35,2 GB **pored prostora za originale**. Prekinite preuzimanje drugog dela sa Ctrl+C. Ponovite blok. Proverite da curl nastavlja preuzimanje drugog dela i preskače kompletan prvi deo. Preimenovanje je dozvoljeno tek nakon provere oba heša. Ponovite sa jednom gotovom datotekom i jednim delimično preuzetim delom.
4. Posle svakog uspešnog pokretanja sačekajte adresu servera. Proverite API u drugoj konzoli sa istom verzijom PowerShell-a. Očekuju se `qwen4-local` i reč `Привет` na ćirilici. Odgovor koji sadrži samo ASCII znakove ne potvrđuje ispravno dekodiranje UTF-8. Zaustavite server sa Ctrl+C.
5. U režimu `download` koristite samo probne kopije. Pogrešan heš u `inputs.lock.json` mora da zaustavi postupak pre preuzimanja. Vratite ispravnu datoteku. Zamenite jednu preuzetu datoteku oštećenom datotekom `.part` odgovarajuće veličine, bez datoteke sa konačnim imenom. Očekujte grešku SHA-256 bez preimenovanja ili pokretanja servera. Za sledeću ljusku ponovo koristite isti prostor. Sačuvajte originale.

## Existing files · Готовые файлы · Postojeće datoteke

```powershell
.\qwenstein.exe serve 'D:\Models\Qwen 4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' 'D:\Models\Qwen 4\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf' 8080 131072
```

## Test block · Тестовый блок · Probni blok

```powershell
& {
    $mode = 'existing'
    $modelDir = 'D:\Models\Qwen 4'
    $ErrorActionPreference = 'Stop'
    $PSVersionTable.PSVersion
    [Environment]::OSVersion.Version
    Get-Command pwsh.exe -ErrorAction SilentlyContinue
    if ($mode -notin 'existing', 'download') { throw 'Choose existing or download' }
    $dir = Get-Item -LiteralPath $modelDir -Force
    if (!$dir.PSIsContainer -or $dir.LinkType) { throw 'Choose a regular folder' }

    .\qwenstein.exe verify-model --check-contract .\inputs.lock.json
    if ($LASTEXITCODE -ne 0) { throw "Check the ZIP and its dependencies ($LASTEXITCODE)" }
    $lock = Get-Content -LiteralPath .\inputs.lock.json -Raw -Encoding UTF8 | ConvertFrom-Json
    $shards = @($lock.files | Where-Object purpose -eq 'GGUF weights')
    if ($shards.Count -ne 2) { throw 'Expected two GGUF files' }
    $files = @($shards | ForEach-Object { Join-Path $dir.FullName (Split-Path -Leaf $_.path) })

    if ($mode -eq 'download') {
        curl.exe -q --version
        if ($LASTEXITCODE -ne 0) { throw 'Check curl.exe' }
        $guard = [IO.File]::Open((Join-Path $dir.FullName '.qwenstein-download.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
        try {
            for ($i = 0; $i -lt 2; $i++) {
                if (Test-Path -LiteralPath $files[$i]) { continue }
                $part = $files[$i] + '.part'
                $shard = $shards[$i]
                $item = Get-ChildItem -LiteralPath $dir.FullName -Force | Where-Object FullName -eq $part
                if ($item) {
                    if ($item.PSIsContainer -or $item.LinkType -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                        throw "Unsafe part: $part"
                    }
                    if ($item.Length -gt $shard.size) { throw "Oversized part: $part" }
                    if ($item.Length -eq $shard.size) { continue }
                }
                curl.exe -q -fL --proto '=https' --proto-redir '=https' -C - -o $part --url $shard.url
                if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE). Retry to resume $part" }
                if ((Get-Item -LiteralPath $part).Length -ne $shard.size) { throw "Wrong size: $part" }
            }
            .\qwenstein.exe verify-model --model-dir $dir.FullName --promote-parts
            if ($LASTEXITCODE -ne 0) { throw "Verification failed ($LASTEXITCODE). Move the reported bad file or .part aside before retrying." }
        } finally { $guard.Dispose() }
    }
    foreach ($file in $files) {
        if (![IO.File]::Exists($file)) { throw "Missing file: $file" }
    }
    .\qwenstein.exe serve ($files[0]) ($files[1]) 8080 131072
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
