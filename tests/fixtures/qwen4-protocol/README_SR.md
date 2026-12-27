# Test podaci za tokenizator i izlazni protokol Qwen4

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Datoteka `fixtures.json` sadrži ID tokene zvaničnog tokenizatora za devet tekstualnih upita i rezultate zvaničnog parsera za odgovor sa dva poziva i osam graničnih slučajeva dekodera. Testovi strimovanja šalju po jedan ID, uključujući UTF-8 podeljen između tokena. Porede tekst, razmišljanje, argumente alata, ID poziva i potrošnju sa odgovorom bez strimovanja. Rust testovi zahtevaju oba fiksirana GGUF fajla i ne izvršavaju model.

```powershell
$env:QWENSTEIN_MODEL_DIR = 'PATH_TO_PINNED_GGUF_PAIR'
cargo test --locked protocol::tests -- --include-ignored
```

Za reprodukciju preuzmite `tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model`, `tokenizer_config.json` iz [repozitorijuma Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d). Generator proverava četiri heša pre uvoza. Referentne verzije su Python 3.12.8, transformers 4.48.1, tokenizers 0.21.0, tiktoken 0.11.0, blobfile 3.0.0, lxml 5.4.0, pycryptodomex 3.23.0. Instalirajte zavisnosti u aktivno okruženje ili poddirektorijum `deps` uz datoteke.

```powershell
$env:QWENSTEIN_M3_ORACLE = 'PATH_TO_OFFICIAL_QWEN4_TOKENIZER_FILES'
python -B tests/fixtures/qwen4-protocol/generate.py |
    Set-Content -Encoding utf8NoBOM tests/fixtures/qwen4-protocol/fixtures.json
```

Izvorni Python koder i rečnik ostaju izvan projekta. Motor čita rečnik i fiksna uputstva za alate iz GGUF-a. Prvi test reprodukuje [primer iz README-a Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/README-tokenizer.md).
