# Qwen4 tokenizer and output protocol fixtures

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

`fixtures.json` records the official tokenizer IDs for nine text-only prompts and the official assistant parser results for a two-call response and eight decoder edge cases. The streaming tests feed one generated ID at a time, including UTF-8 split across token boundaries. They compare accumulated text, reasoning, tool arguments, call IDs and usage with the non-streaming result. The Rust tests require the two pinned GGUFs and do not execute model weights.

```powershell
$env:QWENSTEIN_MODEL_DIR = 'PATH_TO_PINNED_GGUF_PAIR'
cargo test --locked protocol::tests -- --include-ignored
```

To reproduce the goldens, download `tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model`, and `tokenizer_config.json` from the pinned [Qwen4-35B-A3B repository](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d). The generator hashes the four files before importing them. The reference run used Python 3.12.8, transformers 4.48.1, tokenizers 0.21.0, tiktoken 0.11.0, blobfile 3.0.0, lxml 5.4.0 and pycryptodomex 3.23.0. Dependencies can be installed in the active environment or in the asset directory's `deps` subdirectory.

```powershell
$env:QWENSTEIN_M3_ORACLE = 'PATH_TO_OFFICIAL_QWEN4_TOKENIZER_FILES'
python -B tests/fixtures/qwen4-protocol/generate.py |
    Set-Content -Encoding utf8NoBOM tests/fixtures/qwen4-protocol/fixtures.json
```

The original Python encoder and vocabulary stay external. The production runtime derives the vocabulary and fixed tool guide text from the GGUF. The first fixture also reproduces the published [Qwen4 README example](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/README-tokenizer.md).
