# Restore reference inputs

[English](restore.md) · [Русский](restore_RU.md) · [Srpski](restore_SR.md)

[Level 0](../tests/README.md) needs no restore. For the server and the [native 4K check](../bench/README.md), [prepare the two GGUF files](model.md).

## CPU references included in Git

Use Python 3.12 in a clean clone named `qwenstein`. The clone includes [20 QKL2 files](../tests/quality/kld/ref_cpu) (67,415,280 bytes). With both [GGUF shards](model.md) in `..\qwenstein-artifacts\252c8a4e`, run this from the repository root. The bundled files require no compiler or llama.cpp checkout.

```powershell
python -I -B scripts/restore.py --kld --offline
```

The script copies missing references to `..\qwenstein-artifacts\ref_cpu` and checks sizes and SHA-256 against [inputs.lock.json](../inputs.lock.json). It rejects mismatches and never overwrites existing files. `python -I -B scripts/restore.py --regression` uses three of the same files for Quick KLD and also prepares G9 and the tokenizer. Tokenizer dependencies may require downloads.

To use a local copy, pass `--cache $Cache` with a directory containing `ref_cpu`. The script checks that directory before the bundled files.

Only if references are missing from all sources does the script build `qw_ref_capture` with the [pinned llama.cpp checkout](development.md) specified by `LLAMA_SRC` or `--llama-source`. CPU or compiler differences can change the bytes. Generated files must match the same hashes.

[Rebuild the corpus](../tests/quality/kld/README.md) · [Compare builds](development.md)
