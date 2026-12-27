# Third-party components and data

[English](THIRD_PARTY.md) · [Русский](THIRD_PARTY_RU.md) · [Srpski](THIRD_PARTY_SR.md)

Qwenstein © 2026 Rustam Islanov · [MIT](LICENSE)

The MIT license covers Qwenstein. Model weights, third-party tools and the NVIDIA binaries in the Windows ZIP have separate terms. Keep the license files and copyright notices with the package.

In the ZIP, see `GGML-LICENSE.txt`, `GGML-CUDA-MIT.txt`, `ARM-LICENSE.txt` and `licenses/` for Rust notices including `COPYRIGHT-library.html`. Relative links below refer to the [source tree](https://github.com/rislanov/qwenstein/tree/v0.1.0).

## Native libraries

- [llama.cpp aa16847d7c49c1094d076dc8e1cdd2413b485a98](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/LICENSE) · [GGML MIT](licenses/GGML-MIT.txt) © 2023–2026 The ggml authors. [AVX2](native/ggml/CMakeLists.txt) links unmodified GGML base and CPU libraries. Keep their notices for the linked code, [quantization](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/arch/x86/quants.c), QSA dots and [router comparator](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/ops.cpp).
- [CUDA NOTICE](native/third_party/ggml-cuda/NOTICE) lists upstream paths and SHA-256 for unmodified GGML sources. Keep the [MIT grant](native/third_party/ggml-cuda/LICENSE) with the sources and instantiated MMVQ, MMQ, embedding, PLE, HC and expert kernels in `qwenstein_backend.dll`.
- [`row_device.cuh`](native/cuda/staged_experts/row_device.cuh) · The CUDA implementation of `hc_pinned_exp` translates the exponential approximation from GGML into scalar operations. [GGML SiLU](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-cpu/vec.h) uses an [Arm exponential approximation](https://android.googlesource.com/platform/external/arm-optimized-routines/+/89ca9c3629eb6a62c28918db929a6fe80b141825/math/v_expf.c) at `89ca9c36`. Keep [Arm Limited © 1999–2019 MIT](licenses/ARM-LICENSE.txt) alongside GGML.
- The Windows ZIP includes `cudart64_13.dll` for use only by Qwenstein. The [CUDA 13.1 SDK agreement and supplement](https://docs.nvidia.com/cuda/archive/13.1.0/eula/index.html) govern this component. See `cuda_cudart-LICENSE.txt` in the ZIP. Do not redistribute this library separately. The NVIDIA driver and NVML come from the user’s system. The build uses cuBLAS headers. The FP64 test oracle uses the development DLLs.

## Rust

[Cargo.lock](Cargo.lock) pins crate versions and checksums. Record `cargo tree --locked --features runtime --target x86_64-pc-windows-msvc -e normal`. Include each packaged crate’s selected license and copyright with binaries. The list below uses MIT where offered.

- [memmap2 0.9.12](https://crates.io/crates/memmap2/0.9.12) · Yevhenii Reizner, Dan Burkert · `LICENSE-MIT`
- [sha2 0.10.9](https://crates.io/crates/sha2/0.10.9) · RustCrypto Developers · `LICENSE-MIT` · `block-buffer`, `cfg-if`, `cpufeatures`, `crypto-common`, `digest`, `generic-array`, `typenum`
- [tiktoken-rs 0.12.1](https://github.com/zurawiki/tiktoken-rs/blob/72a5a800651a1cea1ad609292446ba02c80e3bcd/LICENSE) · `72a5a800651a1cea1ad609292446ba02c80e3bcd` · Roger Zurawicki MIT + [OpenAI tiktoken 0.11.0 MIT](https://github.com/openai/tiktoken/blob/0.11.0/LICENSE)
- [serde_json 1.0.157](https://crates.io/crates/serde_json/1.0.157) · MIT
- [tiny_http 0.12.0](https://crates.io/crates/tiny_http/0.12.0) · HTTP · MIT · `ascii`, `chunked_transfer`, `httpdate`, `log`
- `foldhash 0.2.0` · Zlib
- `version_check` · MIT (build) · `libc 0.2.191` · MIT (other targets)

## Models, fixtures and test oracles

- [Qwen4 e45bb952](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/LICENSE) and [Unsloth GGUF 252c8a4e](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/LICENSE) · [Apache-2.0](licenses/Qwen4-Apache-2.0.txt). Users supply GGUF weights, vocabulary and tool guide. The [pattern](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/tokenization_qwen4.py) and example follow Qwen4. [Protocol fixtures](tests/fixtures/qwen4-protocol/README.md) use official Python and vocabulary files as external oracles. Record revisions, hashes and terms separately for each tokenizer, template, sidecar and adapter.

- [GGUF reader](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/gguf-py/LICENSE) · Georgi Gerganov © 2023 MIT. External oracle. The [test projector](native/cuda/README.md) links shared GGML CUDA and base separately from the static CPU base. Keep these builds isolated pending consolidation and a distribution review.
- The 3,584 prompt IDs in [`fixture_4k.json`](tests/fixtures/fixture_4k.json) come from a code review prompt built from [llama.cpp aa16847d](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98) sources (`src/models/qwen4exp.cpp` and `ggml/src/ggml.c`, [GGML MIT](licenses/GGML-MIT.txt)). [`fixture2100-ids.json`](tests/fixtures/fixture2100-ids.json) contains the first 2,100 IDs of that prompt.
- The [KLD corpus](tests/quality/kld/README.md) uses llama.cpp source prefixes, Qwen4 chat fixture IDs and original English and Russian texts. Include [GGML MIT](licenses/GGML-MIT.txt) with the corpus and the MIT grant for `vendor/nlohmann/json.hpp` (Niels Lohmann © 2013–2025) with a distributed external oracle.
- The [20 QKL2 files](tests/quality/kld/ref_cpu) contain CPU reference distributions for that corpus. We generated them with [qw_ref_capture](tests/quality/kld/ref_capture.cpp) using llama.cpp `aa16847d` and the Unsloth Qwen4-35B-A3B UD-Q4_K_M weights at `252c8a4e`. See the [file hashes](inputs.lock.json) and [restoration instructions](docs/restore.md).
- [Input hashes](inputs.lock.json) identify test artifacts. Check each task repository, dataset, prompt, generated fixture, tool and binary separately before sharing. Attribute reports and record measurement methods.
