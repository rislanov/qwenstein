# Qwenstein AVX2 row kernels

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Build the shim from a clean `llama.cpp` checkout at
`aa16847d7c49c1094d076dc8e1cdd2413b485a98`. This links the checkout's MIT GGML
CPU and base libraries into one shim with AVX2, FMA, F16C and BMI. On Windows
run these commands from an x64 Visual Studio developer shell with CMake and
Ninja on PATH. Start in the Qwenstein repository.

```powershell
cmake -S native/ggml -B target/ggml-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_SOURCE=C:/path/to/llama.cpp
cmake --build target/ggml-cpu --target qwenstein_ggml
$env:QWENSTEIN_GGML_LIB_DIR = (Resolve-Path target/ggml-cpu/lib).Path
$env:Path = "$env:QWENSTEIN_GGML_LIB_DIR;$env:Path"
cargo test --locked --features ggml-cpu
```

The ordinary Cargo build has no native library dependency. With the feature
enabled, Rust borrows the original weight bytes and encodes the activation once
per compatible width and format. The Q8_0 activation uses GGML's native
round-to-nearest-even AVX2 encoder. The Q8_K encoder uses the pinned GGML
routines and initializes sums for zero blocks.

The shim also exposes the pinned GGML CPU SiLU, SwiGLU, softmax, and fixed-width
F32 and F16-by-F32 vector dots used by the forward path. Softmax accumulates the
GGML exponentials in FP64 and scales them with the FP32 reciprocal. The Rust
bindings check CPU features before calling these functions.

## Pinned-weight measurements

Install Python 3.11 or newer and NumPy. Set local paths and capture the first
and last stored rows for each dtype and all three block 0 routed projections.
The capture verifies both full shard hashes and uses that checkout's gguf-py
dequantizer. Keep generated arrays with local evidence.

```powershell
$env:QWENSTEIN_SHARD_1 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$env:QWENSTEIN_SHARD_2 = 'C:/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
$env:QWENSTEIN_ROW_ORACLE = 'C:/path/to/m2-row-evidence'
python native/ggml/capture_rows.py C:/path/to/llama.cpp $env:QWENSTEIN_SHARD_1 $env:QWENSTEIN_SHARD_2 $env:QWENSTEIN_ROW_ORACLE
cargo test --release --locked --features ggml-cpu pinned_rows_match_gguf_py_and_scalar -- --ignored --nocapture
```
