#!/usr/bin/env bash
# Prepare Linux x86-64 libraries for Cargo --features ci-stubs.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || exit 1
build="$PWD/target/ci-stubs"
cmake -S native/ggml -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_SOURCE="${LLAMA_CPP_SOURCE:?set the path to the pinned llama.cpp checkout}"
cmake --build "$build" --target qwenstein_ggml --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

# Tail-jump to abort without assuming any particular FFI signature.
{
    echo '.text'
    {
        sed -nE 's/^[[:space:]]*(pub\(super\) )?fn (qw_[a-z0-9_]+)\(.*/\2/p' \
            src/engine/ffi.rs src/cache/prompt_cache.rs src/dev/ubench.rs
        printf '%s\n' WaitOnAddress WakeByAddressAll GetCurrentThread SetThreadPriority
    } | while read -r symbol; do
        printf '.globl %s\n%s: jmp abort@PLT\n' "$symbol" "$symbol"
    done
    echo '.section .note.GNU-stack,"",@progbits'
} > "$build/abort.s"
cc -c "$build/abort.s" -o "$build/abort.o"
ar rcs "$build/lib/libqwenstein_ci_stubs.a" "$build/abort.o"
