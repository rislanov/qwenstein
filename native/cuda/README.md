# CUDA backend and test projector

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

This directory builds `qwenstein_backend.dll` for SM 8.9. Follow the [Windows build guide](../../docs/development.md) to build the engine and run Level 0.

The [Level 2](../../tests/stand/README.md) test `mmvq_matches_ggml_cuda` compares the backend with a separate reference projector, `qwenstein_cuda.dll`. The hardware test harness supplies this DLL. You can build and run the server without it.
