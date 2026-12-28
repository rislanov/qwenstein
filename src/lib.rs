#[cfg(feature = "runtime")]
#[path = "dev/bench_fixture.rs"]
pub mod bench_fixture;
#[cfg(feature = "runtime")]
#[path = "server/chat_http.rs"]
pub mod chat_http;
#[path = "server/chat_wire.rs"]
pub mod chat_wire;
#[cfg(all(test, feature = "ggml-cpu"))]
#[path = "reference/gated_delta.rs"]
pub mod gated_delta;
#[path = "model/gguf.rs"]
pub mod gguf;
#[cfg(all(windows, feature = "runtime"))]
#[path = "model/host_memory.rs"]
mod host_memory;
pub mod protocol;
#[cfg(all(test, feature = "ggml-cpu"))]
#[path = "reference/qsa.rs"]
pub mod qsa;

#[cfg(feature = "ggml-cpu")]
#[path = "model/embedding.rs"]
pub mod embedding;
#[cfg(feature = "ggml-cpu")]
#[path = "model/ple_hash.rs"]
pub mod ple_hash;
#[cfg(feature = "ggml-cpu")]
#[path = "cpu/quant.rs"]
pub mod quant;
#[cfg(feature = "runtime")]
#[path = "engine/mod.rs"]
pub mod runtime;

#[cfg(any(test, all(windows, feature = "runtime", not(feature = "ci-stubs"))))]
#[path = "model/transfer.rs"]
mod transfer;
