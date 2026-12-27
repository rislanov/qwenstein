#![cfg(feature = "runtime")]

use std::process::Command;

#[test]
fn bench_fails_without_original_model_shards() {
    let output = Command::new(env!("CARGO_BIN_EXE_qwenstein"))
        .args([
            "bench",
            "unused-a.gguf",
            "unused-b.gguf",
            "tests/fixtures/fixture_4k.json",
            "--teacher-forced",
            "--profile",
            "--repeats",
            "3",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let error = String::from_utf8_lossy(&output.stderr);
    let missing = std::io::Error::from_raw_os_error(2);
    assert_eq!(
        error.trim_end(),
        format!("qwenstein: unused-a.gguf: {missing}")
    );
    assert!(output.stdout.is_empty(), "{output:?}");
}
