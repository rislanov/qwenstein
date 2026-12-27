use std::env;
use std::path::PathBuf;

fn main() {
    if env::var_os("CARGO_FEATURE_GGML_CPU").is_none() {
        return;
    }
    assert_eq!(
        env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
        Ok("x86_64"),
        "ggml-cpu requires an x86-64 target"
    );
    let ci_stubs = env::var_os("CARGO_FEATURE_CI_STUBS").is_some();
    if ci_stubs {
        assert_eq!(
            env::var("CARGO_CFG_TARGET_OS").as_deref(),
            Ok("linux"),
            "ci-stubs is restricted to Linux offline tests"
        );
    }
    link_dir("QWENSTEIN_GGML_LIB_DIR", "native/ggml");
    println!("cargo::rustc-link-lib=dylib=qwenstein_ggml");
    if env::var_os("CARGO_FEATURE_RUNTIME").is_some() {
        let git = |args: &[&str]| {
            let output = std::process::Command::new("git").args(args).output().ok()?;
            output
                .status
                .success()
                .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        };
        println!("cargo::rerun-if-env-changed=QWENSTEIN_BUILD_COMMIT");
        let head = git(&["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "packed-refs"].into_iter().chain(head.as_deref()) {
            if let Some(path) = git(&["rev-parse", "--path-format=absolute", "--git-path", name])
                && std::path::Path::new(&path).is_file()
            {
                println!("cargo::rerun-if-changed={path}");
            }
        }
        if let Some(commit) = env::var("QWENSTEIN_BUILD_COMMIT")
            .ok()
            .or_else(|| git(&["rev-parse", "HEAD"]))
            && commit.len() == 40
            && commit.bytes().all(|b| b.is_ascii_hexdigit())
        {
            println!("cargo::rustc-env=QWENSTEIN_BUILD_COMMIT={commit}");
        }
        if ci_stubs {
            println!("cargo::rustc-link-lib=static=qwenstein_ci_stubs");
            return;
        }
        link_dir("QWENSTEIN_ENGINE_LIB_DIR", "native/cuda");
        println!("cargo::rustc-link-lib=dylib=qwenstein_backend");
    }
}

fn link_dir(variable: &str, source: &str) {
    println!("cargo::rerun-if-env-changed={variable}");
    let dir =
        PathBuf::from(env::var_os(variable).unwrap_or_else(|| {
            panic!("build {source} and set {variable} to its library directory")
        }));
    assert!(
        dir.is_absolute() && dir.is_dir(),
        "invalid GGML library directory: {}",
        dir.display()
    );
    println!("cargo::rerun-if-changed={}", dir.display());
    println!("cargo::rustc-link-search=native={}", dir.display());
}
