#[cfg(feature = "runtime")]
use qwenstein::chat_http::ServeMode;
use qwenstein::gguf::Model;
use std::ffi::OsString;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

fn inspect(first: &OsString, second: &OsString) -> io::Result<()> {
    let model = Model::open(first, second)?;
    let mut output = BufWriter::new(io::stdout().lock());
    writeln!(
        output,
        "shard\tname\ttype_id\tdimensions\tfile_offset\tbyte_size"
    )?;
    for (shard, tensor) in model.tensors() {
        write!(output, "{shard}\t{}\t{}\t", tensor.name, tensor.kind as u32)?;
        for (axis, extent) in tensor.dimensions.iter().enumerate() {
            if axis > 0 {
                write!(output, ",")?;
            }
            write!(output, "{extent}")?;
        }
        writeln!(output, "\t{}\t{}", tensor.file_offset, tensor.byte_size)?;
    }
    output.flush()
}

#[cfg(feature = "runtime")]
fn tokenize(first: &OsString, second: &OsString, text: &OsString) -> io::Result<()> {
    let mut model = Model::open(first, second)?;
    let tokenizer = qwenstein::protocol::Tokenizer::from_model(&mut model)?;
    let ids = tokenizer.encode_text(&std::fs::read_to_string(text)?);
    let mut output = BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut output, &ids)?;
    writeln!(output)?;
    output.flush()
}

fn usage() -> io::Error {
    let syntax = "usage: qwenstein inspect <shard-a> <shard-b>";
    #[cfg(feature = "runtime")]
    let syntax = format!(
        "{syntax}\n       qwenstein serve <shard-a> <shard-b> <port> <context> [--adapt 0] [--cpu-workers auto|N]\n       qwenstein info\n       qwenstein tokenize <shard-a> <shard-b> <text-file>\n       qwenstein ubench <pcie|sync|doorbell|ddr|mmvq|cpu_rows|all>\n       qwenstein ubench qsa --groups <2048|8192|32768|65536>\n       qwenstein ubench ddr --arena <shard-a> <shard-b>\n       qwenstein bench <shard-a> <shard-b> <fixture.json> [--cpu-workers auto|N] [--teacher-forced] [--profile] [--cpu-vnni] [--repeats N] [--profile-file P] [--adapt 0|1] [--synthetic-depth P --capacity C [--heldout-routes FILE] | --synthetic-prefill-at P [--synthetic-prefill-at P ...] --chunk 8192 --corpus FILE | --soak --corpus FILE --soak-dir DIR]\n       qwenstein capture-routes <shard-a> <shard-b> <corpus.json>\n       qwenstein kld <shard-a> <shard-b> --ref <dir> --corpus <file> --set quick|full --mode decode|prefill [--profile-file P] [--cpu-workers auto|N]"
    );
    #[cfg(all(windows, feature = "runtime", not(feature = "ci-stubs")))]
    let syntax = format!("{syntax}\n       qwenstein download-model [--model-dir DIR]");
    io::Error::new(io::ErrorKind::InvalidInput, syntax)
}

#[cfg(feature = "runtime")]
fn serve_cli(
    first: &OsString,
    second: &OsString,
    port: u16,
    context: usize,
    flags: &[OsString],
) -> io::Result<()> {
    let (mode, limit) = parse_serve_options(flags)?;
    qwenstein::runtime::configure_cpu_workers(limit)?;
    qwenstein::chat_http::serve_with_mode(first.as_ref(), second.as_ref(), port, context, mode)
}

#[cfg(feature = "runtime")]
fn parse_serve_options(
    flags: &[OsString],
) -> io::Result<(ServeMode, Option<std::num::NonZeroUsize>)> {
    let mut mode = ServeMode::Auto;
    let mut workers = None;
    let pairs = flags.chunks_exact(2);
    if !pairs.remainder().is_empty() {
        return Err(usage());
    }
    for pair in pairs {
        match pair[0].to_str() {
            Some("--adapt") if mode == ServeMode::Auto && pair[1] == "0" => {
                mode = ServeMode::Static
            }
            Some("--cpu-workers") if workers.is_none() => {
                workers = Some(qwenstein::runtime::worker_limit(
                    pair[1].to_str().ok_or_else(usage)?,
                )?);
            }
            _ => return Err(usage()),
        }
    }
    Ok((mode, workers.flatten()))
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn server_accepts_automatic_and_static_modes() {
    let parse =
        |flags: &[&str]| parse_serve_options(&flags.iter().map(OsString::from).collect::<Vec<_>>());
    assert_eq!(parse(&[]).unwrap(), (ServeMode::Auto, None));
    assert_eq!(parse(&["--adapt", "0"]).unwrap(), (ServeMode::Static, None));
    assert_eq!(
        parse(&["--cpu-workers", "auto"]).unwrap(),
        (ServeMode::Auto, None)
    );
    for flags in [
        ["--cpu-workers", "4", "--adapt", "0"],
        ["--adapt", "0", "--cpu-workers", "4"],
    ] {
        assert_eq!(
            parse(&flags).unwrap(),
            (ServeMode::Static, std::num::NonZeroUsize::new(4))
        );
    }
    for flags in [
        &["--adapt", "1"][..],
        &["--engine", "auto"],
        &["--experimental-fitted-a2"],
        &["--experimental-exact-fitted-a2"],
        &["--turn-checkpoints"],
        &["--adapt", "0", "--adapt", "0"],
        &["--cpu-workers"],
        &["--cpu-workers", "0"],
        &["--cpu-workers", "auto", "--cpu-workers", "2"],
    ] {
        assert!(parse(flags).is_err());
    }
}

fn run(args: &[OsString]) -> io::Result<()> {
    match args {
        #[cfg(all(windows, feature = "runtime", not(feature = "ci-stubs")))]
        [command, rest @ ..] if command == "download-model" => {
            let dir = qwenstein::runtime::download_model(rest)?;
            writeln!(io::stdout().lock(), "{}", dir.display())
        }
        [command, first, second] if command == "inspect" => inspect(first, second),
        #[cfg(feature = "runtime")]
        [command] if command == "info" => qwenstein::runtime::print_info(),
        #[cfg(feature = "runtime")]
        [command, rest @ ..] if command == "ubench" => qwenstein::runtime::ubench::run(rest),
        #[cfg(feature = "runtime")]
        [command, first, second, text] if command == "tokenize" => tokenize(first, second, text),
        #[cfg(feature = "runtime")]
        [command, rest @ ..] if command == "bench" => qwenstein::runtime::bench::run(rest),
        #[cfg(feature = "runtime")]
        [command, rest @ ..] if command == "kld" => qwenstein::runtime::kld::run(rest),
        #[cfg(feature = "runtime")]
        [command, rest @ ..] if command == "capture-routes" => {
            qwenstein::runtime::kld::capture_routes(rest)
        }
        #[cfg(feature = "runtime")]
        [command, first, second, port, context, options @ ..] if command == "serve" => {
            let port = port
                .to_str()
                .and_then(|s| s.parse().ok())
                .ok_or_else(usage)?;
            let context = context
                .to_str()
                .and_then(|s| s.parse().ok())
                .ok_or_else(usage)?;
            serve_cli(first, second, port, context, options)
        }
        _ => Err(usage()),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    #[cfg(all(windows, feature = "runtime", not(feature = "ci-stubs")))]
    if args.first().is_some_and(|arg| arg == "verify-model") {
        return qwenstein::runtime::verify_model(&args[1..]);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("qwenstein: {error}");
            ExitCode::FAILURE
        }
    }
}
