use super::*;
use std::{
    fs,
    io::{BufRead, BufReader, Seek, SeekFrom, Write},
    net::TcpListener,
    thread,
    time::{Duration, Instant},
};

#[test]
fn directory_and_options() {
    let default = Path::new("qwenstein-artifacts/rev");
    assert_eq!(
        directory(&[], default).unwrap(),
        std::path::absolute(Path::new("..").join(default)).unwrap()
    );
    let custom = OsString::from("модель one");
    assert_eq!(
        directory(&["--model-dir".into(), custom.clone()], default).unwrap(),
        std::path::absolute(custom).unwrap()
    );
    for args in [
        vec!["--model-dir"],
        vec!["--model-dir", ""],
        vec!["--model-dir", "--help"],
        vec!["--url", "http://example.org"],
        vec!["--model-dir", "d", "extra"],
    ] {
        assert!(
            directory(
                &args.into_iter().map(Into::into).collect::<Vec<_>>(),
                default
            )
            .is_err()
        );
    }
    let curl = command(
        Path::new("curl.exe"),
        "https://example.org/a",
        5_000_000_000,
    );
    let args = curl.get_args().collect::<Vec<_>>();
    assert_eq!(args[0], "-q");
    for pair in [
        ["--proto", "=https"],
        ["--proto-redir", "=https"],
        ["--continue-at", "5000000000"],
    ] {
        assert!(args.windows(2).any(|p| p == pair));
    }
    let mut missing = command(
        &std::env::current_exe().unwrap().join("curl.exe"),
        "https://example.org/a",
        0,
    );
    assert!(
        spawn(&mut missing)
            .unwrap_err()
            .to_string()
            .contains("curl.exe")
    );
}

#[test]
fn loopback_resume_and_limits() {
    // Only tests can add HTTP to the protocol list. No request leaves loopback.
    let listen = TcpListener::bind("127.0.0.1:0").unwrap();
    listen.set_nonblocking(true).unwrap();
    let url = format!("http://{}/file", listen.local_addr().unwrap());
    #[cfg(windows)]
    let program = system_curl().unwrap();
    #[cfg(not(windows))]
    let program = PathBuf::from("curl");
    let blocked = command(&program, &url, 0)
        .args(["--noproxy", "*", "--max-time", "3"])
        .output()
        .unwrap();
    assert!(!blocked.status.success() && blocked.stdout.is_empty());
    assert!(matches!(listen.accept(), Err(e) if e.kind() == io::ErrorKind::WouldBlock));
    let path = std::env::temp_dir().join(format!("curl модель {}.part", std::process::id()));
    File::create_new(&path).unwrap();
    let attempt = |offset, header: &str, bytes: &[u8], remaining| {
        let mut output = File::options().write(true).open(&path).unwrap();
        output.seek(SeekFrom::End(0)).unwrap();
        assert_eq!(output.metadata().unwrap().len(), offset);
        let mut cmd = command(&program, &url, offset);
        cmd.args(["--proto", "=http", "--noproxy", "*", "--max-time", "5"])
            .stderr(Stdio::null());
        thread::scope(|s| {
            let client = s.spawn(|| receive(&mut cmd, &mut output, offset, remaining));
            let start = Instant::now();
            let mut socket = loop {
                match listen.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e)
                        if e.kind() == io::ErrorKind::WouldBlock
                            && start.elapsed() < Duration::from_secs(5) =>
                    {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("curl did not reach local fixture: {e}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let request = BufReader::new(&socket)
                .lines()
                .map(Result::unwrap)
                .take_while(|s| !s.is_empty())
                .collect::<Vec<_>>();
            let range = request
                .iter()
                .find(|s| s.to_ascii_lowercase().starts_with("range:"));
            assert_eq!(
                range.cloned(),
                (offset != 0).then(|| format!("Range: bytes={offset}-"))
            );
            let mut reply = format!("HTTP/1.1 {header}\r\nConnection: close\r\n\r\n").into_bytes();
            reply.extend_from_slice(bytes);
            // Curl may reject an ignored range before reading the body.
            let _ = socket.write_all(&reply);
            drop(socket);
            client.join().unwrap()
        })
    };
    assert!(attempt(0, "404 Not Found\r\nContent-Length: 3", b"bad", 3).is_err());
    let ok = "200 OK\r\nContent-Length: 6";
    assert!(attempt(0, "200 OK\r\nContent-Length: 2", b"xx", 6).is_err());
    assert!(attempt(0, ok, b"abcdef", 5).is_err());
    assert!(attempt(0, ok, b"ab", 6).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"ab");
    assert!(attempt(2, ok, b"abcdef", 4).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"ab");
    assert!(
        attempt(
            2,
            "206 Partial Content\r\nContent-Length: 2\r\nContent-Range: bytes 2-3/4",
            b"xx",
            4
        )
        .is_err()
    );
    assert_eq!(fs::read(&path).unwrap(), b"ab");
    attempt(
        2,
        "206 Partial Content\r\nContent-Length: 4\r\nContent-Range: bytes 2-5/6",
        b"c\x00\n\xff",
        4,
    )
    .unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"abc\x00\n\xff");
    fs::remove_file(path).unwrap();
}
