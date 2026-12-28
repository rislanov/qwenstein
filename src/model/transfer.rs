use std::{
    ffi::OsString,
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};
#[cfg(test)]
#[path = "transfer_tests.rs"]
mod tests;

pub(crate) fn directory(args: &[OsString], default: &Path) -> io::Result<PathBuf> {
    match args {
        [] => std::path::absolute(Path::new("..").join(default)),
        [flag, path]
            if flag == "--model-dir"
                && !path.is_empty()
                && !path.as_encoded_bytes().starts_with(b"--") =>
        {
            std::path::absolute(path)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: qwenstein download-model [--model-dir DIR]",
        )),
    }
}

#[cfg(windows)]
pub(crate) fn system_curl() -> io::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    }
    let mut dir = vec![0; 32768];
    // The system directory is independent of the working directory and PATH.
    let n = unsafe { GetSystemDirectoryW(dir.as_mut_ptr(), dir.len() as u32) } as usize;
    if n == 0 {
        return Err(io::Error::last_os_error());
    }
    if n >= dir.len() {
        return Err(io::Error::other("Windows system directory is too long"));
    }
    Ok(PathBuf::from(OsString::from_wide(&dir[..n])).join("curl.exe"))
}

pub(crate) fn command(program: &Path, url: &str, offset: u64) -> Command {
    let mut cmd = Command::new(program);
    // -q must be first to ignore user curl configuration.
    cmd.args([
        "-q",
        "-fL",
        "--globoff",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1",
        "--speed-time",
        "60",
    ]);
    if offset != 0 {
        cmd.arg("--continue-at").arg(offset.to_string());
    }
    cmd.args(["--url", url])
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    cmd
}

fn spawn(cmd: &mut Command) -> io::Result<Child> {
    cmd.spawn().map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "cannot start system curl.exe ({e}). Check Windows or download both files manually"
            ),
        )
    })
}

// Curl never opens a destination path. Only the parent writes to the guarded part.
pub(crate) fn receive(
    cmd: &mut Command,
    part: &mut File,
    offset: u64,
    remaining: u64,
) -> io::Result<()> {
    let mut child = spawn(cmd)?;
    let mut data = child.stdout.take().expect("piped curl output");
    let copied = io::copy(&mut (&mut data).take(remaining), part)
        .and_then(|n| Ok(n + data.read(&mut [0])? as u64));
    drop(data);
    if !matches!(copied, Ok(n) if n <= remaining) {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let n = copied?;
    // Keep bytes from an interrupted transfer, but reject a complete response
    // of the wrong size without poisoning a previously valid prefix.
    if n > remaining || (status.success() && n != remaining) {
        part.set_len(offset)?;
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected response length (expected {remaining} bytes)"),
        ));
    }
    if !status.success() {
        return Err(io::Error::other(format!("curl.exe failed ({status})")));
    }
    Ok(())
}
