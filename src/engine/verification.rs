use super::{
    ALIGN,
    windows::{Region, direct_read_handle, file_identity},
};
use crate::gguf::PINNED_PAYLOADS;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, IsTerminal, Write},
    os::windows::fs::FileExt,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[path = "download.rs"]
mod downloader;
pub use downloader::download_model;

#[cfg(test)]
#[path = "verification_tests.rs"]
mod tests;

struct Display<W> {
    out: W,
    terminal: bool,
    last: Instant,
    counters: [(u64, u64); 2],
    active: bool,
}
impl<W: Write> Display<W> {
    fn new(out: W, terminal: bool) -> Self {
        Self {
            out,
            terminal,
            last: Instant::now(),
            counters: [(0, 0); 2],
            active: false,
        }
    }
    fn event(&mut self, i: usize, total: u64, bytes: u64, state: &str) {
        if state == "hit" {
            let _ = writeln!(self.out, "GGUF verification cache hit (0 bytes hashed)");
            return;
        }
        self.counters[i] = (bytes, total);
        if state == "hashing" {
            if self.terminal && self.last.elapsed() >= Duration::from_millis(500) {
                let [(a, x), (b, y)] = self.counters;
                let _ = write!(self.out, "\rGGUF SHA-256  1: {a}/{x}  2: {b}/{y} bytes");
                let _ = self.out.flush();
                self.last = Instant::now();
                self.active = true;
            }
        } else {
            if self.active {
                let _ = writeln!(self.out);
                self.active = false;
            }
            let _ = writeln!(
                self.out,
                "GGUF shard {}: {state} ({bytes}/{total} bytes)",
                i + 1
            );
        }
    }
}

fn check_pair(
    pins: [(u64, &str); 2],
    hash: impl Fn(usize, &mut dyn FnMut(u64)) -> io::Result<String> + Sync,
    notify: &(impl Fn(usize, u64, u64, &'static str) + Sync),
) -> io::Result<()> {
    let worker = |i: usize| {
        let (total, expected) = pins[i];
        let mut bytes = 0;
        notify(i, total, 0, "checking");
        let result = hash(i, &mut |n| {
            bytes = n;
            notify(i, total, n, "hashing")
        })
        .and_then(|actual| {
            if actual == expected {
                Ok(())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("shard {}: pinned payload SHA-256 mismatch", i + 1),
                ))
            }
        });
        notify(
            i,
            total,
            bytes,
            match &result {
                Ok(_) => "verified",
                Err(e) if e.kind() == io::ErrorKind::InvalidData => "invalid",
                Err(_) => "failed",
            },
        );
        result
    };
    std::thread::scope(|scope| {
        let second = scope.spawn(|| worker(1));
        let first = worker(0);
        first.and(
            second
                .join()
                .map_err(|_| io::Error::other("GGUF verification worker panicked"))?,
        )
    })
}

type Pins<'a> = [(u64, &'a str); 2];
type Files<'a> = [&'a File; 2];

fn cache_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("qwenstein").join("verified.json"))
}

fn record(files: Files, pins: Pins) -> Option<Value> {
    Some(json!({
        "version":3,
        "shards":[file_identity(files[0]).ok()?,file_identity(files[1]).ok()?],
        "pinned_sha256":pins.map(|(_,sha)|sha),
    }))
}

struct Verified<'a> {
    files: Files<'a>,
    pins: Pins<'a>,
}

fn past_change_tick(changed: u64) -> bool {
    let start = Instant::now();
    // A 50 ms margin also covers clocks with a 15.6 ms timer resolution.
    while super::windows::file_time_now().saturating_sub(changed) < 500_000 {
        if start.elapsed() >= Duration::from_millis(150) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    true
}

impl Verified<'_> {
    fn publish(&self, path: Option<&Path>) {
        if let (Some(path), Some(receipt)) = (path, record(self.files, self.pins)) {
            // NTFS can assign identical ChangeTime values within one clock tick.
            // Keep both guards until the last observed change is safely in the past.
            // This normally matters only immediately after promoting a part.
            let latest = receipt["shards"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id["change_100ns"].as_u64().unwrap())
                .max()
                .unwrap();
            if !past_change_tick(latest) {
                eprintln!(
                    "GGUF change time too recent or in the future; skipping verification cache"
                );
                return;
            }
            if let Err(error) = write_receipt(path, &receipt) {
                eprintln!("could not cache verified GGUF identity: {error}");
            }
        } else {
            eprintln!("GGUF verification cache unavailable; the next startup will hash both files");
        }
    }
}

fn invalidate(path: Option<&Path>) -> io::Result<()> {
    if let Some(path) = path
        && let Err(error) = fs::remove_file(path)
        && error.kind() != io::ErrorKind::NotFound
    {
        return Err(io::Error::other(format!(
            "cannot remove verified.json: {error}; direct startup may still trust a stale record"
        )));
    }
    Ok(())
}

fn check_lengths(
    files: Files,
    pins: Pins,
    parts: [bool; 2],
    path: Option<&Path>,
) -> io::Result<()> {
    // Check both guarded objects before starting either worker. A bad part
    // must not mask a confirmed mismatch in the other, already final file.
    let lengths = files.map(|file| file.metadata().map(|meta| meta.len()));
    let mismatch = |&i: &usize| lengths[i].as_ref().is_ok_and(|&len| len != pins[i].0);
    if let Some(i) = (0..2).filter(mismatch).min_by_key(|&i| parts[i]) {
        let reason = format!("shard {}: pinned payload length mismatch", i + 1);
        if !parts[i]
            && let Err(error) = invalidate(path)
        {
            return Err(io::Error::other(format!("{reason}; {error}")));
        }
        return Err(io::Error::new(io::ErrorKind::InvalidData, reason));
    }
    for length in lengths {
        length?;
    }
    Ok(())
}

fn check<'a>(
    files: Files<'a>,
    pins: Pins<'a>,
    parts: [bool; 2],
    path: Option<&Path>,
) -> io::Result<Verified<'a>> {
    let display = Mutex::new(Display::new(io::stderr(), io::stderr().is_terminal()));
    let invalid = std::sync::atomic::AtomicBool::new(false);
    let result = check_pair(
        pins,
        |i, progress| {
            let direct;
            let handle = if parts[i] {
                files[i]
            } else {
                direct = direct_read_handle(files[i])?;
                &direct
            };
            hash_chunks(
                pins[i].0,
                |buf, offset| handle.seek_read(buf, offset),
                progress,
            )
        },
        &|i, n, b, state| {
            if state == "invalid" && !parts[i] {
                invalid.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            display.lock().unwrap().event(
                i,
                n,
                b,
                if state == "invalid" { "failed" } else { state },
            )
        },
    );
    if invalid.into_inner()
        && let Err(error) = invalidate(path)
    {
        return Err(io::Error::other(format!(
            "{}; {error}",
            result.unwrap_err()
        )));
    }
    result?;
    Ok(Verified { files, pins })
}

pub(super) fn verify(files: Files) -> io::Result<bool> {
    server(files, PINNED_PAYLOADS, cache_path().as_deref())
}

fn server(files: Files, pins: Pins, path: Option<&Path>) -> io::Result<bool> {
    check_lengths(files, pins, [false; 2], path)?;
    let before = record(files, pins);
    if let (Some(path), Some(receipt)) = (path, before.as_ref())
        && fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .as_ref()
            == Some(receipt)
    {
        Display::new(io::stderr(), false).event(0, pins[0].0 + pins[1].0, 0, "hit");
        return Ok(true);
    }
    let verified = check(files, pins, [false; 2], path)?;
    verified.publish(path.filter(|_| before.is_some() && record(files, pins) == before));
    Ok(false)
}

const LOCK: &str = include_str!("../../inputs.lock.json");
fn entries(lock: &Value) -> Vec<&Value> {
    lock["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|v| v["purpose"] == "GGUF weights")
        .collect()
}
fn names() -> [String; 2] {
    let build: Value = serde_json::from_str(LOCK).expect("build lock");
    let files = entries(&build);
    std::array::from_fn(|i| {
        files[i]["path"]
            .as_str()
            .unwrap()
            .rsplit('/')
            .next()
            .unwrap()
            .to_owned()
    })
}
fn check_contract(lock: &Value) -> io::Result<()> {
    let files = entries(lock);
    let names = names();
    if files.len() != 2
        || files.iter().enumerate().any(|(i, v)| {
            v["path"]
                .as_str()
                .and_then(|p| p.rsplit(['/', '\\']).next())
                != Some(&names[i])
                || v["size"].as_u64() != Some(PINNED_PAYLOADS[i].0)
                || v["sha256"] != PINNED_PAYLOADS[i].1
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "GGUF lock does not match this build",
        ));
    }
    Ok(())
}

fn retry<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for attempt in 0..=4 {
        match op() {
            Err(e) if e.raw_os_error() == Some(32) => {
                if attempt == 4 {
                    return Err(io::Error::other(format!("GGUF file busy: {e}")));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            result => return result,
        }
    }
    unreachable!()
}

fn download(paths: &[PathBuf; 2], pins: Pins, cache: Option<&Path>) -> io::Result<()> {
    download_with(paths, pins, cache, super::windows::promote)
}

fn download_with(
    paths: &[PathBuf; 2],
    pins: Pins,
    cache: Option<&Path>,
    promote: impl Fn(&File, &Path) -> io::Result<()>,
) -> io::Result<()> {
    use super::windows::open_part;
    use std::os::windows::fs::OpenOptionsExt;
    let open = |path: &Path| {
        retry(
            || match File::options().read(true).share_mode(1).open(path) {
                Ok(file) => Ok((file, false)),
                Err(e) if e.kind() == io::ErrorKind::NotFound && !path.is_symlink() => {
                    let mut part = path.as_os_str().to_owned();
                    part.push(".part");
                    Ok((open_part(Path::new(&part))?, true))
                }
                Err(e) => Err(e),
            },
        )
    };
    let pair = [open(&paths[0])?, open(&paths[1])?];
    let files = pair.each_ref().map(|(f, _)| f);
    let parts = pair.each_ref().map(|(_, part)| *part);
    let before = record(files, pins);
    let result =
        check_lengths(files, pins, parts, cache).and_then(|()| check(files, pins, parts, cache));
    let verified = result.map_err(|error| {
        let kind = error.kind();
        if kind == io::ErrorKind::InvalidData {
            io::Error::new(
                kind,
                format!(
                    "{error}. Move the failed file aside and retry. Shard 1: {}{}; shard 2: {}{}",
                    paths[0].display(),
                    if parts[0] { ".part" } else { "" },
                    paths[1].display(),
                    if parts[1] { ".part" } else { "" }
                ),
            )
        } else {
            error
        }
    })?;
    if files[0].metadata()?.len() != pins[0].0
        || files[1].metadata()?.len() != pins[1].0
        || record(files, pins) != before
    {
        return Err(io::Error::other(
            "GGUF identity changed during verification",
        ));
    }
    for i in 0..2 {
        if parts[i] {
            retry(|| promote(files[i], &paths[i]))?;
        }
    }
    verified.publish(cache.filter(|_| before.is_some()));
    Ok(())
}

pub fn verify_model(args: &[std::ffi::OsString]) -> std::process::ExitCode {
    use std::process::ExitCode;
    let result = match args {
        [flag, path] if flag == "--check-contract" => fs::read(path).and_then(|data| {
            let lock = serde_json::from_slice(&data)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            check_contract(&lock)
        }),
        [flag, dir, promote] if flag == "--model-dir" && promote == "--promote-parts" => download(
            &names().map(|n| Path::new(dir).join(n)),
            PINNED_PAYLOADS,
            cache_path().as_deref(),
        ),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected --check-contract <lock> or --model-dir <dir> --promote-parts",
        )),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("verify-model: {e}");
            ExitCode::from(match e.kind() {
                io::ErrorKind::InvalidInput => 2,
                io::ErrorKind::InvalidData => 3,
                io::ErrorKind::AlreadyExists => 5,
                _ => 4,
            })
        }
    }
}

fn hash_chunks(
    len: u64,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
    mut progress: impl FnMut(u64),
) -> io::Result<String> {
    const HASH_CHUNK: usize = 4 << 20;
    let region = Region::plain(HASH_CHUNK)?;
    let buffer = unsafe { std::slice::from_raw_parts_mut(region.as_ptr(), HASH_CHUNK) };
    let mut hash = Sha256::new();
    let mut offset = 0;
    while offset < len {
        let payload = (len - offset).min(HASH_CHUNK as u64) as usize;
        let request = payload.next_multiple_of(ALIGN);
        if read(&mut buffer[..request], offset)? < payload {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short unbuffered SHA-256 read",
            ));
        }
        hash.update(&buffer[..payload]);
        offset += payload as u64;
        progress(offset);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn write_receipt(path: &Path, receipt: &Value) -> io::Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let draft = path.with_file_name(format!("verified-{}-{nanos}.tmp", std::process::id()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&draft)?;
        serde_json::to_writer(&mut file, receipt)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        #[cfg(test)]
        if std::env::var_os("QW_INTERRUPT_RECEIPT").is_some()
            && std::env::var_os("QW_TEST_CHILD_DIR").is_some()
        {
            std::process::exit(77);
        }
        fs::rename(&draft, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(draft);
    }
    result
}
