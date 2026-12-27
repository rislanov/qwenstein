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
            if result.is_ok() { "verified" } else { "failed" },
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

pub(super) fn verify(files: [&File; 2]) -> io::Result<bool> {
    let path = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("qwenstein").join("verified.json"));
    let receipt = (|| {
        Some(json!({
            "version":2,
            "shards": [file_identity(files[0]).ok()?, file_identity(files[1]).ok()?],
            "pinned_sha256": PINNED_PAYLOADS.map(|(_,sha)|sha),
        }))
    })();
    if let (Some(path), Some(receipt)) = (&path, &receipt)
        && fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .as_ref()
            == Some(receipt)
    {
        eprintln!("GGUF verification cache hit (0 bytes hashed)");
        return Ok(true);
    }
    let display = Mutex::new(Display::new(io::stderr(), io::stderr().is_terminal()));
    check_pair(
        PINNED_PAYLOADS,
        |i, progress| {
            let handle = direct_read_handle(files[i])?;
            let len = handle.metadata()?.len();
            if len != PINNED_PAYLOADS[i].0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "pinned payload length mismatch",
                ));
            }
            hash_chunks(len, |buf, offset| handle.seek_read(buf, offset), progress)
        },
        &|i, n, b, state| display.lock().unwrap().event(i, n, b, state),
    )?;
    if let (Some(path), Some(receipt)) = (&path, &receipt)
        && let Err(error) = write_receipt(path, receipt)
    {
        eprintln!("could not cache verified GGUF identity: {error}");
    }
    Ok(false)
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
        fs::rename(&draft, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(draft);
    }
    result
}
